import logging
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from contextlib import contextmanager
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, set_seed
from generative.networks.nets import AutoencoderKL, DiffusionModelUNet


# ── Full-quality channel config — do NOT reduce these ────────────────────────
# These match the reference MONAI tutorial for medical image VAE.
# Memory is controlled by LEVERS 1-4 above, not by shrinking here.
VAE_NUM_CHANNELS  = (32, 64, 64)   # encoder/decoder widths
VAE_NORM_GROUPS   = 16
DISC_NUM_CHANNELS = 32
LATENT_CHANNELS   = 4          # UNet expects 4
# Memory is controlled by grad checkpointing + accumulation, not channel count.
UNET_NUM_CHANNELS = (64, 128, 128)
UNET_NORM_GROUPS  = 16


# ── Other config ─────────────────────────────────────────────────────────────
COND_DIM        = 64
GUIDANCE_SCALE  = 2.0  # override train_ldm import — 7.5 is too high for 174 patients
# Stride for subsampling the D (slice) axis of 2D VAE latents.
# 2D VAE gives latent shape (C, h, w, D) where D = num_slices (e.g. 64).
# With no spatial compression along D, attention seq_len = h*w*D = 16*16*64
# = 16384, producing a 4GB attention matrix — OOM.
# Striding D by 4 → D=16, seq_len = 16*16*16 = 4096, attention ~256MB. ✓
# Quality impact: mild — adjacent slices are highly correlated in CT anyway.
# Set to 1 to disable (only do this if using Flash Attention AND >24GB VRAM).
LATENT_D_STRIDE = 4


ddp_kwargs = DistributedDataParallelKwargs(
    find_unused_parameters=True,
    gradient_as_bucket_view=True,
)
accelerator = Accelerator(
    mixed_precision="bf16" if torch.cuda.is_bf16_supported() else "fp16",
    kwargs_handlers=[ddp_kwargs],
)
# basicConfig MUST be called before get_logger — without this, accelerate's
# logger has no handler attached and all logger.info() calls are silently dropped.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    force=True,   # force=True overrides any prior basicConfig from imported libs
)
logger = get_logger(__name__)
logger.setLevel(logging.INFO)

BASE_PATH  = Path("/app/data")
OUTPUT_DIR = BASE_PATH / "output/synthetic_cts"
REPORT_DIR = BASE_PATH / "validation"
DATA_ROOT  = BASE_PATH / "input/train"
CSV_PATH   = BASE_PATH / "input/train.csv"

PROCESSED_DIR = BASE_PATH / "processed"
MANIFEST_PATH = PROCESSED_DIR / "manifest.json"

CHECKPOINT_DIR = BASE_PATH / "cache"
LATENT_CACHE   = CHECKPOINT_DIR / "latents"   # pre-encoded latents live here

CHECKPOINT_DIR_VAE = CHECKPOINT_DIR / "vae"
VAE_CHECKPOINT     = CHECKPOINT_DIR_VAE / "autoencoder_final.pt"
VAE_CONFIG         = CHECKPOINT_DIR_VAE / "config.pt"

CHECKPOINT_DIR_LDM = CHECKPOINT_DIR / "ldm"
UNET_CHECKPOINT    = CHECKPOINT_DIR_LDM / "unet_final.pt"
CLIN_CHECKPOINT    = CHECKPOINT_DIR_LDM / "clin_enc_final.pt"


@contextmanager
def nullcontext():
    yield


def init_logger(filename):
    logger = get_logger(filename)
    logger.setLevel(logging.INFO)
    return logger


def _apply_gradient_checkpointing(model: nn.Module):
    """
    Patches every ResBlock to recompute activations on backward instead of
    storing them. Saves ~60% activation memory at ~30% compute cost.
    Applied to UNet only (VAE is frozen during LDM training so no backward).
    """
    from torch.utils.checkpoint import checkpoint
    def make_checkpointed(module):
        original_forward = module.forward
        def checkpointed_forward(*args, **kwargs):
            return checkpoint(original_forward, *args,
                              use_reentrant=False, **kwargs)
        module.forward = checkpointed_forward
    for name, mod in model.named_modules():
        cls_name = type(mod).__name__
        if "ResBlock" in cls_name or "ResnetBlock" in cls_name:
            make_checkpointed(mod)


# ─── Models ────────────────────────────────────────────────────────────────────
def init_autoencoder(spatial_dims: int) -> AutoencoderKL:
    return AutoencoderKL(
        spatial_dims=spatial_dims,
        in_channels=1,
        out_channels=1,
        latent_channels=LATENT_CHANNELS,
        num_channels=VAE_NUM_CHANNELS,         # full quality — never reduce
        num_res_blocks=1,
        norm_num_groups=VAE_NORM_GROUPS,
        attention_levels=(False, False, True),
    )


class ClinicalEncoder(nn.Module):
    def __init__(self, in_dim: int = 6, out_dim: int = COND_DIM, seq_len: int = 1):
        super().__init__()
        self.seq_len = seq_len
        self.out_dim = out_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, out_dim * seq_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(x.size(0), self.seq_len, self.out_dim)


def init_unet() -> DiffusionModelUNet:
    return DiffusionModelUNet(
        spatial_dims=3,
        in_channels=LATENT_CHANNELS * 2,
        out_channels=LATENT_CHANNELS,
        num_res_blocks=2,
        num_channels=UNET_NUM_CHANNELS,        # full quality — never reduce
        attention_levels=(False, True, True),
        norm_num_groups=UNET_NORM_GROUPS,
        num_head_channels=32,
        with_conditioning=True,
        cross_attention_dim=COND_DIM,
        resblock_updown=True,
    )


# ─── Clinical embedding ────────────────────────────────────────────────────────
def build_clinical_vector(record: dict, weeks_ahead: float,
                          fvc_pct_at_tp: float = None) -> torch.Tensor:
    """
    fvc_pct_at_tp: the actual FVC% at the target timepoint.
      - During training: pass the real recorded value from the manifest.
      - During inference: leave as None to use the model's own FVC slope
        projection (baseline_fvc_pct + slope * weeks), which is the best
        estimate available when no future measurement exists yet.
    """
    fvc_slope_norm = float(np.clip((record["fvc_slope"] + 20) / 40, 0, 1))
    smoking_norm   = record["smoking_enc"] / 2.0
    weeks_norm     = float(np.clip(weeks_ahead / 200.0, 0, 1))

    if fvc_pct_at_tp is None:
        # Inference mode: project from slope
        projected = record["baseline_fvc_pct"] + record["fvc_slope"] * weeks_ahead / 100.0
        fvc_pct_at_tp = float(np.clip(projected, 0, 150))

    return torch.tensor([
        fvc_pct_at_tp / 100.0,         # actual (or projected) FVC% at target time
        fvc_slope_norm,
        record["age_norm"],
        record["sex_enc"],
        smoking_norm,
        weeks_norm,
    ], dtype=torch.float32)


# ─── Patient timepoints ────────────────────────────────────────────────────────
def get_patient_timepoints(rec: dict) -> list:
    """
    Returns all real observed timepoints for a patient as [(weeks, fvc_pct), ...],
    excluding only the earliest visit (which corresponds to the baseline CT).

    Using REAL timepoints means the condition vector's fvc_pct will match
    the actual FVC at that future time — the model sees a consistent
    (image_severity, condition_fvc) pair rather than arbitrary fixed weeks
    with the wrong FVC value attached.

    Why exclude the earliest and not 'w > 0':
      - Some OSIC patients have visits at negative weeks (CT taken before study
        start). Filtering w > 0 would wrongly discard those valid visits.
      - The baseline CT is whichever visit came first chronologically, so we
        exclude the minimum-week entry regardless of its sign.
      - All remaining visits are genuine future states relative to the baseline
        CT and should all be used as training targets.

    Why no cap on number of timepoints:
      - Every real (weeks, fvc_pct) pair is a free training signal.
      - Capping at 3 (or any number) discards real data for no benefit.
      - Latents are cached to disk so there is no runtime memory cost.

    If a patient has only one visit (no future timepoints after removing the
    baseline), we synthesise one future point from their FVC slope at week 52.
    """
    all_tps = sorted(rec["timepoints"], key=lambda x: x[0])  # sort by weeks

    if len(all_tps) <= 1:
        # Only baseline — estimate one future point from slope
        estimated_fvc = float(np.clip(
            rec["baseline_fvc_pct"] + rec["fvc_slope"] * 52 / 100.0, 0, 150
        ))
        return [(52.0, estimated_fvc)]

    # Exclude the earliest visit (baseline CT) — keep everything else
    return all_tps[1:]