"""
Stage 4: Generate Synthetic Progression CTs — Multi-GPU inference
==================================================================
Given a patient's baseline CT + desired future timepoint,
generates a synthetic follow-up CT volume conditioned on
clinical progression features.

Supports:
  - Single patient generation
  - Batch generation across all patients
  - Multiple timepoints per patient (simulating a full CT series)

Multi-GPU strategy:
  Each rank loads its own full model copy onto its own GPU and processes
  a round-robin shard of patients. No inter-GPU communication needed.

  Rank 0 gets patients [0, 2, 4, ...], rank 1 gets [1, 3, 5, ...] etc.
  (round-robin so work is balanced even if patient counts are uneven).

Default behaviour (no --patients / --timepoints flags):
  Generates one synthetic CT per real observed follow-up visit for every
  patient in the manifest, using that visit's actual recorded FVC value
  as the conditioning signal — exactly matching how the model was trained.

Override modes:
  --patients ID_001 ID_002          process specific patients only
  --timepoints 52 104 156           generate at fixed custom weeks for all
                                    patients (uses slope-projected FVC)
  --use-real-timepoints             (default) use each patient's own visits

Launch:
  accelerate launch --num_processes=2 04_generate.py
  accelerate launch --num_processes=2 04_generate.py --patients ID_001 ID_002
  accelerate launch --num_processes=2 04_generate.py --timepoints 52 104 156
"""

import argparse
import json
import warnings
import logging
import os
from pathlib import Path

import numpy as np
import torch
import nibabel as nib
from tqdm import tqdm

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

warnings.filterwarnings("ignore", category=FutureWarning, module="generative")
warnings.filterwarnings("ignore", message=".*find_unused_parameters=True.*never has any unused parameters.*")

from generative.networks.nets import AutoencoderKL, DiffusionModelUNet
from generative.networks.schedulers import DDIMScheduler

from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, set_seed

from helper import nullcontext, _apply_gradient_checkpointing, init_autoencoder, ClinicalEncoder, init_unet, build_clinical_vector, get_patient_timepoints, accelerator, init_logger, LATENT_CHANNELS, COND_DIM, GUIDANCE_SCALE, LATENT_D_STRIDE, MANIFEST_PATH, VAE_CHECKPOINT, VAE_CONFIG, UNET_CHECKPOINT, CLIN_CHECKPOINT, OUTPUT_DIR


# Match the attention backend used during training
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_math_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)

logger = init_logger(__name__)

# ─── Config ────────────────────────────────────────────────────────────────────
NUM_DDIM_STEPS     = 50
SLICE_ENCODE_BATCH = 8   # 2D VAE: slices per GPU call; reduce if OOM


# ─── Model loading ─────────────────────────────────────────────────────────────
def load_autoencoder():
    """Returns (model, spatial_dims) — both needed by encode/decode helpers."""
    cfg          = torch.load(VAE_CONFIG, map_location="cpu", weights_only=True)
    spatial_dims = cfg.get("spatial_dims", 2)
    model = init_autoencoder(spatial_dims)
    model.load_state_dict(torch.load(VAE_CHECKPOINT, map_location="cpu", weights_only=True))
    return model.to(accelerator.device).eval(), spatial_dims


def load_unet() -> DiffusionModelUNet:
    unet = init_unet()
    unet.load_state_dict(torch.load(UNET_CHECKPOINT, map_location="cpu", weights_only=True))
    return unet.to(accelerator.device).eval()


def load_clin_enc() -> ClinicalEncoder:
    enc = ClinicalEncoder()
    enc.load_state_dict(torch.load(CLIN_CHECKPOINT, map_location="cpu", weights_only=True))
    return enc.to(accelerator.device).eval()


# ─── Encode / decode helpers ───────────────────────────────────────────────────
def encode_volume_2d(volume_np: np.ndarray, autoencoder: AutoencoderKL,
                     amp_dtype) -> torch.Tensor:
    """
    volume_np : (H, W, D)
    Returns   : (1,C,h,w,D//stride) on device.
    """
    vol_t  = torch.from_numpy(volume_np).unsqueeze(0)   # (1, H, W, D)
    slices = list(vol_t.unbind(dim=-1))                 # D × (1, H, W)
    z_out  = []
    with torch.no_grad():
        for i in range(0, len(slices), SLICE_ENCODE_BATCH):
            batch = torch.stack(slices[i:i+SLICE_ENCODE_BATCH], dim=0).to(accelerator.device)  # (B, 1, H, W)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                z_mu, _ = autoencoder.encode(batch)  # (B, C, h, w)
            z_out.append(z_mu.cpu())
            del batch, z_mu
            torch.cuda.empty_cache()
    full = torch.cat(z_out, dim=0).permute(1, 2, 3, 0)        # (C,h,w,D)
    return full[..., ::LATENT_D_STRIDE].unsqueeze(0).to(accelerator.device)


def decode_volume_2d(z: torch.Tensor, autoencoder: AutoencoderKL,
                     amp_dtype, target_d: int) -> np.ndarray:
    """
    (1,C,h,w,D//stride) → (H,W,target_d).
    target_d: original slice count of the baseline volume so the output
    geometry matches exactly for validation comparison.
    """
    z_cpu = z.squeeze(0).cpu()                                 # (C,h,w,D//stride)
    d     = z_cpu.shape[-1]
    slices_out = []
    with torch.no_grad():
        for i in range(0, d, SLICE_ENCODE_BATCH):
            z_batch = z_cpu[..., i:i+SLICE_ENCODE_BATCH] \
                          .permute(3, 0, 1, 2).to(accelerator.device)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                decoded = autoencoder.decode(z_batch)
            slices_out.append(decoded.squeeze(1).cpu())
            del z_batch, decoded
            torch.cuda.empty_cache()
    decoded_vol = torch.cat(slices_out, dim=0).permute(1, 2, 0).float()  # (H,W,D//s)
    H, W, D_small = decoded_vol.shape
    vol_5d = decoded_vol.permute(2, 0, 1).unsqueeze(0).unsqueeze(0)      # (1,1,D//s,H,W)
    upsampled = torch.nn.functional.interpolate(
        vol_5d, size=(target_d, H, W), mode="trilinear", align_corners=False,
    ).squeeze(0).squeeze(0)                                    # (target_d,H,W)
    return upsampled.permute(1, 2, 0).numpy()                  # (H,W,target_d)


# ─── Core generation ───────────────────────────────────────────────────────────
# SDEdit strength: fraction of the diffusion trajectory to re-run.
# 0.5 = start from t=500, preserving ~50% of baseline structure.
# Lower = more faithful to baseline, less progression change.
# Higher = more change, less anatomical fidelity.
SDEDIT_STRENGTH = 0.13

@torch.no_grad()
def generate_followup_ct(
    baseline_volume: np.ndarray,        # (H,W,D)
    clinical_record: dict,
    weeks_ahead: float,
    fvc_pct_at_tp: float,               # real FVC at this timepoint (or projected)
    autoencoder: AutoencoderKL,
    unet: DiffusionModelUNet,
    clin_enc: ClinicalEncoder,
    scheduler: DDIMScheduler,
    spatial_dims: int,
    guidance_scale: float = GUIDANCE_SCALE,
    sdedit_strength: float = SDEDIT_STRENGTH,
) -> np.ndarray:
    """
    SDEdit-based conditional generation.
    """
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    device    = accelerator.device
    target_d  = baseline_volume.shape[-1]

    # 1. Encode baseline
    if spatial_dims == 2:
        z_base_mu = encode_volume_2d(baseline_volume, autoencoder, amp_dtype)
    else:
        x_base = torch.from_numpy(baseline_volume).unsqueeze(0).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            z_base_mu, _ = autoencoder.encode(x_base)

    # 2. Clinical conditioning — pass the actual FVC at this timepoint
    cond_vec = build_clinical_vector(
        clinical_record, weeks_ahead, fvc_pct_at_tp=fvc_pct_at_tp
    ).unsqueeze(0).to(device)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        cond_emb = clin_enc(cond_vec)
    uncond_emb = torch.zeros_like(cond_emb)

    # 3. SDEdit: add noise to z_base up to t_start, then denoise from there
    scheduler.set_timesteps(NUM_DDIM_STEPS)
    timesteps = scheduler.timesteps  # descending: [980, 960, ..., 20, 0]

    # Find the starting index corresponding to sdedit_strength
    # sdedit_strength=0.5 → start halfway through → t_start_idx = 25 of 50
    t_start_idx = int(len(timesteps) * (1.0 - sdedit_strength))
    t_start_idx = max(0, min(t_start_idx, len(timesteps) - 1))
    t_start     = timesteps[t_start_idx]

    # Cast to float32 for add_noise — bfloat16 * float32 alpha → NaN in some versions
    z_base_f32 = z_base_mu.float()
    noise      = torch.randn_like(z_base_f32)
    t_tensor   = torch.tensor([t_start], device=device).long()
    z_noisy    = scheduler.add_noise(z_base_f32, noise, t_tensor)

    # Denoise from t_start → 0 (only the tail of the trajectory)
    for t in tqdm(timesteps[t_start_idx:],
                  desc=f"rank{accelerator.process_index} w{weeks_ahead:.0f} "
                       f"fvc{fvc_pct_at_tp:.1f}",
                  leave=False,
                  disable=not accelerator.is_main_process):
        unet_input      = torch.cat([z_base_f32, z_noisy], dim=1)
        timestep_tensor = torch.tensor([t], device=device).long()
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            noise_cond   = unet(x=unet_input, timesteps=timestep_tensor, context=cond_emb)
            noise_uncond = unet(x=unet_input, timesteps=timestep_tensor, context=uncond_emb)
        # Cast predictions to float32 before CFG to prevent NaN accumulation
        noise_pred = noise_uncond.float() + guidance_scale * (noise_cond.float() - noise_uncond.float())
        step_out   = scheduler.step(noise_pred, t, z_noisy)
        z_noisy    = step_out[0] if isinstance(step_out, tuple) else step_out.prev_sample

    # 4. Decode — log latent stats first to diagnose black output
    print(f"[rank{accelerator.process_index}] final latent | "
          f"min={z_noisy.min().item():.3f} max={z_noisy.max().item():.3f} "
          f"mean={z_noisy.mean().item():.3f} std={z_noisy.std().item():.3f}", flush=True)
    if spatial_dims == 2:
        out = decode_volume_2d(z_noisy, autoencoder, amp_dtype, target_d)
    else:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            decoded = autoencoder.decode(z_noisy)
        out = decoded.squeeze().float().cpu().numpy()
    print(f"[rank{accelerator.process_index}] decoded volume | "
          f"min={out.min():.3f} max={out.max():.3f} mean={out.mean():.3f}", flush=True)
    return out


# ─── I/O ───────────────────────────────────────────────────────────────────────
def save_nifti(volume: np.ndarray, path: Path, voxel_size: float = 1.5):
    affine = np.eye(4) * voxel_size
    nib.save(nib.Nifti1Image(volume.astype(np.float32), affine), path)
    logger.info(f"[rank{accelerator.process_index}] Saved: {path}",
                main_process_only=False)


def tp_filename(weeks: float, fvc_pct: float) -> str:
    """
    Stable filename encoding both week and FVC so outputs are self-documenting
    and the validation script can parse the conditioning values directly.
    e.g. weeks=44, fvc=71.3  →  w044_fvc071.nii.gz
    """
    w_str   = f"w{int(weeks):+04d}".replace("+", "")   # w044, w-04
    fvc_str = f"fvc{fvc_pct:05.1f}"                    # fvc071.3
    return f"{w_str}_{fvc_str}_synthetic.nii.gz"


# ─── Per-patient ───────────────────────────────────────────────────────────────
def resolve_timepoints(record: dict, custom_weeks: list) -> list:
    """
    Returns a list of (weeks, fvc_pct) tuples to generate for this patient.

    custom_weeks=None (default):
        Use every real observed follow-up visit from the manifest — exactly
        what the model was trained on. Each visit's actual FVC is used.

    custom_weeks=[52, 104, ...]:
        Generate at the requested weeks using slope-projected FVC for each.
        Useful for producing evenly-spaced synthetic series.
    """
    if custom_weeks is None:
        return get_patient_timepoints(record)   # [(weeks, real_fvc_pct), ...]
    else:
        result = []
        for w in custom_weeks:
            projected = float(np.clip(
                record["baseline_fvc_pct"] + record["fvc_slope"] * w / 100.0, 0, 150
            ))
            result.append((float(w), projected))
        return result


def generate_for_patient(patient_id, record, custom_weeks,
                          autoencoder, unet, clin_enc, scheduler, spatial_dims):
    baseline    = np.load(record["ct_path"]).astype(np.float32)
    patient_dir = OUTPUT_DIR / patient_id
    patient_dir.mkdir(parents=True, exist_ok=True)

    # Save baseline with its actual week number in the filename
    baseline_weeks = record["timepoints"][0][0]   # earliest recorded week
    save_nifti(baseline, patient_dir / f"w{int(baseline_weeks):+04d}_baseline.nii.gz"
               .replace("+", ""))

    tps = resolve_timepoints(record, custom_weeks)
    for weeks, fvc_pct in tps:
        out_path = patient_dir / tp_filename(weeks, fvc_pct)
        if out_path.exists():
            logger.info(f"[rank{accelerator.process_index}] Skip (exists): {out_path}",
                        main_process_only=False)
            continue
        synthetic = generate_followup_ct(
            baseline_volume=baseline,
            clinical_record=record,
            weeks_ahead=weeks,
            fvc_pct_at_tp=fvc_pct,
            autoencoder=autoencoder,
            unet=unet,
            clin_enc=clin_enc,
            scheduler=scheduler,
            spatial_dims=spatial_dims,
        )
        save_nifti(synthetic, out_path)


# ─── Entry point ───────────────────────────────────────────────────────────────
def generate_all(patient_ids=None, custom_weeks=None):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    # Filter to requested patients (if any)
    if patient_ids:
        manifest = [r for r in manifest if r["patient_id"] in patient_ids]

    rank       = accelerator.process_index
    world_size = accelerator.num_processes
    my_records = manifest[rank::world_size]

    logger.info(
        f"[rank{rank}/{world_size}] device={accelerator.device} | "
        f"patients={len(my_records)}/{len(manifest)} | "
        f"timepoints={'real visits' if custom_weeks is None else custom_weeks}",
        main_process_only=False,
    )

    autoencoder, spatial_dims = load_autoencoder()
    unet      = load_unet()
    clin_enc  = load_clin_enc()
    scheduler = DDIMScheduler(num_train_timesteps=1000)

    # ── VAE round-trip sanity check ───────────────────────────────────────────
    # Encode then decode the first patient's baseline. If the output is black
    # here, the VAE is the problem (bad checkpoint or wrong num_channels).
    # If it looks correct, the LDM/SDEdit is the problem.
    if my_records:  # run on all ranks so diagnostics always appear
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        _vol = np.load(my_records[0]["ct_path"]).astype(np.float32)
        if spatial_dims == 2:
            _z   = encode_volume_2d(_vol, autoencoder, amp_dtype)
            _rec = decode_volume_2d(_z, autoencoder, amp_dtype, _vol.shape[-1])
        else:
            _x   = torch.from_numpy(_vol).unsqueeze(0).unsqueeze(0).to(accelerator.device)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _z, _ = autoencoder.encode(_x)
                _rec  = autoencoder.decode(_z).squeeze().float().cpu().numpy()
        _range = _rec.max() - _rec.min()
        print(f"[rank{rank}] VAE round-trip | "
              f"input  min={_vol.min():.3f} max={_vol.max():.3f} mean={_vol.mean():.3f} | "
              f"latent min={_z.min().item():.3f} max={_z.max().item():.3f} | "
              f"recon  min={_rec.min():.3f} max={_rec.max():.3f} mean={_rec.mean():.3f} | "
              f"range={_range:.3f}", flush=True)
        if _range < 0.05:
            print(f"[rank{rank}] VAE FAILED — recon range={_range:.4f} < 0.05. "
                  f"Bad VAE checkpoint — retrain Stage 2.", flush=True)
        else:
            print(f"[rank{rank}] VAE OK.", flush=True)
        del _vol, _z, _rec

    for record in tqdm(my_records, desc=f"rank{rank}", position=rank, leave=True):
        pid = record["patient_id"]
        try:
            generate_for_patient(pid, record, custom_weeks,
                                  autoencoder, unet, clin_enc,
                                  scheduler, spatial_dims)
        except Exception as e:
            logger.error(f"[rank{rank}] Failed {pid}: {e}", main_process_only=False)

    # Wait for all ranks to finish before logging completion
    accelerator.wait_for_everyone()
    logger.info(f"Done. Outputs: {OUTPUT_DIR}")
    accelerator.end_training()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--patients", nargs="*", default=None,
                        help="Patient IDs to process (default: all)")
    parser.add_argument("--timepoints", nargs="*", type=float, default=None,
                        help="Custom weeks to generate for all patients. "
                             "Default: use each patient's real recorded visits.")
    args = parser.parse_args()
    generate_all(patient_ids=args.patients, custom_weeks=args.timepoints)
