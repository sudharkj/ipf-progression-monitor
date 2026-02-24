"""
Stage 3: Train Conditional Latent Diffusion Model (LDM)
=========================================================
Trains a diffusion model in the VAE's latent space.

Conditioning:
  - Baseline CT latent (z_baseline)            ← image encoder output
  - Clinical vector: [fvc_pct, fvc_slope, age, sex, smoking, weeks_ahead]

The model learns:
  Given z_baseline + clinical_condition,
  predict z_followup (latent of the progressed CT).

At inference, we sample from the diffusion process conditioned on
a patient's baseline CT + desired FVC trajectory to generate
a plausible future CT volume.
"""

import json
import warnings
import logging
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

warnings.filterwarnings("ignore", category=FutureWarning, module="generative")
warnings.filterwarnings("ignore", message=".*find_unused_parameters=True.*never has any unused parameters.*")

from accelerate.utils import set_seed
from generative.networks.nets import AutoencoderKL, DiffusionModelUNet
from generative.networks.schedulers import DDPMScheduler

from helper import nullcontext, _apply_gradient_checkpointing, accelerator, init_logger, init_autoencoder, ClinicalEncoder, init_unet, build_clinical_vector, get_patient_timepoints, LATENT_CHANNELS, COND_DIM, LATENT_D_STRIDE, MANIFEST_PATH, VAE_CHECKPOINT, VAE_CONFIG, CHECKPOINT_DIR_LDM, LATENT_CACHE, UNET_CHECKPOINT, CLIN_CHECKPOINT, UNET_NUM_CHANNELS


# Enable Flash Attention (SDPA)
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_math_sdp(False)   # disable fallback to math kernel
torch.backends.cuda.enable_mem_efficient_sdp(True)  # also enable mem-efficient

logger = init_logger(__name__)

# ─── Config ────────────────────────────────────────────────────────────────────
EPOCHS          = 300
LR              = 2.5e-5
NUM_TIMESTEPS   = 1000
BATCH_SIZE      = 24     # per GPU
ACCUM_STEPS     = 4      # effective batch = 2×4 = 8 per GPU; no quality cost

# ─── Latent caching ────────────────────────────────────────────────────────────
# Number of 2D slices to encode per GPU call
SLICE_ENCODE_BATCH = 8


def encode_volume(volume: torch.Tensor, autoencoder: AutoencoderKL,
                  device, spatial_dims: int) -> np.ndarray:
    """
    volume: (1, H, W, D) CPU tensor
    Returns numpy array:
      2D VAE → (C, h, w, D)  stacked slice latents
      3D VAE → (C, h, w, d)  full volume latent

    2D path uses SLICE_ENCODE_BATCH to bound peak activation memory:
    instead of 64 separate forward passes (64 kernel-launch overheads)
    or one giant batch (64× activation memory), we process in groups of
    SLICE_ENCODE_BATCH slices, accumulating results on CPU.
    """
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.no_grad():
        if spatial_dims == 2:
            all_slices = list(volume.unbind(dim=-1))   # D × (1, H, W)
            z_slices   = []
            for i in range(0, len(all_slices), SLICE_ENCODE_BATCH):
                batch = all_slices[i : i + SLICE_ENCODE_BATCH]
                # Stack into (batch, 1, H, W) and send to GPU once
                batch_t = torch.stack(batch, dim=0).to(device)   # (B, 1, H, W)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    z_mu, _ = autoencoder.encode(batch_t)         # (B, C, h, w)
                z_slices.append(z_mu.cpu())
                del batch_t, z_mu
                torch.cuda.empty_cache()
            # z_slices: list of (B, C, h, w) → cat → (D, C, h, w) → (C, h, w, D)
            stacked = torch.cat(z_slices, dim=0)               # (D, C, h, w)
            full    = stacked.permute(1, 2, 3, 0)              # (C, h, w, D)
            # Subsample along D to reduce attention seq_len from h*w*D → h*w*(D//stride)
            return full[..., ::LATENT_D_STRIDE].float().numpy()  # (C, h, w, D//stride)
        else:
            vol_in = volume.unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                z_mu, _ = autoencoder.encode(vol_in)
            result = z_mu.squeeze(0).cpu().float().numpy()
            del vol_in, z_mu
            torch.cuda.empty_cache()
            return result


def simulate_progression(volume: torch.Tensor, fvc_slope: float,
                          weeks: float) -> torch.Tensor:
    """
    Simulate IPF progression: increasing high-attenuation regions in lower lobes.
    """
    # Strip leading channel dim if present — work in (H, W, D) throughout
    has_channel = volume.dim() == 4
    vol = volume.squeeze(0).clone() if has_channel else volume.clone()  # (H, W, D)

    d           = vol.shape[-1]
    lower_start = int(d * 0.6)   # lower 40% of slices = lower lobes
    severity    = float(np.clip(abs(fvc_slope) * weeks / 200.0, 0.05, 0.5))

    lower     = vol[..., lower_start:]   # (H, W, D_lower)
    lung_mask = lower > -0.95            # exclude background voxels

    # Smooth random pattern: permute to (D_lower, 1, H, W) for batched pool
    pattern = torch.rand_like(lower)                            # (H, W, D_lower)
    p4d     = pattern.permute(2, 0, 1).unsqueeze(1)            # (D_lower, 1, H, W)
    p4d     = torch.nn.functional.avg_pool2d(
                  p4d, kernel_size=7, stride=1, padding=3)     # (D_lower, 1, H, W)
    pattern = p4d.squeeze(1).permute(1, 2, 0)                  # (H, W, D_lower)

    delta = (0.3 - lower) * pattern * severity
    delta[~lung_mask] = 0.0

    vol[..., lower_start:] = torch.clamp(lower + delta, -1.0, 1.0)

    # Restore channel dim if it was present
    return vol.unsqueeze(0) if has_channel else vol


def cache_latents(records: list, autoencoder: AutoencoderKL,
                  device, spatial_dims: int):
    """
    Runs ONCE on rank 0 before training.

    VAE is shuttled CPU↔GPU per patient to halve peak memory.
    Skips files that already exist — safe to resume after interruption.
    """
    LATENT_CACHE.mkdir(parents=True, exist_ok=True)
    cpu = torch.device("cpu")

    for rec in tqdm(records, desc="Caching latents", disable=not accelerator.is_main_process):
        pid       = rec["patient_id"]
        volume    = torch.from_numpy(
            np.load(rec["ct_path"]).astype(np.float32)
        ).unsqueeze(0)  # (1, H, W, D) — stays on CPU
        tps       = get_patient_timepoints(rec)

        needs_work = (
            not (LATENT_CACHE / f"{pid}_baseline.npy").exists() or
            any(not (LATENT_CACHE / f"{pid}_w{int(w)}.npy").exists() for w, _ in tps)
        )
        if not needs_work:
            continue

        # Move VAE to GPU only for this patient's encode calls
        autoencoder.to(device)

        baseline_path = LATENT_CACHE / f"{pid}_baseline.npy"
        if not baseline_path.exists():
            z = encode_volume(volume, autoencoder, device, spatial_dims)
            np.save(baseline_path, z)

        for weeks, _ in tps:
            prog_path = LATENT_CACHE / f"{pid}_w{int(weeks)}.npy"
            if not prog_path.exists():
                vol_prog = simulate_progression(volume, rec["fvc_slope"], weeks)
                z = encode_volume(vol_prog, autoencoder, device, spatial_dims)
                np.save(prog_path, z)

        # Return VAE to CPU and flush allocator between patients
        autoencoder.to(cpu)
        torch.cuda.empty_cache()

    d_example = np.load(next(LATENT_CACHE.glob("*_baseline.npy"))).shape[-1]
    logger.info(
        f"Latent cache ready: {LATENT_CACHE} | "
        f"latent D={d_example} (stride={LATENT_D_STRIDE})",
    )


# ─── Dataset — loads pre-cached latents, zero GPU usage ────────────────────────
class IPFLatentDataset(Dataset):
    """
    __getitem__ only does np.load() — no GPU, no model forward pass.
    Randomly picks one of CACHE_TIMEPOINTS as the target progression.
    """
    def __init__(self, manifest_path: Path):
        with open(manifest_path) as f:
            self.records = json.load(f)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec  = self.records[idx]
        pid  = rec["patient_id"]

        # Baseline latent
        z_baseline = np.load(LATENT_CACHE / f"{pid}_baseline.npy")

        # Pick a random real timepoint for this patient.
        # get_patient_timepoints returns (weeks, fvc_pct) pairs — the fvc_pct
        # here is the ACTUAL recorded FVC at that timepoint, not the baseline.
        tps   = get_patient_timepoints(rec)
        weeks, fvc_pct_at_tp = tps[np.random.randint(len(tps))]
        z_future = np.load(LATENT_CACHE / f"{pid}_w{int(weeks)}.npy")

        # Pass the real fvc_pct_at_tp so the model sees a consistent
        # (progression_image ↔ actual_FVC_at_that_time) training signal.
        cond = build_clinical_vector(rec, float(weeks), fvc_pct_at_tp=fvc_pct_at_tp)

        return (
            torch.from_numpy(z_baseline.copy()),
            torch.from_numpy(z_future.copy()),
            cond,
        )


# ─── Models ────────────────────────────────────────────────────────────────────
def load_autoencoder_frozen(device) -> AutoencoderKL:
    """
    Loads VAE weights onto CPU first, then moves to device.
    Caller should del the model and call torch.cuda.empty_cache() once
    caching is done so the UNet gets the full GPU memory budget.
    """
    cfg          = torch.load(VAE_CONFIG, map_location="cpu", weights_only=True)
    spatial_dims = cfg.get("spatial_dims", 2)
    model = init_autoencoder(spatial_dims)
    # Load to CPU first — avoids a transient double-copy on GPU during load
    model.load_state_dict(
        torch.load(VAE_CHECKPOINT, map_location="cpu", weights_only=True)
    )
    for p in model.parameters():
        p.requires_grad_(False)
    # Move to device only after weights are fully loaded and grad disabled
    return model.to(device).eval()


def build_unet() -> DiffusionModelUNet:
    model = init_unet()
    _apply_gradient_checkpointing(model)       # saves ~60% activation memory
    return model.to(memory_format=torch.contiguous_format)


def build_clin_enc() -> ClinicalEncoder:
    return ClinicalEncoder().to(memory_format=torch.contiguous_format)


# ─── Training ──────────────────────────────────────────────────────────────────
def train_ldm():
    CHECKPOINT_DIR_LDM.mkdir(parents=True, exist_ok=True)
    set_seed(42)

    logger.info(
        f"LDM | channels={UNET_NUM_CHANNELS} | "
        f"GPUs={accelerator.num_processes} | "
        f"mp={accelerator.mixed_precision} | "
        f"grad_ckpt=ON | accum={ACCUM_STEPS}",
    )

    vae_cfg      = torch.load(VAE_CONFIG, map_location="cpu", weights_only=True)
    vae_spatial  = vae_cfg.get("spatial_dims", 2)

    # ── Step 1: cache latents on rank 0, then broadcast completion ────────────
    with open(MANIFEST_PATH) as f:
        records = json.load(f)

    with accelerator.main_process_first():
        # Only rank 0 runs this; other ranks wait at the context manager exit
        if accelerator.is_main_process:
            autoencoder = load_autoencoder_frozen(accelerator.device)
            cache_latents(records, autoencoder, accelerator.device, vae_spatial)
            # Free VAE from GPU — UNet needs the full budget
            del autoencoder
            torch.cuda.empty_cache()

    # ── Step 2: build training objects — VAE no longer needed ─────────────────
    ds     = IPFLatentDataset(MANIFEST_PATH)
    loader = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,           # keep low — Docker /dev/shm is typically 64MB
        pin_memory=True,
        persistent_workers=True,
    )

    unet      = build_unet()
    clin_enc  = build_clin_enc()
    optimizer = torch.optim.AdamW(
        list(unet.parameters()) + list(clin_enc.parameters()),
        lr=LR, weight_decay=1e-5,
    )
    lr_sched  = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scheduler = DDPMScheduler(num_train_timesteps=NUM_TIMESTEPS)

    unet, clin_enc, optimizer, loader = accelerator.prepare(
        unet, clin_enc, optimizer, loader
    )

    # ── Step 3: training loop ─────────────────────────────────────────────────
    for epoch in range(EPOCHS):
        unet.train()
        clin_enc.train()
        epoch_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(loader, desc=f"LDM Epoch {epoch+1}/{EPOCHS}",
                    disable=not accelerator.is_main_process)

        for step, (z_base, z_future, cond) in enumerate(pbar):
            is_last_accum = ((step + 1) % ACCUM_STEPS == 0) or (step + 1 == len(loader))

            cond_emb = clin_enc(cond)

            # Classifier-free guidance dropout (15%)
            if torch.rand(1, device=accelerator.device).item() < 0.15:
                cond_emb = torch.zeros_like(cond_emb)

            B          = z_future.size(0)
            timesteps  = torch.randint(0, NUM_TIMESTEPS, (B,),
                                       device=accelerator.device).long()
            noise      = torch.randn_like(z_future)
            noisy_z    = scheduler.add_noise(z_future, noise, timesteps)
            unet_input = torch.cat([z_base, noisy_z], dim=1)

            # no_sync() suppresses DDP all-reduce on accumulation steps
            ctx = accelerator.no_sync(unet) if not is_last_accum else nullcontext()
            with ctx:
                with accelerator.autocast():
                    noise_pred = unet(x=unet_input, timesteps=timesteps, context=cond_emb)
                    loss = F.mse_loss(noise_pred, noise) / ACCUM_STEPS

                accelerator.backward(loss)

            if is_last_accum:
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        list(unet.parameters()) + list(clin_enc.parameters()), 1.0
                    )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            epoch_loss += loss.item() * ACCUM_STEPS  # un-scale for logging

        lr_sched.step()
        avg_loss = epoch_loss / len(loader)
        peak     = torch.cuda.max_memory_allocated() / 1e9
        torch.cuda.reset_peak_memory_stats()
        logger.info(
            f"Epoch {epoch+1:3d} | loss={avg_loss:.5f} "
            f"lr={lr_sched.get_last_lr()[0]:.2e}  peak={peak:.2f}GB",
        )

        if (epoch + 1) % 20 == 0 and accelerator.is_main_process:
            torch.save(accelerator.unwrap_model(unet).state_dict(),
                       CHECKPOINT_DIR_LDM / f"unet_epoch{epoch+1}.pt")
            torch.save(accelerator.unwrap_model(clin_enc).state_dict(),
                       CHECKPOINT_DIR_LDM / f"clin_enc_epoch{epoch+1}.pt")

    if accelerator.is_main_process:
        torch.save(accelerator.unwrap_model(unet).state_dict(), UNET_CHECKPOINT)
        torch.save(accelerator.unwrap_model(clin_enc).state_dict(), CLIN_CHECKPOINT)

    accelerator.end_training()
    logger.info("LDM training complete.")


if __name__ == "__main__":
    train_ldm()
