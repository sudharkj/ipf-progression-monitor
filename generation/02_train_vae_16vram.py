"""
Stage 2: Train AutoencoderKL (VAE) — Accelerate multi-GPU edition - 16GB VRAM, full quality
=============================================================
Compresses 3D CT volumes to a compact latent space.
The LDM (Stage 3) will then operate in this latent space — much more efficient
than diffusion directly in image space.

Architecture: AutoencoderKL from MONAI Generative
  - Encoder: 3D CNN → mean/logvar
  - Decoder: latent → 3D CT volume
  - Perceptual loss (patch-based) + KL regularization
"""

import json
import warnings
import logging
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

warnings.filterwarnings("ignore", category=FutureWarning, module="generative")
warnings.filterwarnings("ignore", message=".*find_unused_parameters=True.*never has any unused parameters.*")

from generative.losses import PatchAdversarialLoss
from generative.networks.nets import AutoencoderKL, PatchDiscriminator

from helper import nullcontext, _apply_gradient_checkpointing, accelerator, init_logger, init_autoencoder, MANIFEST_PATH, CHECKPOINT_DIR_VAE, VAE_CHECKPOINT, VAE_CONFIG, DISC_NUM_CHANNELS, VAE_NUM_CHANNELS, LATENT_CHANNELS


logger = init_logger(__name__)

# ─── Config ────────────────────────────────────────────────────────────────────
EPOCHS          = 100
WARMUP_EPOCHS   = 20
LR              = 1e-4
KL_WEIGHT_MAX   = 3e-4   # annealed from 0 → 1e-3 over warmup epochs
                         # 1e-6 is too small — KL divergence increases
                         # monotonically without sufficient regularisation pressure
ADV_WEIGHT      = 0.05   # was 0.01 — discriminator collapsed to adv_d≈0.01

TRAIN_2D        = True
SLICES_PER_VOL  = 32
# Per-GPU batch size — must NOT scale with num_processes.
# accelerator.prepare(loader) already shards the dataset across GPUs,
# so each GPU sees total_slices/num_processes samples. Scaling batch size
# by num_processes makes batches enormous and reduces steps/epoch to ~3.
# With 174 patients × 8 slices = 1392 total, 2 GPUs, batch=128:
#   696 slices per GPU / 128 = ~5 steps/epoch. Still low — see SLICES_PER_VOL.
BATCH_SIZE_2D   = 128          # per GPU, fixed regardless of GPU count
# ACCUM_STEPS should be a small divisor of steps/epoch.
# With ~5 steps/epoch, ACCUM_STEPS=4 gives ~1 actual optimizer update/epoch
# which is fine — the large batch (128×4=512 effective) compensates.
# If you increase SLICES_PER_VOL to 32 (giving ~20 steps/epoch), raise to 4.
ACCUM_STEPS     = 4


# ─── Datasets ──────────────────────────────────────────────────────────────────
class IPFSliceDataset(Dataset):
    def __init__(self, manifest_path: Path):
        with open(manifest_path) as f:
            records = json.load(f)
        self.index = []
        for rec in records:
            vol  = np.load(rec["ct_path"], mmap_mode="r")
            d    = vol.shape[-1]
            step = max(1, d // SLICES_PER_VOL)
            for z in range(0, d, step):
                self.index.append((rec["ct_path"], z))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        path, z = self.index[idx]
        vol = np.load(path, mmap_mode="r")
        sl  = vol[:, :, z].astype(np.float32)
        return torch.from_numpy(sl.copy()).unsqueeze(0)


class IPFVolumeDataset(Dataset):
    def __init__(self, manifest_path: Path):
        with open(manifest_path) as f:
            self.records = json.load(f)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        vol = np.load(self.records[idx]["ct_path"]).astype(np.float32)
        return torch.from_numpy(vol).unsqueeze(0)


def get_dataloader(manifest_path: Path, train_2d: bool) -> DataLoader:
    ds         = IPFSliceDataset(manifest_path) if train_2d else IPFVolumeDataset(manifest_path)
    batch_size = BATCH_SIZE_2D if train_2d else 1
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2 * accelerator.num_processes,
        pin_memory=True,
        persistent_workers=True,
    )


# ─── Models ────────────────────────────────────────────────────────────────────
def build_autoencoder(spatial_dims: int) -> AutoencoderKL:
    model = init_autoencoder(spatial_dims)
    _apply_gradient_checkpointing(model)       # LEVER 3
    # force all parameters to contiguous memory layout BEFORE
    # DDP wraps the model. GroupNorm weights default to channels-last under
    # AMP which causes the bucket-view stride mismatch warning.
    return model.to(memory_format=torch.contiguous_format)


def build_discriminator(spatial_dims: int) -> PatchDiscriminator:
    model = PatchDiscriminator(
        spatial_dims=spatial_dims,
        num_layers_d=2,
        num_channels=DISC_NUM_CHANNELS,
        in_channels=1,
        out_channels=1,
        norm="instance",
    )
    return model.to(memory_format=torch.contiguous_format)


# ─── Training ──────────────────────────────────────────────────────────────────
def train_vae():
    CHECKPOINT_DIR_VAE.mkdir(parents=True, exist_ok=True)
    spatial_dims = 2 if TRAIN_2D else 3

    logger.info(
        f"VAE | mode={'2D' if TRAIN_2D else '3D'} | "
        f"channels={VAE_NUM_CHANNELS} | "
        f"GPUs={accelerator.num_processes} | "
        f"mp={accelerator.mixed_precision} | "
        f"grad_ckpt=ON | accum={ACCUM_STEPS}",
    )

    with accelerator.main_process_first():
        loader = get_dataloader(MANIFEST_PATH, TRAIN_2D)

    autoencoder   = build_autoencoder(spatial_dims)
    discriminator = build_discriminator(spatial_dims)

    opt_g = torch.optim.AdamW(autoencoder.parameters(),   lr=LR, weight_decay=1e-5)
    opt_d = torch.optim.AdamW(discriminator.parameters(), lr=LR, weight_decay=1e-5)

    autoencoder, discriminator, opt_g, opt_d, loader = accelerator.prepare(
        autoencoder, discriminator, opt_g, opt_d, loader
    )

    adv_loss = PatchAdversarialLoss(criterion="least_squares").to(accelerator.device)
    use_adv  = False

    for epoch in range(EPOCHS):
        if epoch == WARMUP_EPOCHS and not use_adv:
            use_adv = True
            logger.info(f"Epoch {epoch+1}: adversarial loss ENABLED")

        kl_weight = KL_WEIGHT_MAX * min(1.0, epoch / max(1, WARMUP_EPOCHS))

        autoencoder.train()
        discriminator.train()

        sum_recon = sum_kl = sum_adv_g = sum_adv_d = 0.0
        opt_g.zero_grad(set_to_none=True)
        opt_d.zero_grad(set_to_none=True)

        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}",
                    disable=not accelerator.is_main_process)

        for step, images in enumerate(pbar):
            is_last_accum = ((step + 1) % ACCUM_STEPS == 0) or (step + 1 == len(loader))

            # ── Generator ────────────────────────────────────────────────────
            # no_sync() suppresses DDP all-reduce on accumulation steps
            ctx = accelerator.no_sync(autoencoder) if not is_last_accum else nullcontext()
            with ctx:
                with accelerator.autocast():
                    recon, z_mu, z_sigma = autoencoder(images)
                    recon_loss = F.l1_loss(recon, images)
                    kl_loss    = 0.5 * torch.mean(
                        z_mu.pow(2) + z_sigma.pow(2) - torch.log(z_sigma.pow(2)) - 1
                    )
                    loss_g = (recon_loss + kl_weight * kl_loss) / ACCUM_STEPS

                    if use_adv:
                        logits_fake = discriminator(recon.contiguous().float())[-1]
                        adv_g_loss  = adv_loss(logits_fake, target_is_real=True,
                                               for_discriminator=False)
                        loss_g      = loss_g + (ADV_WEIGHT * adv_g_loss) / ACCUM_STEPS
                        sum_adv_g  += adv_g_loss.item()

                accelerator.backward(loss_g)

            if is_last_accum:
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(autoencoder.parameters(), 1.0)
                opt_g.step()
                opt_g.zero_grad(set_to_none=True)

            sum_recon += recon_loss.item()
            sum_kl    += kl_loss.item()

            # ── Discriminator ─────────────────────────────────────────────────
            if use_adv and is_last_accum:
                with accelerator.autocast():
                    logits_real   = discriminator(images.contiguous().float())[-1]
                    logits_fake_d = discriminator(recon.detach().contiguous().float())[-1]
                    loss_d = 0.5 * (
                        adv_loss(logits_real,   target_is_real=True,  for_discriminator=True) +
                        adv_loss(logits_fake_d, target_is_real=False, for_discriminator=True)
                    )
                accelerator.backward(loss_d)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(discriminator.parameters(), 1.0)
                opt_d.step()
                opt_d.zero_grad(set_to_none=True)
                sum_adv_d += loss_d.item()

            del images, recon, z_mu, z_sigma
            if use_adv:
                del logits_fake
                if is_last_accum:
                    del logits_real, logits_fake_d

        # ── End-of-epoch logging and checkpointing ───────────────────────────
        n    = len(loader)
        peak = torch.cuda.max_memory_allocated() / 1e9
        torch.cuda.reset_peak_memory_stats()
        logger.info(
            f"Epoch {epoch+1:3d} | "
            f"recon={sum_recon/n:.4f}  kl={sum_kl/n:.6f}  kl_w={kl_weight:.2e}  "
            f"adv_g={sum_adv_g/n:.4f}  adv_d={sum_adv_d/n:.4f}  "
            f"peak={peak:.2f}GB",
        )

        if (epoch + 1) % 10 == 0 and accelerator.is_main_process:
            unwrapped = accelerator.unwrap_model(autoencoder)
            ckpt = CHECKPOINT_DIR_VAE / f"autoencoder_epoch{epoch+1}.pt"
            torch.save(unwrapped.state_dict(), ckpt)
            logger.info(f"Checkpoint saved: {ckpt}")

    # Final save
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(autoencoder)
        torch.save(unwrapped.state_dict(), VAE_CHECKPOINT)
        torch.save({"spatial_dims": spatial_dims, "latent_channels": LATENT_CHANNELS}, VAE_CONFIG)

    # explicitly end training to trigger destroy_process_group()
    # and release NCCL resources cleanly before Python exits.
    accelerator.end_training()
    logger.info("VAE training complete.")


if __name__ == "__main__":
    train_vae()
