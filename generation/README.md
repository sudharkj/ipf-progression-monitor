# IPF Synthetic CT Progression Pipeline

Generate synthetic longitudinal CT scans for Idiopathic Pulmonary Fibrosis (IPF)
conditioned on clinical progression data from the OSIC Kaggle dataset.

---

## Architecture

```
Baseline CT ──────────────────────────────────────┐
                                                   ▼
                                         ┌─────────────────┐
                                         │  AutoencoderKL  │  (Stage 2)
                                         │  (3D VAE)       │
                                         └────────┬────────┘
                                                  │ z_baseline
                                                  ▼
Clinical features ──► ClinicalEncoder ──► cross-attention
[FVC%, slope, age,                                │
 sex, smoking,                                    ▼
 weeks_ahead]                          ┌─────────────────┐
                                       │  Conditional    │  (Stage 3)
                                       │  Diffusion UNet │
                                       └────────┬────────┘
                                                │ z_synthetic
                                                ▼
                                       ┌─────────────────┐
                                       │  VAE Decoder    │
                                       └────────┬────────┘
                                                │
                                       Synthetic Follow-up CT  (Stage 4)
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download OSIC data from Kaggle
```bash
kaggle competitions download -c osic-pulmonary-fibrosis-progression
unzip osic-pulmonary-fibrosis-progression.zip -d data/
```

### 3. Preprocess
```bash
python 01_preprocess.py
# Output: data/processed/<patient_id>.npy + manifest.json
```

### 4. Train VAE (AutoencoderKL)
```bash
accelerate launch 02_train_vae_16vram.py
# ~12-24 hours on A100; ~48h on V100
# Output: checkpoints/vae/autoencoder_final.pt
```

### 5. Train Conditional LDM
```bash
accelerate launch 03_train_ldm.py
# ~24-48 hours on A100
# Output: checkpoints/ldm/unet_final.pt + clin_enc_final.pt
```

### 6. Generate synthetic CTs
```bash
# All patients, 1yr and 2yr timepoints (default)
accelerate launch 04_generate.py

# Specific patients + timepoints
accelerate launch 04_generate.py --patients ID00007637202177411956430 --timepoints 5
```

### 7. Validate
```bash
python 05_validate.py
# Produces: outputs/validation/validation_summary.csv
#           outputs/validation/<patient_id>_progression.png

# Inspect a single patient
python 05_validate.py --patient ID00007637202177411956430
```

---

## Design Decisions

### Why Latent Diffusion (not image-space)?
3D CT volumes at 128×128×64 are ~4M voxels. Running diffusion directly in image
space requires enormous compute. The VAE compresses this ~8× in each spatial dim,
so the LDM operates on a ~4×16×16×8 latent — 100× fewer elements.

### Why concatenate z_baseline instead of using it as conditioning only?
Concatenating the baseline latent as extra input channels gives the UNet direct
spatial access to the source anatomy, making local correspondences easier to learn
(analogous to Pix2Pix). Clinical features via cross-attention provide global
severity control.

### The simulation limitation
OSIC only has **baseline** CTs. The "future" CT used during training is a
heuristic simulation (adding noise to lower lung zones). This teaches the model
the *direction* of change but not precise fibrosis morphology.

### Classifier-Free Guidance (CFG)
During training, 15% of conditioning vectors are zeroed out, teaching the model
an unconditional mode. At inference, CFG interpolates between unconditional and
conditional predictions, controlled by `GUIDANCE_SCALE` (default 7.5). Higher
values = stronger adherence to the clinical condition.

---

## GPU Memory Guide

| Volume shape  | VRAM needed (VAE) | VRAM needed (LDM) |
|---------------|-------------------|-------------------|
| 128×128×64    | ~12 GB            | ~16 GB            |
| 96×96×48      | ~8 GB             | ~10 GB            |
| 64×64×32      | ~5 GB             | ~7 GB             |

Reduce `TARGET_SHAPE` in `01_preprocess.py` if constrained.

---

## Validation Metrics

| Metric               | Tool                    | What it checks                    |
|----------------------|-------------------------|-----------------------------------|
| MS-SSIM              | scikit-image            | Structural similarity to baseline |
| Fibrosis score       | HU threshold proxy      | Plausible fibrosis distribution   |
| Monotone progression | Custom                  | Fibrosis increases over time      |
| FID                  | pytorch-fid (optional)  | Distribution realism              |

For clinical-grade validation, have a radiologist score the generated images
using the Fleischner Society visual scoring criteria for UIP pattern.

---

## Citation / Related Work

- MONAI Generative: https://github.com/Project-MONAI/GenerativeModels
- OSIC Dataset: https://www.kaggle.com/c/osic-pulmonary-fibrosis-progression
- LDM paper: Rombach et al., "High-Resolution Image Synthesis with Latent Diffusion Models", CVPR 2022
- MAISI (3D CT LDM): https://arxiv.org/abs/2409.11169
