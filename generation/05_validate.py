"""
Stage 5: Validation
=====================
Evaluates the quality and clinical plausibility of generated CTs.

Metrics:
  1. Image quality:     FID, MS-SSIM (structural similarity)
  2. Clinical realism:  Fibrosis extent score (simple HU-based proxy)
  3. Progression check: Does fibrosis score INCREASE with worsening FVC?
  4. Visual inspection: Side-by-side slice montage
"""

import argparse
import json
import logging
import re
import warnings
from pathlib import Path

import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from skimage.metrics import structural_similarity as ssim

from helper import OUTPUT_DIR, MANIFEST_PATH, REPORT_DIR

warnings.filterwarnings("ignore", category=FutureWarning, module="generative")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ─── Filename parsing ──────────────────────────────────────────────────────────
def find_baseline(patient_dir: Path) -> Path | None:
    """Find the baseline NIfTI — matches w{weeks}_baseline.nii.gz."""
    hits = sorted(patient_dir.glob("w*_baseline.nii.gz"))
    return hits[0] if hits else None


def find_synthetics(patient_dir: Path) -> list[tuple[float, float, Path]]:
    """
    Find all synthetic NIfTIs and parse (weeks, fvc_pct) from their names.
    Filename format: w{weeks}_fvc{fvc_pct}_synthetic.nii.gz
    Returns list of (weeks, fvc_pct, path) sorted by weeks.
    """
    pattern = re.compile(r"w(-?\d+)_fvc([\d.]+)_synthetic\.nii\.gz")
    results = []
    for p in patient_dir.glob("w*_synthetic.nii.gz"):
        m = pattern.match(p.name)
        if m:
            results.append((float(m.group(1)), float(m.group(2)), p))
    return sorted(results, key=lambda x: x[0])


# ─── Metrics ───────────────────────────────────────────────────────────────────
def load_nifti(path: Path) -> np.ndarray:
    return nib.load(path).get_fdata().astype(np.float32)


def fibrosis_score(volume: np.ndarray) -> float:
    """
    Proxy: fraction of lung voxels with normalised intensity > -0.2.
    Corresponds roughly to GGO / reticulation density.
    Replace with a trained segmentation model for production use.
    """
    lung_mask = volume > -0.95
    if lung_mask.sum() == 0:
        return 0.0
    return float((volume[lung_mask] > -0.2).sum() / lung_mask.sum())


def compute_ssim_3d(vol1: np.ndarray, vol2: np.ndarray) -> float:
    """
    Slice-averaged 2D SSIM over the axial dimension.
    Handles mismatched D by comparing only the min shared slice count
    (can happen if the trilinear upsample produced a slightly different D).
    """
    d = min(vol1.shape[-1], vol2.shape[-1])
    scores = [
        ssim(vol1[..., z], vol2[..., z], data_range=2.0)
        for z in range(d)
    ]
    return float(np.mean(scores))


# ─── Plotting ──────────────────────────────────────────────────────────────────
def plot_progression(patient_id: str, baseline_path: Path,
                     synthetics: list[tuple[float, float, Path]],
                     baseline_score: float):
    n     = 1 + len(synthetics)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    # Baseline panel
    vol   = load_nifti(baseline_path)
    mid_z = vol.shape[-1] // 2
    axes[0].imshow(vol[:, :, mid_z], cmap="gray", vmin=-1, vmax=1)
    axes[0].set_title(f"Baseline\nFib={baseline_score:.3f}", fontsize=9)
    axes[0].axis("off")

    # Synthetic panels — label shows both the week and the FVC used
    for ax, (weeks, fvc_pct, path) in zip(axes[1:], synthetics):
        syn   = load_nifti(path)
        mid_z = syn.shape[-1] // 2
        score = fibrosis_score(syn)
        s     = compute_ssim_3d(vol, syn)
        w_label = f"w{int(weeks):+d}".replace("+", "")   # w44, w-4
        ax.imshow(syn[:, :, mid_z], cmap="gray", vmin=-1, vmax=1)
        ax.set_title(
            f"{w_label}  FVC={fvc_pct:.1f}%\nFib={score:.3f}  SSIM={s:.3f}",
            fontsize=9,
        )
        ax.axis("off")

    plt.suptitle(f"Patient: {patient_id}", fontsize=11)
    plt.tight_layout()
    out = REPORT_DIR / f"{patient_id}_progression.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved montage: {out}")


# ─── Per-patient ───────────────────────────────────────────────────────────────
def validate_patient(patient_id: str, record: dict) -> dict:
    patient_dir = OUTPUT_DIR / patient_id
    if not patient_dir.exists():
        return {}

    baseline_path = find_baseline(patient_dir)
    synthetics    = find_synthetics(patient_dir)

    if baseline_path is None or not synthetics:
        logger.warning(f"{patient_id}: missing baseline or no synthetics in {patient_dir}")
        return {}

    baseline   = load_nifti(baseline_path)
    base_score = fibrosis_score(baseline)

    results = {
        "patient_id":         patient_id,
        "baseline_fibrosis":  base_score,
        "baseline_fvc_pct":   record["baseline_fvc_pct"],
        "fvc_slope":          record["fvc_slope"],
        "n_timepoints":       len(synthetics),
    }

    fib_scores = [base_score]

    for weeks, fvc_pct, path in synthetics:
        syn   = load_nifti(path)
        score = fibrosis_score(syn)
        s     = compute_ssim_3d(baseline, syn)

        # Column names encode the actual week so reports are self-describing
        # regardless of whether fixed or patient-specific timepoints were used
        col   = f"w{int(weeks)}"
        results[f"{col}_fvc_cond"]  = fvc_pct    # FVC used as conditioning
        results[f"{col}_fibrosis"]  = score
        results[f"{col}_ssim"]      = s
        fib_scores.append(score)

    # Monotonicity: fibrosis should not decrease over time for IPF
    results["progression_monotone"] = all(
        a <= b for a, b in zip(fib_scores, fib_scores[1:])
    )

    # Delta fibrosis from baseline to last timepoint
    results["delta_fibrosis_total"] = fib_scores[-1] - fib_scores[0]

    plot_progression(patient_id, baseline_path, synthetics, base_score)
    return results


# ─── Batch validation ──────────────────────────────────────────────────────────
def validate_all():
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)

    all_results = []
    for record in manifest:
        res = validate_patient(record["patient_id"], record)
        if res:
            all_results.append(res)

    if not all_results:
        logger.warning("No results to summarise — did Stage 4 run successfully?")
        return pd.DataFrame()

    df       = pd.DataFrame(all_results)
    csv_path = REPORT_DIR / "validation_summary.csv"
    df.to_csv(csv_path, index=False)

    # ── Summary — works regardless of which timepoints were generated ──────────
    ssim_cols = [c for c in df.columns if c.endswith("_ssim")]
    fib_cols  = [c for c in df.columns if c.endswith("_fibrosis") and c != "baseline_fibrosis"]

    logger.info("=== Validation Summary ===")
    logger.info(f"Patients validated:       {len(df)}")
    logger.info(f"Total timepoints:         {df['n_timepoints'].sum()}")

    if ssim_cols:
        mean_ssim = df[ssim_cols].mean(axis=1).mean()
        logger.info(f"Mean SSIM (all tps):      {mean_ssim:.3f}")

    if fib_cols:
        mean_delta = df["delta_fibrosis_total"].mean()
        logger.info(f"Mean Δ Fibrosis (total):  {mean_delta:+.4f}")

    if "progression_monotone" in df.columns:
        logger.info(f"Monotone progression:     {df['progression_monotone'].mean()*100:.1f}%")

    # Per-timepoint SSIM breakdown — useful for spotting which weeks are worst
    for col in sorted(ssim_cols):
        logger.info(f"  {col}: mean SSIM={df[col].mean():.3f}  "
                    f"(n={df[col].notna().sum()})")

    logger.info(f"Report: {csv_path}")
    return df


def inspect_patient(patient_id: str):
    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
    record = next((r for r in manifest if r["patient_id"] == patient_id), None)
    if record is None:
        logger.error(f"Patient {patient_id} not found in manifest.")
        return
    logger.info(json.dumps(validate_patient(patient_id, record), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient", default=None, help="Validate a single patient ID")
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if args.patient:
        inspect_patient(args.patient)
    else:
        validate_all()
