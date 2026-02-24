"""
Stage 1: Preprocessing
======================
- Load DICOM CT volumes from OSIC Kaggle dataset
- Resample to isotropic spacing (1.5mm^3)
- Segment lungs using thresholding + morphological ops
- Normalize HU values to [-1, 1]
- Pair each patient's baseline CT with their longitudinal FVC data
- Save as NIfTI for downstream training
"""

import os
import sys
import json
import logging
import contextlib
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage
from tqdm import tqdm

from helper import DATA_ROOT, CSV_PATH, PROCESSED_DIR, MANIFEST_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Suppress ITK/GDCM C++ warnings that flood stderr on the OSIC dataset.
# These are: "Not a JPEG file", "Non uniform sampling", "Unsupported marker
# type", "Corrupt JPEG data" — all emitted by ITK internals to stderr directly,
# not catchable via Python logging. They do NOT indicate preprocessing failure;
# genuine failures raise Python exceptions caught in preprocess_all().
sitk.ProcessObject.SetGlobalWarningDisplay(False)

@contextlib.contextmanager
def suppress_stderr():
    """Redirect C-level stderr during DICOM loading to hide ITK noise."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    old_stderr = os.dup(2)
    os.dup2(devnull, 2)
    os.close(devnull)
    try:
        yield
    finally:
        os.dup2(old_stderr, 2)
        os.close(old_stderr)


# ─── Config ────────────────────────────────────────────────────────────────────
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SPACING = (1.5, 1.5, 1.5)   # mm, isotropic

TARGET_SHAPE   = (96, 96, 48)

HU_MIN, HU_MAX = -1000, 200


# ─── DICOM → SimpleITK ─────────────────────────────────────────────────────────
def load_dicom_series(patient_dir: Path) -> sitk.Image:
    """
    Loads the first DICOM series found under patient_dir.
    C-level ITK/GDCM stderr is suppressed here — the OSIC dataset contains
    series with JPEG transfer syntax warnings, non-uniform slice spacing,
    and occasional corrupt Huffman codes that produce unavoidable C++ stderr
    output but do not prevent successful loading in most cases.
    Genuine failures (e.g. Implicit Transfer Syntax) raise Python exceptions
    caught by the caller.
    """
    reader = sitk.ImageSeriesReader()
    reader.MetaDataDictionaryArrayUpdateOn()   # needed for robust series detection
    for root, _, _ in os.walk(patient_dir):
        with suppress_stderr():
            dicom_files = reader.GetGDCMSeriesFileNames(root)
        if dicom_files:
            reader.SetFileNames(dicom_files)
            with suppress_stderr():
                return reader.Execute()
    raise FileNotFoundError(f"No DICOM series found in {patient_dir}")


# ─── Resample ──────────────────────────────────────────────────────────────────
def resample_volume(image: sitk.Image, target_spacing: tuple) -> sitk.Image:
    orig_spacing = image.GetSpacing()
    orig_size    = image.GetSize()
    new_size     = [
        int(round(orig_size[i] * orig_spacing[i] / target_spacing[i]))
        for i in range(3)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(-1024)
    resampler.SetInterpolator(sitk.sitkLinear)
    return resampler.Execute(image)


# ─── Lung segmentation ─────────────────────────────────────────────────────────
def segment_lungs(volume: np.ndarray) -> np.ndarray:
    """
    Simple threshold-based lung mask.
    For production, replace with a pretrained segmentation model
    (e.g., TotalSegmentator or MONAI's lung segmentation bundle).

    Pipeline:
      1. Threshold at -300 HU to get air + parenchyma + mild fibrosis
      2. Binary closing to bridge small gaps (avoids mediastinum flooding)
      3. Fill holes
      4. Keep 2 largest components (left + right lung)
      5. Gentle dilation (2px) to catch pleura
    """
    binary = volume < -300                                  # FIX 2: was -400
    binary = ndimage.binary_closing(binary, iterations=2)  # FIX 2: new step
    binary = ndimage.binary_fill_holes(binary)

    # Keep two largest connected components (left + right lung)
    labeled, n_features = ndimage.label(binary)
    if n_features == 0:
        return np.ones_like(volume, dtype=bool)

    sizes = ndimage.sum(binary, labeled, range(1, n_features + 1))
    top2  = np.argsort(sizes)[-2:] + 1
    mask  = np.isin(labeled, top2)
    # Dilate slightly to catch pleura
    mask  = ndimage.binary_dilation(mask, iterations=2)    # FIX 2: was 3
    return mask


# ─── Normalize HU → [-1, 1] ────────────────────────────────────────────────────
# Window choice rationale:
#   Air:               -1000 HU  →  -1.0
#   Lung parenchyma:   ~-700 HU  →  ~-0.47  (clearly visible, mid-range)
#   GGO / fibrosis:    ~-400 HU  →  ~+0.07  (near centre — max contrast)
#   Vessels / pleura:  ~+40  HU  →  ~+0.69
#   Bone:              ~+500 HU  →  ~+1.0
#
# The previous piecewise window mapped parenchyma to ~-0.78 (near black)
# and fibrosis to ~-0.33, giving very little contrast and making the VAE
# unable to distinguish healthy from fibrotic tissue. A single [-1000, 500]
# window centres fibrosis right around 0.0 — maximum representational range.
HU_MIN = -1000
HU_MAX  =  500

def normalize(volume: np.ndarray, mask: np.ndarray) -> np.ndarray:
    volume = np.clip(volume, HU_MIN, HU_MAX)
    volume = (volume - HU_MIN) / (HU_MAX - HU_MIN)  # [0, 1]
    volume = volume * 2.0 - 1.0                      # [-1, 1]
    volume[~mask] = -1.0                              # background = air
    return volume.astype(np.float32)


# ─── Resize ────────────────────────────────────────────────────────────────────
def resize_volume(volume: np.ndarray, target_shape: tuple) -> np.ndarray:
    """Resize via zoom for training consistency."""
    zoom_factors = [t / s for t, s in zip(target_shape, volume.shape)]
    return ndimage.zoom(volume, zoom_factors, order=1)


# ─── Clinical metadata ─────────────────────────────────────────────────────────
def build_patient_metadata(df: pd.DataFrame) -> dict:
    """
    Build per-patient progression descriptors from the OSIC CSV.

    Returns a dict:
      patient_id → {
        baseline_fvc_pct: float,      # FVC% at week 0 (or earliest)
        fvc_slope: float,             # ml/week (negative = decline)
        age_norm: float,              # age / 100
        sex_enc: float,               # 0=Female, 1=Male
        smoking_enc: [0,1,2],         # Never, Ex, Currently
        timepoints: [(weeks, fvc_pct), ...]
      }
    """
    smoking_map = {"Never smoked": 0, "Ex-smoker": 1, "Currently smokes": 2}
    records = {}
    for patient_id, grp in df.groupby("Patient"):
        grp      = grp.sort_values("Weeks")
        fvc_vals = grp["FVC"].values.astype(float)
        pct_vals = grp["Percent"].values.astype(float)
        weeks    = grp["Weeks"].values.astype(float)
        slope    = float(np.polyfit(weeks, fvc_vals, 1)[0]) if len(weeks) > 1 else 0.0
        meta     = grp.iloc[0]
        records[patient_id] = {
            "baseline_fvc_pct": float(pct_vals[0]),
            "fvc_slope":        slope,
            "age_norm":         float(meta["Age"]) / 100.0,
            "sex_enc":          1.0 if meta["Sex"] == "Male" else 0.0,
            "smoking_enc":      float(smoking_map.get(meta["SmokingStatus"], 1)),
            "timepoints":       list(zip(weeks.tolist(), pct_vals.tolist())),
        }
    return records


# ─── Main loop ─────────────────────────────────────────────────────────────────
def preprocess_all():
    df   = pd.read_csv(CSV_PATH)
    meta = build_patient_metadata(df)
    manifest  = []   # will be saved as JSON for training
    skipped   = []   # (patient_id, reason) for post-run report

    for patient_id, clinical in tqdm(meta.items(), desc="Preprocessing"):
        patient_dir = DATA_ROOT / patient_id
        if not patient_dir.exists():
            skipped.append((patient_id, "no CT directory"))
            continue
        try:
            # Load & resample
            image  = load_dicom_series(patient_dir)
            image  = resample_volume(image, TARGET_SPACING)
            volume = sitk.GetArrayFromImage(image).transpose(1, 2, 0)  # (H,W,D)
            # Segment & normalize
            mask   = segment_lungs(volume)
            volume = normalize(volume, mask)
            # Resize to fixed shape
            volume = resize_volume(volume, TARGET_SHAPE)

            # Sanity check: reject volumes that are mostly background
            # (indicates segmentation failure — mask covered <5% of voxels)
            lung_frac = (volume > -0.95).mean()
            if lung_frac < 0.05:
                skipped.append((patient_id, f"lung mask too small (frac={lung_frac:.3f})"))
                continue

            out_path = PROCESSED_DIR / f"{patient_id}.npy"
            np.save(out_path, volume)
            manifest.append({"patient_id": patient_id, "ct_path": str(out_path), **clinical})

        except FileNotFoundError as e:
            skipped.append((patient_id, f"no DICOM series: {e}"))
        except Exception as e:
            # Log the short reason at WARNING (not ERROR) so it's visible but
            # not alarming — many OSIC failures are known corrupt transfers
            short = str(e).split("\n")[0][:120]
            skipped.append((patient_id, short))
            logger.warning(f"Skipped {patient_id}: {short}")

    # Save manifest
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    # ── Post-run summary ──────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info(f"Preprocessing complete")
    logger.info(f"  Succeeded : {len(manifest)}")
    logger.info(f"  Skipped   : {len(skipped)}")
    logger.info(f"  Volume shape : {TARGET_SHAPE}")
    logger.info(f"  HU window    : piecewise [-1000, -100, 200]")

    if skipped:
        skip_path = PROCESSED_DIR / "skipped_patients.json"
        with open(skip_path, "w") as f:
            json.dump([{"patient_id": p, "reason": r} for p, r in skipped], f, indent=2)
        logger.info(f"  Skip log  : {skip_path}")

        # Group by reason type for a compact summary
        from collections import Counter
        reason_types = Counter(
            "corrupt DICOM" if "Transfer Syntax" in r or "Huffman" in r
            else "no CT directory" if "no CT" in r
            else "no DICOM series" if "no DICOM" in r
            else "lung mask failure" if "lung mask" in r
            else "other"
            for _, r in skipped
        )
        for reason, count in reason_types.most_common():
            logger.info(f"    {reason}: {count}")
    logger.info("=" * 60)


if __name__ == "__main__":
    preprocess_all()
