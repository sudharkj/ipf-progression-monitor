# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # IPF Progression Monitoring via MedGemma Agentic Workflow
# ### MedGemma Impact Challenge Submission
#
# **Title:** AI Pulmonologist: Multi-Temporal CT Reasoning Agent for IPF Progression Risk Assessment
#
# **Core Innovation:** MedGemma 1.5 as an **agentic reasoning system** that:
# 1. Analyzes baseline and follow-up CT scans independently
# 2. Performs explicit **temporal comparison** between time points
# 3. Generates structured clinical narratives with quantified progression indicators
# 4. Self-assesses confidence and flags cases requiring human review
# 5. Produces actionable recommendations
#
# **Why this is novel:**
# - First application of MedGemma 1.5's longitudinal CT capability to IPF progression
# - Agent **explicitly reasons** about change rather than just classifying images
# - Outputs are interpretable clinical narratives, not black-box predictions
# - Human-in-the-loop by design: agent indicates when radiologist review is essential
#
# **Clinical use case:** 
# In IPF, early detection of progression (FVC decline ≥5% or worsening fibrosis) determines antifibrotic therapy decisions. This agentic system provides **immediate, structured progression assessment** enabling earlier identification of rapid progressors.

# %% [markdown]
# ## 0. Environment Setup

# %%
# Install required packages
# !pip install -q --upgrade transformers>=4.50.0
# !pip install -q nibabel pydicom pillow numpy pandas tqdm torch accelerate bitsandbytes gradio matplotlib scikit-image

# %%
import os
import json
import re
import warnings
import numpy as np
import pandas as pd
import nibabel as nib
from pathlib import Path
from PIL import Image
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig

warnings.filterwarnings('ignore')

# Configuration
MODEL_ID = 'google/medgemma-1.5-4b-it'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MAX_SLICES = 12

print(f'Device: {DEVICE}')
print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"}')

# %% [markdown]
# ## 1. Load MedGemma 1.5 Model

# %%
# 4-bit quantization for memory efficiency
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

print('Loading MedGemma 1.5 4B...')
processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map='auto',
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
)
model.eval()
print('Model loaded successfully')

if torch.cuda.is_available():
    print(f'GPU memory allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB')

# %% [markdown]
# ## 2. Data Loading Pipeline
#
# **Data format:**
# ```
# data/output/synthetic_cts/
#     patient_001/
#         w-06_baseline.nii.gz              ← Baseline at week -6
#         w044_fvc071.3_synthetic.nii.gz    ← Follow-up at week 44, FVC=71.3%
# ```
#
# **Key points:**
# - Can have negative baseline weeks (w-06)
# - FVC is encoded as percentage (071.3 → 71.3%)
# - Uses your fibrosis scoring function
# - Image is already [-1, 1] normalization

# %%
import nibabel as nib
import re
from pathlib import Path
from typing import List, Tuple, Optional
from PIL import Image
import numpy as np


def parse_filename_metadata(filename: str) -> dict:
    """
    Parse synthetic CT filenames.
    
    Formats:
        - w-06_baseline.nii.gz → week=-6, fvc_pct=None, is_baseline=True
        - w044_fvc071.3_synthetic.nii.gz → week=44, fvc_pct=71.3, is_baseline=False
    
    Returns:
        {
            'week': int (can be negative),
            'fvc_pct': float (0-100 range) or None,
            'is_baseline': bool,
            'filename': str
        }
    """
    # Match baseline: w{-digits}_baseline.nii.gz
    baseline_pattern = re.compile(r'w(-?\d+)_baseline\.nii\.gz')
    m = baseline_pattern.match(filename)
    if m:
        return {
            'week': int(m.group(1)),
            'fvc_pct': None,
            'is_baseline': True,
            'filename': filename
        }
    
    # Match synthetic: w{-digits}_fvc{decimal}_synthetic.nii.gz
    synthetic_pattern = re.compile(r'w(-?\d+)_fvc([\d.]+)_synthetic\.nii\.gz')
    m = synthetic_pattern.match(filename)
    if m:
        return {
            'week': int(m.group(1)),
            'fvc_pct': float(m.group(2)),
            'is_baseline': False,
            'filename': filename
        }
    
    raise ValueError(f'Cannot parse filename: {filename}')


def load_nifti_volume(nifti_path: Path, n_slices: int = 12) -> Tuple[List[Image.Image], np.ndarray]:
    """
    Load NIfTI (.nii.gz) CT volume and convert to PIL images.
    
    Args:
        nifti_path: Path to .nii.gz file
        n_slices: Number of slices to sample evenly
    
    Returns:
        (pil_images, raw_volume)
        - pil_images: List of PIL RGB images with lung windowing applied
        - raw_volume: Raw 3D numpy array for fibrosis scoring
    """
    # Load NIfTI file
    nii = nib.load(str(nifti_path))
    volume = nii.get_fdata().astype(np.float32)  # 3D array: (x, y, z)
    
    if volume.ndim != 3:
        raise ValueError(f'Expected 3D volume, got shape {volume.shape}')
    
    # Use z-axis (last dimension) for axial slices
    num_total_slices = volume.shape[2]
    
    # Even sampling
    if num_total_slices <= n_slices:
        slice_indices = list(range(num_total_slices))
    else:
        slice_indices = [
            int(round(i / (n_slices - 1) * (num_total_slices - 1)))
            for i in range(n_slices)
        ]
    
    pil_images = []
    
    for idx in slice_indices:
        slice_2d = volume[:, :, idx]  # Extract axial slice
        
        # Apply lung windowing: WC=-600 HU, WW=1500 HU
        # Your data is already normalized to [-1, 1] range
        # Map [-1, 1] → [0, 255] for visualization
        slice_display = np.clip(slice_2d, -1, 1)
        slice_display = ((slice_display + 1) / 2 * 255).astype(np.uint8)
        
        # Convert to RGB (MedGemma expects 3 channels)
        rgb = np.stack([slice_display] * 3, axis=-1)
        
        # Create PIL image and resize to 512x512
        pil_img = Image.fromarray(rgb, mode='RGB')
        pil_img = pil_img.resize((512, 512), Image.LANCZOS)
        
        pil_images.append(pil_img)
    
    return pil_images, volume


def fibrosis_score(volume: np.ndarray) -> float:
    """
    Proxy fibrosis score from your validation script.
    Fraction of lung voxels with normalized intensity > -0.2.
    Corresponds roughly to GGO / reticulation density.
    """
    lung_mask = volume > -0.95
    if lung_mask.sum() == 0:
        return 0.0
    return float((volume[lung_mask] > -0.2).sum() / lung_mask.sum())


def find_patient_timepoints(patient_dir: Path) -> List[Tuple[Path, dict]]:
    """
    Find all NIfTI timepoints for a patient and parse metadata.
    
    Returns:
        List of (nifti_path, metadata_dict) tuples sorted by week
    """
    nifti_files = list(patient_dir.glob('*.nii.gz'))
    
    if not nifti_files:
        raise ValueError(f'No .nii.gz files found in {patient_dir}')
    
    timepoints = []
    for nifti_file in nifti_files:
        try:
            metadata = parse_filename_metadata(nifti_file.name)
            timepoints.append((nifti_file, metadata))
        except ValueError as e:
            print(f'WARNING: Skipping {nifti_file.name}: {e}')
    
    # Sort by week (handles negative weeks correctly)
    timepoints.sort(key=lambda x: x[1]['week'])
    
    return timepoints


def get_baseline_and_followup(
    patient_dir: Path
) -> Tuple[Optional[Tuple[Path, dict]], Optional[Tuple[Path, dict]]]:
    """
    Get baseline and first follow-up timepoint for a patient.
    
    Returns:
        (baseline, followup) where each is (nifti_path, metadata) or None
    """
    timepoints = find_patient_timepoints(patient_dir)
    
    if not timepoints:
        return None, None
    
    # Find explicit baseline
    baseline = next((tp for tp in timepoints if tp[1]['is_baseline']), None)
    
    # If no explicit baseline, use earliest timepoint
    if baseline is None:
        baseline = timepoints[0]
    
    # Find first follow-up after baseline
    baseline_week = baseline[1]['week']
    followup = next(
        (tp for tp in timepoints if tp[1]['week'] > baseline_week and not tp[1]['is_baseline']),
        None
    )
    
    return baseline, followup


# %% [markdown]
# ## 3. Agentic Reasoning Prompts
#
# The key to the agentic workflow is **structured prompting** that forces the model to:
# 1. Analyze each timepoint independently first
# 2. Explicitly compare and quantify changes
# 3. Reason about clinical significance
# 4. Self-assess confidence
# 5. Generate actionable recommendations

# %%
BASELINE_ANALYSIS_PROMPT = """You are a thoracic radiologist analyzing a baseline chest CT scan from a patient with idiopathic pulmonary fibrosis (IPF). These images show {n_slices} axial slices sampled evenly from apex to base using a lung window (WC=-600 HU, WW=1500 HU).

Provide a structured baseline assessment:

**1. ANATOMICAL DISTRIBUTION**
- Primary involvement: [Basal / Diffuse / Upper lobe / Peripheral]
- Bilateral symmetry: [Yes / No - describe asymmetry]

**2. FIBROSIS PATTERN**
- Honeycombing: [Absent / Mild / Moderate / Extensive] - specify location
- Ground-glass opacity: [Absent / Present] - percentage of affected parenchyma
- Traction bronchiectasis: [Absent / Present] - severity
- Reticulation: [Absent / Mild / Moderate / Severe]

**3. QUANTITATIVE EXTENT**
- Visual fibrosis score (0-100% of lung parenchyma affected): [X%]
- Most affected lobes: [list in order]

**4. SEVERITY CLASSIFICATION**
- Overall IPF severity: [Mild / Moderate / Severe / Advanced]
- Rationale: [1-2 sentences]

Be specific and quantitative. This baseline will be compared to future scans to assess progression."""


FOLLOWUP_ANALYSIS_PROMPT = """You are a thoracic radiologist analyzing a follow-up chest CT scan from a patient with idiopathic pulmonary fibrosis (IPF). These images show {n_slices} axial slices sampled evenly from apex to base using a lung window (WC=-600 HU, WW=1500 HU).

This is a **follow-up scan** taken {interval} after the baseline. Analyze this timepoint independently:

**1. CURRENT ANATOMICAL DISTRIBUTION**
- Primary involvement: [Basal / Diffuse / Upper lobe / Peripheral]
- Bilateral symmetry: [Yes / No - describe]

**2. CURRENT FIBROSIS PATTERN**
- Honeycombing: [Absent / Mild / Moderate / Extensive] - specify location
- Ground-glass opacity: [Absent / Present] - percentage
- Traction bronchiectasis: [Absent / Present] - severity
- Reticulation: [Absent / Mild / Moderate / Severe]

**3. QUANTITATIVE EXTENT**
- Visual fibrosis score (0-100% of lung parenchyma affected): [X%]
- Most affected lobes: [list]

**4. SEVERITY CLASSIFICATION**
- Overall IPF severity: [Mild / Moderate / Severe / Advanced]

Be specific and quantitative. Next, you will compare this to the baseline."""


PROGRESSION_COMPARISON_PROMPT = """You are a thoracic radiologist performing a **temporal comparison** between two CT scans from an IPF patient. The time interval is {interval}.

**BASELINE ASSESSMENT:**
{baseline_report}

**FOLLOW-UP ASSESSMENT:**
{followup_report}

Now perform explicit temporal reasoning:

**1. CHANGE DETECTION**
For each feature, quantify the change:
- Honeycombing: [Stable / Increased / Decreased] - describe specific changes
- Ground-glass opacity: [Stable / Increased / Decreased] - quantify percentage change
- Traction bronchiectasis: [Stable / Worsened / Improved]
- Reticulation: [Stable / Increased / Decreased]
- Overall fibrosis extent: Baseline {baseline_score} → Follow-up {followup_score} = [{delta} change]

**2. PROGRESSION ASSESSMENT**
- Radiological progression: [Yes / No / Equivocal]
- Confidence: [High / Medium / Low] - explain reasoning
- Rate of progression: [Rapid / Moderate / Slow / None]

**3. PREDICTED FVC IMPACT**
Based on the radiological changes:
- Predicted FVC decline: [<5% / 5-10% / >10% / Unable to estimate]
- Rationale: [How do the CT changes correlate with expected lung function?]

**4. CLINICAL SIGNIFICANCE**
- Clinically significant progression: [Yes / No / Uncertain]
- Would this change management? [Yes - specify how / No - continue monitoring]

**5. CONFIDENCE & UNCERTAINTY**
- Overall confidence in progression assessment: [High / Medium / Low]
- Key sources of uncertainty: [List any ambiguities or limitations]
- Recommend additional review: [Yes - formal radiologist review needed / No - agent assessment sufficient]

**6. ACTIONABLE RECOMMENDATION**
- Suggested clinical action: [Continue current monitoring / Repeat PFT within 1 month / Consider antifibrotic escalation / Urgent pulmonology consult / Other - specify]
- Rationale: [1-2 sentences]

Be direct and actionable. This assessment will inform clinical decision-making."""


def build_messages(images: List[Image.Image], prompt: str) -> List[dict]:
    """Build MedGemma multi-image conversation format."""
    content = [{'type': 'image', 'image': img} for img in images]
    content.append({'type': 'text', 'text': prompt})
    return [{'role': 'user', 'content': content}]


def extract_metadata_from_narrative(text: str, field: str) -> str:
    """Simple extraction by looking for section headers."""
    lines = text.split('\n')
    for i, line in enumerate(lines):
        if field.upper() in line.upper():
            for j in range(i+1, len(lines)):
                if lines[j].strip():
                    return lines[j].strip()
    return 'Not specified'


@torch.no_grad()
def generate_clinical_narrative(images: List[Image.Image], prompt: str, max_tokens: int = 500) -> str:
    """Run MedGemma inference and return generated text."""
    messages = build_messages(images, prompt)
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors='pt',
        return_dict=True,
    ).to(DEVICE)
    
    input_len = inputs['input_ids'].shape[-1]
    generation_output = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        do_sample=False,
        temperature=1.0,
    )
    
    generated_text = processor.decode(
        generation_output[0][input_len:],
        skip_special_tokens=True
    )
    return generated_text.strip()


# %% [markdown]
# ## 4. Agentic Workflow Execution

# %%
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, List
import numpy as np
import pandas as pd
import json


@dataclass
class ProgressionReport:
    """Structured output from the agentic system."""
    patient_id: str
    baseline_week: int
    followup_week: int
    interval_weeks: int
    baseline_fvc_pct: Optional[float]  # FVC as percentage (0-100)
    followup_fvc_pct: Optional[float]  # FVC as percentage (0-100)
    baseline_fibrosis: float  # Computed fibrosis score
    followup_fibrosis: float  # Computed fibrosis score
    baseline_narrative: str
    followup_narrative: str
    progression_narrative: str
    confidence: str
    needs_review: bool
    recommendation: str
    predicted_fvc_decline_pct: Optional[float]  # Agent's prediction
    timestamp: str


def run_agentic_progression_analysis_fixed(
    patient_id: str,
    baseline_nifti: Path,
    followup_nifti: Path,
    baseline_meta: dict,
    followup_meta: dict
) -> ProgressionReport:
    """
    Full agentic workflow matching your exact data format.
    
    Args:
        patient_id: Patient identifier
        baseline_nifti: Path to baseline .nii.gz
        followup_nifti: Path to follow-up .nii.gz
        baseline_meta: Parsed metadata from baseline filename
        followup_meta: Parsed metadata from follow-up filename
    
    Returns:
        ProgressionReport with all assessments + validation metrics
    """
    interval_weeks = followup_meta['week'] - baseline_meta['week']
    interval_months = interval_weeks / 4.33  # More accurate than /4
    interval_desc = f'{interval_weeks} weeks ({interval_months:.1f} months)'
    
    print(f'\n{"="*70}')
    print(f'Agentic Analysis: Patient {patient_id}')
    print(f'Baseline:  Week {baseline_meta["week"]:+4d}')
    print(f'Follow-up: Week {followup_meta["week"]:+4d} | FVC: {followup_meta["fvc_pct"]:.1f}%')
    print(f'Interval:  {interval_weeks} weeks')
    print(f'{"="*70}\\n')
    
    # ── Step 1: Load baseline CT and compute fibrosis ────────────────────────
    print('[Step 1/3] Analyzing baseline CT...')
    baseline_images, baseline_volume = load_nifti_volume(baseline_nifti, n_slices=12)
    baseline_fib = fibrosis_score(baseline_volume)
    
    baseline_prompt = BASELINE_ANALYSIS_PROMPT.format(n_slices=len(baseline_images))
    baseline_narrative = generate_clinical_narrative(baseline_images, baseline_prompt, max_tokens=400)
    
    baseline_score_text = extract_metadata_from_narrative(baseline_narrative, 'Visual fibrosis score')
    print(f'  Visual fibrosis score: {baseline_score_text}')
    print(f'  Computed fibrosis score: {baseline_fib:.3f}')
    
    # ── Step 2: Load follow-up CT and compute fibrosis ───────────────────────
    print('[Step 2/3] Analyzing follow-up CT...')
    followup_images, followup_volume = load_nifti_volume(followup_nifti, n_slices=12)
    followup_fib = fibrosis_score(followup_volume)
    
    followup_prompt = FOLLOWUP_ANALYSIS_PROMPT.format(
        n_slices=len(followup_images),
        interval=interval_desc
    )
    followup_narrative = generate_clinical_narrative(followup_images, followup_prompt, max_tokens=400)
    
    followup_score_text = extract_metadata_from_narrative(followup_narrative, 'Visual fibrosis score')
    print(f'  Visual fibrosis score: {followup_score_text}')
    print(f'  Computed fibrosis score: {followup_fib:.3f}')
    print(f'  Δ Fibrosis: {followup_fib - baseline_fib:+.3f}')
    
    # ── Step 3: Temporal comparison with FVC context ─────────────────────────
    print('[Step 3/3] Performing temporal reasoning...')
    
    # Compute visual score delta
    try:
        bs = float(baseline_score_text.replace('%','').split()[0])
        fs = float(followup_score_text.replace('%','').split()[0])
        delta_visual = fs - bs
        delta_str = f'{delta_visual:+.1f}%'
    except:
        delta_str = 'unable to quantify'
    
    # Add FVC context to prompt if available
    fvc_context = ""
    if followup_meta['fvc_pct'] is not None:
        fvc_context = f"\n\nNote: This patient's FVC at follow-up was measured at {followup_meta['fvc_pct']:.1f}% predicted."
    
    progression_prompt = PROGRESSION_COMPARISON_PROMPT.format(
        interval=interval_desc,
        baseline_report=baseline_narrative,
        followup_report=followup_narrative,
        baseline_score=baseline_score_text,
        followup_score=followup_score_text,
        delta=delta_str
    ) + fvc_context
    
    progression_narrative = generate_clinical_narrative(
        baseline_images + followup_images,
        progression_prompt,
        max_tokens=600
    )
    
    # ── Extract structured fields ────────────────────────────────────────────
    confidence = extract_metadata_from_narrative(progression_narrative, 'Overall confidence')
    needs_review_text = extract_metadata_from_narrative(progression_narrative, 'Recommend additional review')
    needs_review = 'yes' in needs_review_text.lower()
    recommendation = extract_metadata_from_narrative(progression_narrative, 'Suggested clinical action')
    
    # Extract predicted FVC decline percentage
    predicted_fvc_text = extract_metadata_from_narrative(progression_narrative, 'Predicted FVC decline')
    predicted_fvc_pct = None
    try:
        # Parse strings like "5-10%" or ">10%" or "<5%"
        match = re.search(r'(\d+)-(\d+)%', predicted_fvc_text)
        if match:
            predicted_fvc_pct = (float(match.group(1)) + float(match.group(2))) / 2
        else:
            match = re.search(r'>(\d+)%', predicted_fvc_text)
            if match:
                predicted_fvc_pct = float(match.group(1)) + 2.5
            else:
                match = re.search(r'<(\d+)%', predicted_fvc_text)
                if match:
                    predicted_fvc_pct = float(match.group(1)) / 2
    except:
        pass
    
    # Determine if progression detected
    progression_detected = (followup_fib > baseline_fib) or ('progression' in progression_narrative.lower() and 'yes' in progression_narrative.lower())
    
    print(f'  Progression detected: {"Yes" if progression_detected else "No/Equivocal"}')
    print(f'  Confidence: {confidence}')
    print(f'  Predicted FVC decline: {predicted_fvc_text}')
    print(f'  Needs radiologist review: {needs_review}')
    print(f'  Recommendation: {recommendation[:80]}...')
    
    return ProgressionReport(
        patient_id=patient_id,
        baseline_week=baseline_meta['week'],
        followup_week=followup_meta['week'],
        interval_weeks=interval_weeks,
        baseline_fvc_pct=baseline_meta['fvc_pct'],
        followup_fvc_pct=followup_meta['fvc_pct'],
        baseline_fibrosis=baseline_fib,
        followup_fibrosis=followup_fib,
        baseline_narrative=baseline_narrative,
        followup_narrative=followup_narrative,
        progression_narrative=progression_narrative,
        confidence=confidence,
        needs_review=needs_review,
        recommendation=recommendation,
        predicted_fvc_decline_pct=predicted_fvc_pct,
        timestamp=datetime.now().isoformat()
    )


# ============================================================================
# BATCH PROCESSING
# ============================================================================

def process_all_patients_fixed(data_dir: Path, output_path: Path) -> List[ProgressionReport]:
    """
    Run agentic workflow on all synthetic patients.
    
    Args:
        data_dir: Root directory containing patient folders
        output_path: Where to save JSON results
    
    Returns:
        List of ProgressionReport objects
    """
    patients = sorted([p for p in data_dir.iterdir() if p.is_dir()])
    reports = []
    errors = []
    
    print(f'Processing {len(patients)} patients...\n')
    
    for patient_dir in patients:
        patient_id = patient_dir.name
        
        try:
            # Find baseline and follow-up
            baseline, followup = get_baseline_and_followup(patient_dir)
            
            if baseline is None or followup is None:
                print(f'SKIP {patient_id}: Insufficient timepoints')
                errors.append({'patient': patient_id, 'error': 'Insufficient timepoints'})
                continue
            
            baseline_path, baseline_meta = baseline
            followup_path, followup_meta = followup
            
            # Run agentic analysis
            report = run_agentic_progression_analysis_fixed(
                patient_id=patient_id,
                baseline_nifti=baseline_path,
                followup_nifti=followup_path,
                baseline_meta=baseline_meta,
                followup_meta=followup_meta
            )
            
            reports.append(report)
            
        except Exception as e:
            print(f'ERROR {patient_id}: {str(e)}')
            import traceback
            traceback.print_exc()
            errors.append({'patient': patient_id, 'error': str(e)})
    
    # ── Save results ─────────────────────────────────────────────────────────
    output_data = []
    for r in reports:
        output_data.append({
            'patient_id': r.patient_id,
            'baseline_week': r.baseline_week,
            'followup_week': r.followup_week,
            'interval_weeks': r.interval_weeks,
            'baseline_fvc_pct': r.baseline_fvc_pct,
            'followup_fvc_pct': r.followup_fvc_pct,
            'baseline_fibrosis': r.baseline_fibrosis,
            'followup_fibrosis': r.followup_fibrosis,
            'delta_fibrosis': r.followup_fibrosis - r.baseline_fibrosis,
            'confidence': r.confidence,
            'needs_review': r.needs_review,
            'recommendation': r.recommendation,
            'predicted_fvc_decline_pct': r.predicted_fvc_decline_pct,
            'full_progression_report': r.progression_narrative,
            'timestamp': r.timestamp
        })
    
    with open(output_path, 'w') as f:
        json.dump({
            'reports': output_data,
            'errors': errors,
            'summary': {
                'total_patients': len(patients),
                'successful': len(reports),
                'failed': len(errors),
                'needs_review_count': sum(r.needs_review for r in reports)
            }
        }, f, indent=2)
    
    print(f'\n{"="*70}')
    print(f'BATCH PROCESSING COMPLETE')
    print(f'{"="*70}')
    print(f'Total patients: {len(patients)}')
    print(f'Successful: {len(reports)}')
    print(f'Failed: {len(errors)}')
    print(f'Flagged for review: {sum(r.needs_review for r in reports)}/{len(reports)}')
    print(f'Results saved: {output_path}')
    
    return reports


# ============================================================================
# VALIDATION AGAINST GROUND TRUTH
# ============================================================================

def validate_predictions_fixed(reports: List[ProgressionReport]) -> pd.DataFrame:
    """
    Compare agentic predictions against ground-truth FVC% and fibrosis scores.
    
    Key validation metrics:
    1. Fibrosis progression detection (did fibrosis score increase?)
    2. FVC decline prediction accuracy (if FVC% available in filename)
    3. Correlation between fibrosis delta and FVC decline
    
    Args:
        reports: List of ProgressionReport objects
    
    Returns:
        DataFrame with validation metrics
    """
    validation_data = []
    
    for r in reports:
        # Actual fibrosis progression
        actual_fib_increase = r.followup_fibrosis > r.baseline_fibrosis
        fib_delta = r.followup_fibrosis - r.baseline_fibrosis
        
        # Predicted progression (from narrative)
        predicted_progression = (
            'progression' in r.progression_narrative.lower() and 
            ('yes' in r.progression_narrative.lower() or 'increased' in r.progression_narrative.lower())
        )
        
        # FVC decline metrics (if available)
        actual_fvc_decline_pct = None
        fvc_decline_error = None
        
        if r.baseline_fvc_pct is not None and r.followup_fvc_pct is not None:
            # Compute actual FVC decline as absolute percentage point change
            # e.g., 85% → 78% = 7 percentage points decline
            actual_fvc_decline_pct = r.baseline_fvc_pct - r.followup_fvc_pct
            
            # Compare with prediction
            if r.predicted_fvc_decline_pct is not None:
                fvc_decline_error = abs(r.predicted_fvc_decline_pct - actual_fvc_decline_pct)
        
        validation_data.append({
            'patient_id': r.patient_id,
            'interval_weeks': r.interval_weeks,
            'baseline_fvc_pct': r.baseline_fvc_pct,
            'followup_fvc_pct': r.followup_fvc_pct,
            'actual_fvc_decline_pct': actual_fvc_decline_pct,
            'predicted_fvc_decline_pct': r.predicted_fvc_decline_pct,
            'fvc_prediction_error': fvc_decline_error,
            'baseline_fibrosis': r.baseline_fibrosis,
            'followup_fibrosis': r.followup_fibrosis,
            'delta_fibrosis': fib_delta,
            'actual_fib_progression': actual_fib_increase,
            'predicted_progression': predicted_progression,
            'progression_correct': actual_fib_increase == predicted_progression,
            'confidence': r.confidence,
            'needs_review': r.needs_review
        })
    
    df = pd.DataFrame(validation_data)
    
    if len(df) == 0:
        print('WARNING: No validation data to analyze')
        return df
    
    print(f'\n{"="*70}')
    print('VALIDATION RESULTS')
    print(f'{"="*70}')
    
    # 1. Fibrosis progression detection
    print(f'\n1. FIBROSIS PROGRESSION DETECTION:')
    print(f'   Accuracy: {df["progression_correct"].mean():.1%}')
    if df['actual_fib_progression'].sum() > 0:
        sensitivity = df[df['actual_fib_progression']]['predicted_progression'].mean()
        print(f'   Sensitivity: {sensitivity:.1%}')
    if (~df['actual_fib_progression']).sum() > 0:
        specificity = (~df[~df['actual_fib_progression']]['predicted_progression']).mean()
        print(f'   Specificity: {specificity:.1%}')
    
    print(f'   Mean Δ Fibrosis: {df["delta_fibrosis"].mean():+.4f}')
    print(f'   Fibrosis increased: {df["actual_fib_progression"].sum()}/{len(df)} cases')
    
    # 2. FVC decline prediction (if ground truth available)
    fvc_available = df['actual_fvc_decline_pct'].notna()
    if fvc_available.sum() > 0:
        print(f'\n2. FVC DECLINE PREDICTION (n={fvc_available.sum()}):')
        mae = df[fvc_available]['fvc_prediction_error'].mean()
        print(f'   Mean Absolute Error: {mae:.2f} percentage points')
        
        # Correlation between fibrosis delta and FVC decline
        corr = df[fvc_available][['delta_fibrosis', 'actual_fvc_decline_pct']].corr().iloc[0, 1]
        print(f'   Correlation (Δ Fibrosis vs FVC decline): {corr:.3f}')
    
    # 3. Confidence calibration
    print(f'\n3. CONFIDENCE CALIBRATION:')
    conf_groups = df.groupby('confidence')['progression_correct'].agg(['count', 'mean'])
    for conf_level, row in conf_groups.iterrows():
        print(f'   {conf_level:>10}: {row["count"]:3d} cases, {row["mean"]:.1%} accuracy')
    
    # 4. Review flagging
    print(f'\n4. HUMAN REVIEW FLAGS:')
    print(f'   Cases flagged for review: {df["needs_review"].sum()}/{len(df)} ({df["needs_review"].mean():.1%})')
    if df['needs_review'].sum() > 0:
        review_acc = df[~df['needs_review']]['progression_correct'].mean()
        print(f'   Accuracy on non-reviewed cases: {review_acc:.1%}')
    
    return df


# %% [markdown]
# ## 5. Test on Single Patient

# %%
# UPDATE THIS PATH TO YOUR DATA
DATA_DIR = Path('/app/data/output/synthetic_cts')

if not DATA_DIR.exists():
    print(f'ERROR: Data directory not found: {DATA_DIR}')
    print('Please update DATA_DIR path above.')
else:
    # Find all patients
    patients = sorted([p for p in DATA_DIR.iterdir() if p.is_dir()])
    print(f'Found {len(patients)} patients\n')
    
    if patients:
        # Test on first patient
        patient_dir = patients[0]
        patient_id = patient_dir.name
        
        print(f'Testing patient: {patient_id}')
        
        # Find baseline and follow-up
        baseline, followup = get_baseline_and_followup(patient_dir)
        
        if baseline and followup:
            baseline_path, baseline_meta = baseline
            followup_path, followup_meta = followup
            
            print(f'Baseline:  Week {baseline_meta["week"]:+4d} - {baseline_path.name}')
            print(f'Follow-up: Week {followup_meta["week"]:+4d} - {followup_path.name}')
            print(f'Interval:  {followup_meta["week"] - baseline_meta["week"]} weeks\n')
            
            # Run agentic analysis
            report = run_agentic_progression_analysis_fixed(
                patient_id=patient_id,
                baseline_nifti=baseline_path,
                followup_nifti=followup_path,
                baseline_meta=baseline_meta,
                followup_meta=followup_meta
            )
            
            print(f'\n{"="*70}')
            print('AGENTIC PROGRESSION REPORT')
            print(f'{"="*70}\n')
            print(report.progression_narrative)
            print(f'\n{"="*70}')
            print(f'Confidence: {report.confidence}')
            print(f'Needs Review: {report.needs_review}')
            print(f'Recommendation: {report.recommendation}')
        else:
            print(f'ERROR: Patient {patient_id} does not have baseline + follow-up')
    else:
        print('No patient directories found')

# %% [markdown]
# ## 6. Interactive Demo Interface (Gradio)
#
# This creates a web interface for judges to interact with the agentic system.

# %%
import gradio as gr

def demo_interface(patient_selector: str) -> Tuple[str, str, str, str]:
    """
    Gradio interface function.
    Users select a patient, system runs agentic analysis and returns reports.
    """
    if not DATA_DIR.exists():
        return 'ERROR: Data directory not found', '', '', ''
    
    patients = sorted([p for p in DATA_DIR.iterdir() if p.is_dir()])
    
    if not patients:
        return 'ERROR: No patients found', '', '', ''
    
    # Find patient by ID
    patient_dir = None
    for p in patients:
        if patient_selector in p.name:
            patient_dir = p
            break
    
    if patient_dir is None:
        patient_dir = patients[0]  # Default to first patient
    
    patient_id = patient_dir.name
    
    try:
        # Find baseline and follow-up
        baseline, followup = get_baseline_and_followup(patient_dir)
        
        if not baseline or not followup:
            return f'ERROR: Patient {patient_id} missing baseline or follow-up', '', '', ''
        
        baseline_path, baseline_meta = baseline
        followup_path, followup_meta = followup
        
        # Run agentic analysis
        report = run_agentic_progression_analysis_fixed(
            patient_id=patient_id,
            baseline_nifti=baseline_path,
            followup_nifti=followup_path,
            baseline_meta=baseline_meta,
            followup_meta=followup_meta
        )
        
        summary = (
            f'**Patient:** {patient_id}\n'
            f'**Baseline:** Week {baseline_meta["week"]} ({baseline_path.name})\n'
            f'**Follow-up:** Week {followup_meta["week"]} ({followup_path.name})\n'
            f'**Interval:** {followup_meta["week"] - baseline_meta["week"]} weeks\n\n'
            f'**Fibrosis Scores:**\n'
            f'- Baseline: {report.baseline_fibrosis:.3f}\n'
            f'- Follow-up: {report.followup_fibrosis:.3f}\n'
            f'- Change: {report.followup_fibrosis - report.baseline_fibrosis:+.3f}\n\n'
            f'**Confidence:** {report.confidence}\n'
            f'**Needs Review:** {"Yes" if report.needs_review else "No"}\n'
            f'**Recommendation:** {report.recommendation}'
        )
        
        return (
            report.baseline_narrative,
            report.followup_narrative,
            report.progression_narrative,
            summary
        )
    except Exception as e:
        import traceback
        return f'ERROR: {str(e)}\n\n{traceback.format_exc()}', '', '', ''


# Build patient list for dropdown
patient_options = []
if DATA_DIR.exists():
    patients = sorted([p for p in DATA_DIR.iterdir() if p.is_dir()])
    patient_options = [p.name for p in patients]

if not patient_options:
    patient_options = ['No patients found - check DATA_DIR path']

# Build Gradio interface
demo = gr.Interface(
    fn=demo_interface,
    inputs=[
        gr.Dropdown(choices=patient_options, label='Select Patient', value=patient_options[0])
    ],
    outputs=[
        gr.Textbox(label='Baseline Analysis', lines=12),
        gr.Textbox(label='Follow-up Analysis', lines=12),
        gr.Textbox(label='Progression Assessment & Temporal Reasoning', lines=18),
        gr.Textbox(label='Summary', lines=10)
    ],
    title='AI Pulmonologist: IPF Progression Monitor',
    description='Select a patient to run the agentic workflow. The system analyzes baseline and follow-up CTs, '                'performs temporal comparison, and generates actionable clinical recommendations.',
    article='**MedGemma Impact Challenge Submission** — Built with MedGemma 1.5 4B'
)

# Launch interface
print('Launching Gradio demo...')
demo.launch(share=True, debug=False)
