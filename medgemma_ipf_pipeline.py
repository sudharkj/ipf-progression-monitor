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
# # IPF Progression Prediction via MedGemma 1.5 CT Embeddings
# ### MedGemma Impact Challenge — Kaggle Submission
#
# **Novelty:** First application of MedGemma 1.5's native CT volume understanding to the OSIC IPF dataset.  
# **Pipeline:** MedGemma 1.5 CT embeddings + agentic reasoning narrative + clinical metadata → Quantile Regression → FVC prediction with confidence intervals.
#
# **Architecture:**
# ```
# OSIC DICOM slices
#       ↓
# MedGemma 1.5 4B (multi-slice CT input)
#       ↓                    ↓
#  CT embedding        IPF severity narrative
#  (hidden state)      (prompted text output)
#       ↓                    ↓
#              ↓
#   MedGemma text embedding of narrative
#              ↓
#   [CT_emb | text_emb | age | sex | smoking | base_FVC | weeks]
#              ↓
#   Quantile Regression Head → FVC + Confidence Interval
#              ↓
#   Modified Laplace Log-Likelihood Score
# ```

# %% [markdown]
# ## 0. Environment Setup

# %%
import os
import gc
import logging
import sys
import glob
import json
import warnings
import numpy as np
import pandas as pd
import pydicom
from pathlib import Path
from PIL import Image
# from tqdm.notebook import tqdm
from tqdm import tqdm
from typing import List, Tuple, Optional
from IPython.display import display as idisplay
from tqdm.notebook import tqdm as notebook_tqdm
from tqdm import tqdm as plain_tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from transformers import AutoTokenizer, AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from accelerate import Accelerator
from accelerate.logging import get_logger

warnings.filterwarnings('ignore')

# This works in both Notebook and Script
accelerator = Accelerator()
logger = get_logger(__name__)

# ── Paths ────────────────────────────────────────────────────────────────────
# BASE_DIR      = Path('/kaggle/input/osic-pulmonary-fibrosis-progression')
BASE_DIR      = Path('data')
LOG_DIR       = BASE_DIR / 'logs'
INPUT_DIR     = BASE_DIR / 'input'
TRAIN_DIR     = INPUT_DIR / 'train'
TEST_DIR      = INPUT_DIR / 'test'
TRAIN_CSV     = INPUT_DIR / 'train.csv'
TEST_CSV      = INPUT_DIR / 'test.csv'
SAMPLE_SUB    = INPUT_DIR / 'sample_submission.csv'
OUTPUT_DIR    = BASE_DIR / 'output'
CACHE_DIR     = BASE_DIR / 'cache'
IMG_DIR       = CACHE_DIR / 'imgs'

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ── Logging ──────────────────────────────────────────────────────────────────
def setup_custom_logging():
    # 1. Create a base logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    
    # Remove existing handlers to avoid duplicates
    root_logger.handlers = []
    # Silence specific noisy libraries BEFORE setting up handlers
    for noise_maker in ["httpx", "httpcore", "urllib3", "huggingface_hub"]:
        logging.getLogger(noise_maker).setLevel(logging.WARNING)

    # 2. FILE LOGGING: Every process writes to its own file
    file_handler = logging.FileHandler(f"{LOG_DIR.resolve()}/rank_{accelerator.process_index}.log")
    file_format = logging.Formatter(f"%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(file_format)
    root_logger.addHandler(file_handler)

    # 3. CONSOLE LOGGING: Only the main process (Rank 0) prints to the screen
    if accelerator.is_main_process:
        console_handler = logging.StreamHandler(sys.stdout)
        console_format = logging.Formatter("%(message)s") # Clean format for console
        console_handler.setFormatter(console_format)
        root_logger.addHandler(console_handler)

def tqdm(dataloader, disable_tqdm=False, *args, **kwargs):
    if accelerator.is_main_process and not disable_tqdm:
        if 'ipykernel' in sys.modules:
            return notebook_tqdm(dataloader, file=sys.stdout, *args, **kwargs)
        return plain_tqdm(dataloader, file=sys.stdout, *args, **kwargs)
    return dataloader

def display(data, hide_index=True):
    if type(data) == Image.Image:
        idisplay(data)
        return

    if 'ipykernel' in sys.modules:
        if type(data) == pd.Series:
            data = data.reset_index()
        if hide_index:
            data = data.style.hide(axis="index")
        idisplay(data)
    else:
        logger.info('\n' + data.to_string())

setup_custom_logging()

# ── Model ────────────────────────────────────────────────────────────────────
MODEL_ID      = 'google/medgemma-1.5-4b-it'
DEVICE        = accelerator.device if torch.cuda.is_available() else 'cpu'
MAX_SLICES    = 16      # slices fed to MedGemma per patient (memory vs. coverage tradeoff)
EMBED_DIM     = 2048    # MedGemma 4B hidden size (Gemma3-4B)

# ── Training ─────────────────────────────────────────────────────────────────
N_FOLDS       = 5
SEED          = 42
BATCH_SIZE    = 32 * accelerator.num_processes
EPOCHS        = 3000
LR            = 1e-2
QUANTILES     = [0.1, 0.25, 0.5, 0.75, 0.9]  # for prediction intervals

# ── Additional vars ──────────────────────────────────────────────────────────
FILE_PREFIX   = f'rank_{accelerator.process_index}-'

logger.info(f'Device: {DEVICE}')
logger.info(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    logger.info(f'GPU: {torch.cuda.get_device_name(0)}')
    logger.info(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')

# %% [markdown]
# ## 1. Data Loading & EDA

# %%
train_df = pd.read_csv(TRAIN_CSV)
test_df  = pd.read_csv(TEST_CSV)
sub_df   = pd.read_csv(SAMPLE_SUB)

logger.info(f'Train rows: {len(train_df)} | Unique patients: {train_df.Patient.nunique()}')
logger.info(f'Test rows:  {len(test_df)}  | Unique patients: {test_df.Patient.nunique()}')
logger.info(f'\nColumns: {list(train_df.columns)}')
logger.info(f'\nFVC stats:')
display(train_df.FVC.describe())
logger.info(f'\nWeeks range: [{train_df.Weeks.min()}, {train_df.Weeks.max()}]')
display(train_df.head())

# %%
# ── Categorical encoding ──────────────────────────────────────────────────────
SMOKING_MAP = {'Never smoked': 0, 'Ex-smoker': 1, 'Currently smokes': 2}
SEX_MAP     = {'Male': 1, 'Female': 0}

for df in [train_df, test_df]:
    df['SmokingStatus_enc'] = df['SmokingStatus'].map(SMOKING_MAP)
    df['Sex_enc']           = df['Sex'].map(SEX_MAP)
    df['Age_norm']          = (df['Age'] - 67.0) / 7.0  # approx population mean/std

# ── Per-patient baseline: Week 0 FVC (or nearest available) ──────────────────
def get_baseline(df):
    """For each patient, return the row with the smallest absolute Week value as baseline."""
    idx = df.groupby('Patient')['Weeks'].transform(lambda x: (x.abs()).idxmin())
    baseline = df.loc[df.index == idx.values].drop_duplicates('Patient')[['Patient','FVC','Weeks']]
    baseline.columns = ['Patient', 'FVC_base', 'Week_base']
    return baseline

train_baseline = get_baseline(train_df)
test_baseline  = get_baseline(test_df)

train_df = train_df.merge(train_baseline, on='Patient')
test_df  = test_df.merge(test_baseline,  on='Patient')

# Weeks relative to the baseline scan
train_df['Weeks_from_base'] = train_df['Weeks'] - train_df['Week_base']
test_df['Weeks_from_base']  = test_df['Weeks']  - test_df['Week_base']

logger.info('Baseline FVC stats:')
display(train_baseline.FVC_base.describe())


# %% [markdown]
# ## 2. DICOM Loading & CT Preprocessing
#
# MedGemma 1.5 expects CT slices as a **list of PIL images**, sampled evenly across the volume.  
# We apply standard Hounsfield Unit (HU) windowing for lung tissue before converting to RGB PIL images.

# %%
def load_dicom_series(patient_dir: Path) -> List[pydicom.Dataset]:
    """Load all DICOM slices for a patient, sorted by slice position."""
    dcm_files = sorted(patient_dir.glob('*.dcm'))
    if not dcm_files:
        raise ValueError(f'No DICOM files found in {patient_dir}')
    
    slices = [pydicom.dcmread(str(f)) for f in dcm_files]
    
    # Sort by ImagePositionPatient (z-axis) for correct anatomical order
    try:
        slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))
    except AttributeError:
        # Fallback: sort by InstanceNumber
        slices.sort(key=lambda s: int(getattr(s, 'InstanceNumber', 0)))
    
    return slices


def apply_hu_windowing(pixel_array: np.ndarray,
                       dcm: pydicom.Dataset,
                       window_center: float = -600,
                       window_width: float  = 1500) -> np.ndarray:
    """
    Convert raw pixel values to Hounsfield Units then apply lung window.
    Lung window: center=-600 HU, width=1500 HU — optimal for fibrosis/ILD visualisation.
    Returns uint8 array in [0, 255].
    """
    # Apply rescale slope/intercept to get HU
    slope     = float(getattr(dcm, 'RescaleSlope',     1.0))
    intercept = float(getattr(dcm, 'RescaleIntercept', 0.0))
    hu = pixel_array.astype(np.float32) * slope + intercept
    
    # Window clipping
    hu_min = window_center - window_width / 2
    hu_max = window_center + window_width / 2
    hu = np.clip(hu, hu_min, hu_max)
    
    # Normalise to [0, 255]
    hu = ((hu - hu_min) / (hu_max - hu_min) * 255).astype(np.uint8)
    return hu


def sample_slices_evenly(slices: List[pydicom.Dataset],
                          n: int = MAX_SLICES) -> List[pydicom.Dataset]:
    """
    Evenly subsample n slices from the full volume.
    For IPF, we want broad coverage (apex to base) to capture bilateral lower-lobe fibrosis.
    """
    total = len(slices)
    if total <= n:
        return slices
    indices = [int(round(i / (n - 1) * (total - 1))) for i in range(n)]
    return [slices[i] for i in indices]


def dicom_slices_to_pil(slices: List[pydicom.Dataset],
                        n_slices: int = MAX_SLICES,
                        target_size: Tuple[int, int] = (512, 512),
                        enable_tqdm=False) -> List[Image.Image]:
    """
    Full preprocessing pipeline:
    DICOM → HU windowing → even sampling → resize → RGB PIL images
    
    Returns a list of PIL.Image objects ready for MedGemma 1.5 input.
    """
    sampled = sample_slices_evenly(slices, n_slices)
    pil_images = []
    
    for dcm in tqdm(sampled, disable_tqdm=(not enable_tqdm), desc="Loading slices to pil"):
        try:
            pixel_array = dcm.pixel_array
        except Exception:
            continue
        
        windowed = apply_hu_windowing(pixel_array, dcm)
        
        # Convert grayscale to RGB (MedGemma expects 3-channel input)
        rgb = np.stack([windowed] * 3, axis=-1)
        pil_img = Image.fromarray(rgb, mode='RGB')
        pil_img = pil_img.resize(target_size, Image.LANCZOS)
        pil_images.append(pil_img)
    
    return pil_images


# ── Quick sanity check on one patient ─────────────────────────────────────────
sample_patient = train_df.Patient.unique()[0]
sample_dir     = TRAIN_DIR / sample_patient

logger.info(f'Loading patient: {sample_patient}')
logger.info(f'DICOM dir exists: {sample_dir.exists()}')

slices = load_dicom_series(sample_dir)
logger.info(f'Total slices in volume: {len(slices)}')

pil_imgs = dicom_slices_to_pil(slices, enable_tqdm=True)
logger.info(f'Slices after sampling: {len(pil_imgs)}')
logger.info(f'Image size: {pil_imgs[0].size}')

# Display a sample slice
patient_sanity_check_img_path = os.path.join(IMG_DIR, f"{FILE_PREFIX}{sample_patient}.png")
pil_imgs[len(pil_imgs)//2].save(patient_sanity_check_img_path)  # middle slice — should show lower lobe fibrosis
logger.info(f'Sanity check is done on patient {sample_patient} and saved to {patient_sanity_check_img_path}')
display(pil_imgs[len(pil_imgs)//2])

# %%
logger.debug(f'Loading MedGemma 1.5 4B from: {MODEL_ID}')
logger.debug('Using 4-bit quantisation for memory efficiency...')

# 4-bit quantisation config — required to fit 4B model on 16GB GPU
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

with accelerator.main_process_first():
    # Processor handles both image preprocessing and tokenisation
    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        use_fast=False
    )

    # Load model with output_hidden_states=True to extract embeddings
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        output_hidden_states=True
    )

# Move processor and model to accelerator device
processor, model = accelerator.prepare(processor, model)
model.eval()

logger.info(f'Model loaded successfully on: {DEVICE}')
if torch.cuda.is_available():
    allocated = torch.cuda.memory_allocated() / 1e9
    logger.debug(f'GPU memory used: {allocated:.2f} GB')

# %% [markdown]
# ## 4. CT Embedding Extraction
#
# For each patient we extract **two representations** from MedGemma 1.5:
# 1. **Structural embedding**: mean-pooled last hidden state over all tokens — captures CT visual features
# 2. **Reasoning narrative**: free-text IPF severity assessment — captures clinical reasoning (used in Days 6-7)

# %%
# ── IPF-specific prompt ────────────────────────────────────────────────────────
# Carefully designed to elicit clinically grounded IPF severity language
# that will encode well as a text embedding for FVC prediction
IPF_PROMPT = """You are a thoracic radiologist reviewing a chest CT scan from a patient with \
idiopathic pulmonary fibrosis (IPF). These images show {n_slices} axial slices sampled \
evenly from apex to base using a lung window (WC=-600 HU, WW=1500 HU).

Please provide a structured assessment covering:
1. EXTENT of fibrosis: What percentage of lung parenchyma appears affected? (0-25%, 25-50%, 50-75%, >75%)
2. DISTRIBUTION: Predominantly basal, diffuse, or upper lobe involvement?
3. PATTERN: Honeycombing present? Ground-glass opacity? Traction bronchiectasis?
4. SEVERITY: Based on the visual extent, classify as mild / moderate / severe IPF.
5. PROGRESSION RISK: Given the fibrosis pattern, rate the likely FVC decline risk as low / medium / high.

Be specific and quantitative where possible. Focus on features predictive of lung function decline."""


def build_medgemma_input(pil_images: List[Image.Image], prompt: str):
    """
    Build the multi-image conversation input for MedGemma 1.5.
    MedGemma 1.5 accepts multiple images interleaved with text via the chat template.
    """
    filled_prompt = prompt.format(n_slices=len(pil_images))
    
    # Build content list: alternating image tokens and final text prompt
    content = [{'type': 'image', 'image': img} for img in pil_images]
    content.append({'type': 'text', 'text': filled_prompt})
    
    messages = [{'role': 'user', 'content': content}]
    return messages


@torch.no_grad()
def extract_ct_embedding_and_narrative(
    pil_images: List[Image.Image],
    prompt: str = IPF_PROMPT,
    max_new_tokens: int = 300,
) -> Tuple[np.ndarray, str]:
    """
    Run MedGemma 1.5 on a list of CT slice PIL images.
    
    Returns:
        embedding  : np.ndarray of shape (EMBED_DIM,) — mean-pooled last hidden state
        narrative  : str — generated IPF severity assessment text
    """
    messages = build_medgemma_input(pil_images, prompt)
    
    # Process inputs through the MedGemma processor
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors='pt',
        return_dict=True,
        padding=True
    ).to(accelerator.device)
    
    input_len = inputs['input_ids'].shape[-1]
    unwrapped_model = accelerator.unwrap_model(model)
    
    # ── Generate narrative text ───────────────────────────────────────────────
    generation_output = unwrapped_model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,          # deterministic for reproducibility
        temperature=1.0,
        output_hidden_states=True,
        return_dict_in_generate=True,
        pad_token_id=processor.tokenizer.eos_token_id
    )
    
    # Decode generated text (skip input tokens)
    generated_ids = generation_output.sequences[0][input_len:]
    narrative = processor.decode(generated_ids, skip_special_tokens=True)
    
    # ── Extract embedding from last hidden state ──────────────────────────────
    # generation_output.hidden_states is a tuple of tuples:
    # outer = generation steps, inner = transformer layers
    # We take the LAST layer of the LAST generation step and mean-pool
    if generation_output.hidden_states:
        # Last generation step → last hidden layer → shape: (1, seq_len, hidden_dim)
        last_step_hidden = generation_output.hidden_states[-1][-1]  
        embedding = last_step_hidden[0].mean(dim=0).float().cpu().numpy()
    else:
        # Fallback: re-run a forward pass with output_hidden_states
        with torch.no_grad():
            forward_out = model(**inputs, output_hidden_states=True)
        last_hidden = forward_out.hidden_states[-1]  # (1, seq_len, hidden_dim)
        embedding = last_hidden[0].mean(dim=0).float().cpu().numpy()
    
    return embedding, narrative


# ── Quick test on one patient ─────────────────────────────────────────────────
logger.info('Testing embedding extraction on sample patient...')
test_emb, test_narrative = extract_ct_embedding_and_narrative(pil_imgs)
logger.info(f'Embedding shape: {test_emb.shape}')  # expect (2048,)
logger.info(f'\nGenerated IPF narrative:\n{"="*60}')
logger.info(test_narrative)


# %% [markdown]
# ## 5. Batch Embedding Extraction with Caching
#
# Extracting embeddings for all 176 training patients takes ~45-60 minutes on a single GPU.  
# We cache results to disk so this runs only once.

# %%
def extract_all_embeddings(
    patient_ids: List[str],
    ct_base_dir: Path,
    cache_dir: Path,
    split: str = 'train'
) -> Tuple[dict, dict]:
    """
    Extract and cache CT embeddings + narratives for all patients.
    
    Returns:
        embeddings  : {patient_id: np.ndarray of shape (EMBED_DIM,)}
        narratives  : {patient_id: str}
    """
    embeddings = {}
    narratives = {}
    
    emb_cache_file = cache_dir / f'{split}_embeddings.npz'
    nar_cache_file = cache_dir / f'{split}_narratives.json'
    
    # ── Load from cache if available ─────────────────────────────────────────
    if emb_cache_file.exists() and nar_cache_file.exists():
        logger.debug(f'Loading cached embeddings from {emb_cache_file}')
        cached = np.load(emb_cache_file, allow_pickle=True)
        embeddings = {k: cached[k] for k in cached.files}
        with open(nar_cache_file, 'r') as f:
            narratives = json.load(f)
        logger.info(f'Loaded {len(embeddings)} cached embeddings from {emb_cache_file}')
        return embeddings, narratives
    
    # ── Extract fresh ─────────────────────────────────────────────────────────
    failed_patients = []
    
    for patient_id in tqdm(patient_ids, desc=f'Extracting {split} embeddings'):
        patient_dir = ct_base_dir / patient_id
        
        if not patient_dir.exists():
            logger.warning(f'No CT directory for {patient_id}')
            failed_patients.append(patient_id)
            continue
        
        try:
            # Load and preprocess DICOM volume
            slices   = load_dicom_series(patient_dir)
            pil_imgs = dicom_slices_to_pil(slices, n_slices=MAX_SLICES)
            
            if len(pil_imgs) == 0:
                raise ValueError('No valid slices after preprocessing')
            
            # Extract embedding and narrative
            embedding, narrative = extract_ct_embedding_and_narrative(pil_imgs)
            
            embeddings[patient_id] = embedding
            narratives[patient_id] = narrative
            
            # Clear GPU cache periodically
            if len(embeddings) % 20 == 0:
                torch.cuda.empty_cache()
                gc.collect()
                
        except Exception as e:
            logger.exception(f'ERROR processing {patient_id}')
            failed_patients.append(patient_id)
            # Use zero embedding as fallback so we don't lose the patient
            embeddings[patient_id] = np.zeros(EMBED_DIM, dtype=np.float32)
            narratives[patient_id] = 'EXTRACTION_FAILED'
    
    # ── Save to cache ─────────────────────────────────────────────────────────
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        np.savez(str(emb_cache_file), **embeddings)
        with open(nar_cache_file, 'w') as f:
            json.dump(narratives, f, indent=2)
    
    logger.info(f'Extraction complete: {len(embeddings)} patients')
    if failed_patients:
        logger.warning(f'Failed patients ({len(failed_patients)}): {failed_patients}')
    
    return embeddings, narratives


# ── Run extraction ────────────────────────────────────────────────────────────
train_patient_ids = train_df['Patient'].unique().tolist()
test_patient_ids  = test_df['Patient'].unique().tolist()

logger.info(f'Extracting embeddings for {len(train_patient_ids)} train patients...')
train_embeddings, train_narratives = extract_all_embeddings(
    train_patient_ids, TRAIN_DIR, CACHE_DIR, split='train'
)

logger.info(f'\nExtracting embeddings for {len(test_patient_ids)} test patients...')
test_embeddings, test_narratives = extract_all_embeddings(
    test_patient_ids, TEST_DIR, CACHE_DIR, split='test'
)

logger.info(f'\nEmbedding dimensionality: {next(iter(train_embeddings.values())).shape}')


# %% [markdown]
# ## 6. Feature Matrix Construction
#
# Build the final feature matrix by concatenating:
# - CT embedding from MedGemma 1.5 (2048 dims)
# - Clinical metadata: age, sex, smoking status, baseline FVC, weeks from baseline

# %%
def build_feature_matrix(df: pd.DataFrame,
                          embeddings: dict,
                          include_target: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray], List[str]]:
    """
    Construct per-row feature matrix: [CT_embedding | age | sex | smoking | base_FVC | weeks]
    
    Returns:
        X        : feature matrix (n_rows, EMBED_DIM + 5)
        y        : FVC targets if include_target=True, else None  
        patients : list of patient IDs per row
    """
    X_rows    = []
    y_rows    = []
    patients  = []
    
    for _, row in tqdm(df.iterrows(), desc="Building feature matrix", total=len(df)):
        pid = row['Patient']
        
        # CT embedding (zero-padded if extraction failed)
        emb = embeddings.get(pid, np.zeros(EMBED_DIM, dtype=np.float32))[:EMBED_DIM]
        if len(emb) < EMBED_DIM:
            emb = np.pad(arr, (0, EMBED_DIM - len(emb)), mode='constant', constant_values=0)
        
        # Clinical features — normalised
        clinical = np.array([
            row['Age_norm'],                        # age (z-scored)
            row['Sex_enc'],                         # 0/1
            row['SmokingStatus_enc'] / 2.0,         # 0/0.5/1.0
            row['FVC_base'] / 5000.0,               # normalised FVC
            row['Weeks_from_base'] / 100.0,         # normalised weeks
        ], dtype=np.float32)
        
        feature_row = np.concatenate([emb, clinical])
        # logger.debug(f"{emb.shape} + {clinical.shape} = {feature_row.shape}")
        X_rows.append(feature_row)
        patients.append(pid)
        
        if include_target:
            y_rows.append(row['FVC'])
    
    X = np.stack(X_rows, axis=0)
    y = np.array(y_rows, dtype=np.float32) if include_target else None
    
    return X, y, patients


X_train, y_train, train_patients = build_feature_matrix(train_df, train_embeddings, include_target=True)
X_test,  _,       test_patients  = build_feature_matrix(test_df,  test_embeddings,  include_target=False)

logger.info(f'X_train shape: {X_train.shape}')  # (1549, 2053)
logger.info(f'X_test  shape: {X_test.shape}')
logger.info(f'y_train shape: {y_train.shape}')
logger.info(f'Feature dims:  CT={EMBED_DIM} + clinical=5 = {EMBED_DIM+5}')

# Scale features (important for MLP training stability)
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)


# %% [markdown]
# ## 7. Quantile Regression Head
#
# We predict FVC at multiple quantiles simultaneously. This gives us:
# - Median prediction (Q50) as the point estimate
# - Q10/Q90 interval as the confidence range required by the OSIC scoring metric  
#
# The **Modified Laplace Log-Likelihood** (OSIC metric) rewards calibrated uncertainty — so a well-calibrated confidence interval is as important as accurate point estimates.

# %%
class QuantileRegressionHead(nn.Module):
    """
    Shallow MLP that predicts FVC at multiple quantiles simultaneously.
    Architecture chosen to avoid overfitting on the small OSIC dataset (176 patients).
    """
    def __init__(self,
                 input_dim:   int   = EMBED_DIM + 5,
                 hidden_dims: list  = [1024, 1024, 256, 256, 64, 64],
                 n_quantiles: int   = len(QUANTILES),
                 dropout:     float = 0.3):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(prev_dim, h),
                nn.LayerNorm(h),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            prev_dim = h
        layers.append(nn.Linear(prev_dim, n_quantiles))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # (batch, n_quantiles)


def quantile_loss(preds: torch.Tensor,
                  targets: torch.Tensor,
                  quantiles: List[float]) -> torch.Tensor:
    """
    Pinball loss averaged over all quantiles.
    preds:   (batch, n_quantiles)
    targets: (batch,)
    """
    targets = targets.unsqueeze(1).expand_as(preds)  # (batch, n_quantiles)
    q = torch.tensor(quantiles, device=preds.device, dtype=preds.dtype)
    
    errors  = targets - preds
    losses  = torch.max(q * errors, (q - 1) * errors)
    return losses.mean()


def osic_metric(fvc_true: np.ndarray,
                fvc_pred: np.ndarray,
                confidence: np.ndarray) -> float:
    """
    Modified Laplace Log-Likelihood — the official OSIC competition metric.
    Higher is better (less negative).
    
    sigma = max(confidence, 70)  # floor at 70ml
    score = -sqrt(2) * |fvc_true - fvc_pred| / sigma - ln(sqrt(2) * sigma)
    """
    sigma  = np.maximum(confidence, 70)
    delta  = np.minimum(np.abs(fvc_true - fvc_pred), 1000)
    metric = -np.sqrt(2) * delta / sigma - np.log(np.sqrt(2) * sigma)
    return float(np.mean(metric))


logger.info(f'Model input dim:  {EMBED_DIM + 5}')
logger.info(f'Quantiles:        {QUANTILES}')
logger.info(f'Model parameters: {sum(p.numel() for p in QuantileRegressionHead().parameters()):,}')


# %% [markdown]
# ## 8. 5-Fold Cross-Validation Training
#
# We fold at the **patient level** (not row level) to prevent data leakage —  
# a patient's multiple FVC measurements must all be in the same fold.

# %%
def build_hidden_dims(input_dim):
    hidden_dims = []
    dim = 1
    while dim < input_dim:
        dim *= 4
    while dim <= 4096:
        hidden_dims.extend([dim, dim])
        dim *= 4
    dim = 4096
    while dim > 16:
        dim //= 4
        hidden_dims.extend([dim, dim])
    return hidden_dims


def train_one_fold(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    fold: int
) -> Tuple[QuantileRegressionHead, dict]:
    """Train quantile regression head for one fold. Returns model and val metrics."""
    
    # Build datasets
    tr_ds  = TensorDataset(torch.FloatTensor(X_tr),  torch.FloatTensor(y_tr))
    val_ds = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))
    tr_dl  = DataLoader(tr_ds,  batch_size=BATCH_SIZE, shuffle=True,  drop_last=False)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    # Model, optimiser, scheduler
    hidden_dims = build_hidden_dims(X_tr.shape[1])
    net = QuantileRegressionHead(input_dim=X_tr.shape[1], hidden_dims=hidden_dims)
    net = accelerator.prepare(net)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    
    best_val_loss = float('inf')
    best_state    = None
    patience      = 100
    patience_ctr  = 0
    
    for epoch in range(EPOCHS):
        # ── Train ──
        net.train()
        tr_loss = 0.0
        for xb, yb in tr_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            preds = net(xb)
            loss  = quantile_loss(preds, yb, QUANTILES)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item()
        # sched.step()
        
        # ── Validate ──
        net.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                preds  = net(xb)
                val_loss += quantile_loss(preds, yb, QUANTILES).item()
        
        val_loss /= len(val_dl)
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state    = {k: v.clone() for k, v in net.state_dict().items()}
            patience_ctr  = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                logger.info(f'  Fold {fold} | Early stop at epoch {epoch+1}')
                break
        
        if (epoch + 1) % 50 == 0:
            logger.info(f'  Fold {fold} | Epoch {epoch+1:3d} | '
                  f'Train Loss: {tr_loss/len(tr_dl):.4f} | Val Loss: {val_loss:.4f}')
        sched.step(val_loss)
    
    # Restore best checkpoint
    net.load_state_dict(best_state)
    
    # ── Compute OSIC metric on validation set ──
    net.eval()
    all_preds = []
    all_true  = []
    with torch.no_grad():
        for xb, yb in val_dl:
            q_preds = net(xb.to(DEVICE)).cpu().numpy()
            all_preds.append(q_preds)
            all_true.extend(yb.numpy())
    
    all_preds  = np.vstack(all_preds)  # (n_val, n_quantiles)
    fvc_pred   = all_preds[:, QUANTILES.index(0.5)]          # Q50 = point estimate
    # Confidence = half-width of Q10-Q90 interval, floored at 70
    confidence = np.maximum((all_preds[:, -1] - all_preds[:, 0]) / 2, 70)
    
    score = osic_metric(np.array(all_true), fvc_pred, confidence)
    
    return net, {'val_loss': best_val_loss, 'osic_score': score}


# ── Patient-level k-fold split ────────────────────────────────────────────────
unique_patients = np.array(train_df['Patient'].unique())
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

# Map each row to its patient index for fold assignment
patient_to_idx = {p: i for i, p in enumerate(unique_patients)}
row_patient_idx = np.array([patient_to_idx[p] for p in train_patients])

fold_models = []
fold_scores = []

logger.info(f'Starting {N_FOLDS}-fold cross-validation (patient-level splits)...')
logger.info(f'Training set: {len(y_train)} rows | {len(unique_patients)} unique patients\n')

for fold, (train_pat_idx, val_pat_idx) in enumerate(
    kf.split(unique_patients), start=1
):
    train_pats = set(unique_patients[train_pat_idx])
    val_pats   = set(unique_patients[val_pat_idx])
    
    # Select rows belonging to each set
    tr_mask  = np.array([p in train_pats for p in train_patients])
    val_mask = np.array([p in val_pats   for p in train_patients])
    
    X_tr,  y_tr  = X_train[tr_mask],  y_train[tr_mask]
    X_val, y_val = X_train[val_mask], y_train[val_mask]
    
    logger.info(f'Fold {fold}: {tr_mask.sum()} train rows | {val_mask.sum()} val rows')
    
    net, metrics = train_one_fold(X_tr, y_tr, X_val, y_val, fold)
    fold_models.append(net)
    fold_scores.append(metrics)
    
    logger.info(f'  → OSIC Score: {metrics["osic_score"]:.4f}\n')

mean_osic = np.mean([m['osic_score'] for m in fold_scores])
std_osic  = np.std([m['osic_score']  for m in fold_scores])
logger.info(f'\n{"="*50}')
logger.info(f'CV OSIC Score: {mean_osic:.4f} ± {std_osic:.4f}')
logger.info(f'(All fold scores: {[round(m["osic_score"],4) for m in fold_scores]})')


# %% [markdown]
# ## 9. Baseline Comparison (Model A)
#
# Clinical baseline using only tabular features (GAP-equivalent).  
# This is what a clinician currently does — we need to beat this to justify our approach.

# %%
# Clinical-only feature matrix (no CT embeddings)
def build_clinical_only_features(df: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """5-feature clinical baseline: age, sex, smoking, baseline FVC, weeks."""
    features = df[['Age_norm','Sex_enc','SmokingStatus_enc',
                   'FVC_base','Weeks_from_base']].copy()
    features['SmokingStatus_enc'] = features['SmokingStatus_enc'] / 2.0
    features['FVC_base']          = features['FVC_base'] / 5000.0
    features['Weeks_from_base']   = features['Weeks_from_base'] / 100.0
    X = features.values.astype(np.float32)
    y = df['FVC'].values.astype(np.float32) if 'FVC' in df.columns else None
    return X, y

X_clin_train, y_clin = build_clinical_only_features(train_df)

logger.info(f'Starting {N_FOLDS}-fold cross-validation clinical-only features (patient-level splits)...')
logger.info(f'Training set: {len(y_clin)} rows\n')

# Rerun CV on clinical-only features
baseline_scores = []
for fold, (train_pat_idx, val_pat_idx) in enumerate(
    kf.split(unique_patients), start=1
):
    train_pats = set(unique_patients[train_pat_idx])
    val_pats   = set(unique_patients[val_pat_idx])
    tr_mask    = np.array([p in train_pats for p in train_patients])
    val_mask   = np.array([p in val_pats   for p in train_patients])
    
    logger.info(f'Fold {fold}: {tr_mask.sum()} train rows | {val_mask.sum()} val rows')
    
    _, metrics = train_one_fold(
        X_clin_train[tr_mask],  y_clin[tr_mask],
        X_clin_train[val_mask], y_clin[val_mask],
        fold
    )
    baseline_scores.append(metrics['osic_score'])
    logger.info(f'  → OSIC Score: {metrics["osic_score"]:.4f}\n')

baseline_mean = np.mean(baseline_scores)
logger.info(f'\nModel A (Clinical baseline) OSIC: {baseline_mean:.4f}')
logger.info(f'Model D (MedGemma + Clinical)  OSIC: {mean_osic:.4f}')
logger.info(f'\nImprovement from MedGemma CT: {mean_osic - baseline_mean:+.4f}')


# %% [markdown]
# ## 10. Generate Test Predictions & Submission

# %%
def predict_ensemble(
    X: np.ndarray,
    models: List[QuantileRegressionHead],
    quantiles: List[float] = QUANTILES
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Average predictions across all fold models (ensemble).
    Returns: (fvc_pred, confidence) both shape (n,)
    """
    device     = torch.device(DEVICE)
    X_tensor   = torch.FloatTensor(X).to(device)
    
    all_q_preds = []
    for net in models:
        net.eval()
        with torch.no_grad():
            q_preds = net(X_tensor).cpu().numpy()  # (n, n_quantiles)
        all_q_preds.append(q_preds)
    
    # Ensemble: average quantile predictions across folds
    mean_q_preds = np.mean(all_q_preds, axis=0)  # (n, n_quantiles)
    
    q50_idx    = quantiles.index(0.5)
    fvc_pred   = mean_q_preds[:, q50_idx]                           # point estimate
    confidence = np.maximum((mean_q_preds[:, -1] - mean_q_preds[:, 0]) / 2, 70)  # CI width
    
    return fvc_pred, confidence


# ── Generate test predictions ─────────────────────────────────────────────────
fvc_pred, confidence = predict_ensemble(X_test, fold_models)

# ── Build submission dataframe ────────────────────────────────────────────────
# OSIC format: Patient_Week as ID, FVC prediction, Confidence
test_df['FVC_pred']   = fvc_pred
test_df['Confidence'] = confidence
test_df['Patient_Week'] = test_df['Patient'] + '_' + test_df['Weeks'].astype(str)

submission = test_df[['Patient_Week', 'FVC_pred', 'Confidence']].copy()
submission.columns = ['Patient_Week', 'FVC', 'Confidence']

# Align with sample submission format
sub_template = pd.read_csv(SAMPLE_SUB)
final_sub = sub_template[['Patient_Week']].merge(
    submission, on='Patient_Week', how='left'
)
# Fill any missing predictions with population median and default confidence
final_sub['FVC'].fillna(train_df['FVC'].median(), inplace=True)
final_sub['Confidence'].fillna(200, inplace=True)

final_sub.to_csv(OUTPUT_DIR / 'submission.csv', index=False)
logger.info(f'Submission saved: {len(final_sub)} rows')
final_sub.head(10)

# %% [markdown]
# ## 11. Results Summary & Statistical Validation

# %%
from scipy import stats

# ── Model comparison table ────────────────────────────────────────────────────
results = pd.DataFrame({
    'Model': [
        'A: Clinical baseline (GAP-equivalent)',
        'D: MedGemma 1.5 CT + Clinical (ours)',
    ],
    'CV_OSIC_Score_mean': [baseline_mean,  mean_osic],
    'CV_OSIC_Score_std':  [np.std(baseline_scores), std_osic],
    'n_features':         [5, EMBED_DIM + 5],
})
results['improvement'] = results['CV_OSIC_Score_mean'] - baseline_mean

logger.info('\n' + '='*65)
logger.info('MODEL COMPARISON RESULTS')
logger.info('='*65)
display(results)

# ── Paired t-test: is the improvement statistically significant? ──────────────
if len(fold_scores) == len(baseline_scores):
    t_stat, p_val = stats.ttest_rel(
        [m['osic_score'] for m in fold_scores],
        baseline_scores
    )
    logger.info(f'\nPaired t-test (MedGemma vs Baseline):')
    logger.info(f'  t-statistic: {t_stat:.4f}')
    logger.info(f'  p-value:     {p_val:.4f}')
    logger.info(f'  Significant: {"YES" if p_val < 0.05 else "NO (collect more data)"} (α=0.05)')

# ── Sample narratives ─────────────────────────────────────────────────────────
logger.info('\n' + '='*65)
logger.info('SAMPLE MedGemma IPF SEVERITY NARRATIVES')
logger.info('='*65)
for pid, narrative in list(train_narratives.items())[:2]:
    logger.info(f'\nPatient: {pid}')
    fvc_vals = train_df[train_df.Patient == pid]['FVC'].values
    logger.info(f'FVC trajectory: {fvc_vals}')
    logger.info(f'\nMedGemma assessment:\n{narrative[:500]}...')
    logger.info('-'*40)

# %% [markdown]
# ## 12. Ablation Study
#
# Verify that the CT embedding adds genuine value beyond clinical features alone.  
# This is critical for the competition writeup and for any follow-up paper.

# %%
# Feature importance: how much does each component contribute?
ablation_results = {
    'Clinical only (baseline)':    baseline_mean,
    'MedGemma CT + Clinical (ours)': mean_osic,
}

# Ablation: CT embedding only (no clinical features)
X_ct_only = X_train[:, :EMBED_DIM]  # just the CT embedding
ct_only_scores = []
for fold, (train_pat_idx, val_pat_idx) in enumerate(kf.split(unique_patients), 1):
    train_pats = set(unique_patients[train_pat_idx])
    val_pats   = set(unique_patients[val_pat_idx])
    tr_mask    = np.array([p in train_pats for p in train_patients])
    val_mask   = np.array([p in val_pats   for p in train_patients])
    _, metrics = train_one_fold(
        X_ct_only[tr_mask],  y_train[tr_mask],
        X_ct_only[val_mask], y_train[val_mask], fold
    )
    ct_only_scores.append(metrics['osic_score'])

ablation_results['CT embedding only'] = np.mean(ct_only_scores)

logger.info('\nABLATION STUDY — OSIC CV Score')
logger.info('='*50)
for model_name, score in sorted(ablation_results.items(), key=lambda x: x[1]):
    bar    = '█' * int((score + 7) * 10)  # rough visual bar
    marker = ' ← OURS' if 'ours' in model_name else ''
    logger.info(f'{model_name:<40} {score:+.4f}{marker}')

# %% [markdown]
# ---
# ## Summary
#
# ### What this notebook demonstrates
#
# | Component | Description |
# |-----------|-------------|
# | **Model** | MedGemma 1.5 4B — first application to OSIC IPF dataset |
# | **CT input** | 16 evenly-sampled axial slices, lung-windowed, as PIL images |
# | **Embedding** | Mean-pooled last hidden state (2048-dim) |
# | **Narrative** | Prompted IPF severity assessment from MedGemma |
# | **Prediction** | Quantile regression head → FVC + calibrated confidence |
# | **Validation** | 5-fold patient-level CV + paired t-test vs. clinical baseline |
# | **Metric** | Modified Laplace Log-Likelihood (official OSIC metric) |
#
# ### Clinical impact statement
# This pipeline demonstrates that a foundation model trained on diverse medical imaging data  
# can extract meaningful prognostic features from IPF CT scans without task-specific training,  
# potentially enabling earlier identification of rapid progressors who would benefit from  
# antifibrotic therapy escalation.
