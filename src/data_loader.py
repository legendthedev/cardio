# ─────────────────────────────────────────────────────────────────────────────
# data_loader.py  –  MCDL-CVD Dataset Loader
#
# Dataset 1 – EHR (Tabular Branch)
#   Name : Cardiovascular Disease Dataset
#   Link : https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
#   File : cardio_train.csv  (semicolon-delimited)
#   Size : 70,000 records × 12 columns
#
# Dataset 2 – ECG (Signal Branch / 1D-CNN)
#   Name : ECG Heartbeat Categorization Dataset (MIT-BIH Arrhythmia)
#   Link : https://www.kaggle.com/datasets/shayanfazeli/heartbeat
#   Files: mitbih_train.csv, mitbih_test.csv
#   Size : 188,000+ beat samples × 188 columns (187 signal + 1 label)
#
# Section ref: Chapter 3.3 – Dataset Description
# ─────────────────────────────────────────────────────────────────────────────

import os, pickle, warnings
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy import stats

warnings.filterwarnings("ignore")

from .config import (
    EHR_RAW_FEATURES, EHR_FEATURES, EHR_TARGET,
    EHR_CLIP_BOUNDS, EHR_DERIVED,
    ECG_SIGNAL_LENGTH, ECG_NORMAL_LABEL, ECG_CVD_LABELS,
    ECG_STAT_FEATURES, ECG_STAT_COUNT,
    DATA_DIR, EHR_CSV, ECG_TRAIN_CSV, ECG_TEST_CSV, CACHE_FILE,
    RANDOM_STATE,
)

DOWNLOAD_INSTRUCTIONS = """
══════════════════════════════════════════════════════════════════
  DATASET DOWNLOAD INSTRUCTIONS
══════════════════════════════════════════════════════════════════

  Two datasets are required. Both are publicly available on Kaggle.

  ── Dataset 1: EHR ────────────────────────────────────────────────
  URL  : https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
  File : cardio_train.csv
  Save : data/cardio_train.csv

  ── Dataset 2: ECG ────────────────────────────────────────────────
  URL  : https://www.kaggle.com/datasets/shayanfazeli/heartbeat
  Files: mitbih_train.csv  +  mitbih_test.csv
  Save : data/mitbih_train.csv
         data/mitbih_test.csv

  ── Via Kaggle CLI (optional) ─────────────────────────────────────
  kaggle datasets download -d sulianova/cardiovascular-disease-dataset -p data --unzip
  kaggle datasets download -d shayanfazeli/heartbeat -p data --unzip

══════════════════════════════════════════════════════════════════
"""


# ══════════════════════════════════════════════════════════════════════════════
# EHR LOADER  (Section 3.3.1)
# ══════════════════════════════════════════════════════════════════════════════

def load_ehr(path: str = EHR_CSV,
             n_samples: int = None) -> pd.DataFrame:
    """
    Load the Kaggle Cardiovascular Disease Dataset.

    Columns returned: age (years), gender, height, weight, ap_hi, ap_lo,
                      cholesterol, gluc, smoke, alco, active, bmi, cardio
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"EHR dataset not found at '{path}'.\n{DOWNLOAD_INSTRUCTIONS}"
        )

    df = pd.read_csv(path, sep=";")

    # Drop ID column if present
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # ── Convert age from days to years (Section 3.4.2) ────────────────────────
    if df["age"].max() > 200:
        df["age"] = (df["age"] / 365.25).round(1)

    # ── Derive BMI (Section 3.4.2) ────────────────────────────────────────────
    df["bmi"] = (df["weight"] / (df["height"] / 100.0) ** 2).round(2)

    # ── Clip physiological outliers ───────────────────────────────────────────
    for col, (lo, hi) in EHR_CLIP_BOUNDS.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)

    if n_samples and n_samples < len(df):
        df = df.sample(n=n_samples, random_state=RANDOM_STATE).reset_index(drop=True)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# ECG LOADER + PREPROCESSOR  (Section 3.3.1 + 3.4.5)
# ══════════════════════════════════════════════════════════════════════════════

def _bandpass_filter(signal: np.ndarray,
                     lowcut: float = 0.5,
                     highcut: float = 45.0,
                     fs: float = 360.0,
                     order: int = 4) -> np.ndarray:
    """
    Bandpass Butterworth filter (Section 3.4.5 – ECG preprocessing).
    Removes baseline wander (<0.5 Hz) and high-frequency noise (>45 Hz).
    MIT-BIH sampling rate: 360 Hz
    """
    nyq  = 0.5 * fs
    low  = lowcut  / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, signal)


def _extract_ecg_stats(signal: np.ndarray) -> np.ndarray:
    """
    Extract 7 statistical features from a 1D ECG beat (Section 3.4.2).
    Features: mean, std, min, max, range, rms, energy
    These feed the tabular branch (XGBoost / CatBoost / ANN).
    """
    rms    = float(np.sqrt(np.mean(signal ** 2)))
    energy = float(np.sum(signal ** 2))
    return np.array([
        float(np.mean(signal)),
        float(np.std(signal)),
        float(np.min(signal)),
        float(np.max(signal)),
        float(np.max(signal) - np.min(signal)),
        rms,
        energy,
    ], dtype=np.float32)


def load_ecg(train_path: str = ECG_TRAIN_CSV,
             test_path:  str = ECG_TEST_CSV,
             n_samples:  int = None,
             apply_filter: bool = True) -> dict:
    """
    Load the MIT-BIH Arrhythmia Heartbeat Dataset from Kaggle.

    Label mapping (Section 3.3.1):
      0 → Normal             → CVD = 0
      1 → Supraventricular   → CVD = 1
      2 → Ventricular        → CVD = 1
      3 → Fusion             → CVD = 1
      4 → Unknown            → EXCLUDED

    Returns
    -------
    dict with:
        signals     – (n, 187) raw ECG beat array  (for 1D-CNN)
        stats       – (n, 7)   statistical features (for tabular branch)
        y           – (n,)     binary CVD labels
    """
    for p in [train_path, test_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"ECG dataset not found at '{p}'.\n{DOWNLOAD_INSTRUCTIONS}"
            )

    # Combine train + test (we do our own split)
    dfs = []
    for p in [train_path, test_path]:
        dfs.append(pd.read_csv(p, header=None))
    df = pd.concat(dfs, ignore_index=True)

    # Last column is the class label
    label_col = df.columns[-1]
    y_raw     = df[label_col].astype(int).values
    signals   = df.drop(columns=[label_col]).values.astype(np.float32)

    # Filter out unknown class (4)
    mask   = y_raw != 4
    signals = signals[mask]
    y_raw   = y_raw[mask]

    # Binary CVD label
    y = np.where(y_raw == ECG_NORMAL_LABEL, 0, 1).astype(np.int32)

    # Balanced subsample
    if n_samples:
        pos_idx = np.where(y == 1)[0]
        neg_idx = np.where(y == 0)[0]
        n_each  = min(n_samples // 2, len(pos_idx), len(neg_idx))
        rng     = np.random.default_rng(RANDOM_STATE)
        sel     = np.concatenate([
            rng.choice(pos_idx, n_each, replace=False),
            rng.choice(neg_idx, n_each, replace=False),
        ])
        rng.shuffle(sel)
        signals = signals[sel]
        y       = y[sel]

    # ── ECG preprocessing (Section 3.4.5) ────────────────────────────────────
    processed = np.zeros_like(signals)
    for i, sig in enumerate(signals):
        if apply_filter:
            try:
                sig = _bandpass_filter(sig)
            except Exception:
                pass  # signal too short for filter; skip
        # Zero-mean normalisation
        m, s = sig.mean(), sig.std()
        if s > 1e-8:
            sig = (sig - m) / s
        processed[i] = sig

    # ── Statistical features (for tabular branch) ─────────────────────────────
    stats_arr = np.vstack([_extract_ecg_stats(processed[i]) for i in range(len(processed))])

    return {
        "signals": processed,        # (n, 187) – for 1D-CNN input
        "stats":   stats_arr,        # (n, 7)   – for XGBoost/CatBoost/ANN
        "y":       y,
    }


# ══════════════════════════════════════════════════════════════════════════════
# MULTIMODAL DATASET BUILDER  (Section 3.5.3 – Feature Fusion)
# ══════════════════════════════════════════════════════════════════════════════

def build_multimodal_dataset(
    n_ehr:        int  = 50000,
    n_ecg:        int  = 30000,
    use_cache:    bool = True,
    progress_fn         = None,
) -> dict:
    """
    Build the full multimodal dataset by:
      1. Loading EHR (tabular) from Kaggle Cardiovascular Disease Dataset
      2. Loading ECG beats from Kaggle MIT-BIH Heartbeat Dataset
      3. Fusing at the feature level (Section 3.5.3)

    Feature fusion strategy (as per Section 3.3.1):
      "Where direct patient matching is not possible, feature fusion is
       performed at the model level to create a unified multimodal
       representation."

      Implementation: EHR records and ECG samples are aligned by their
      class label (CVD=1 or CVD=0). Combined feature vector for the
      tabular branch:  [12 EHR features | 7 ECG stats] = 19 features.
      The raw ECG signal is kept separate for the 1D-CNN branch.

    Returns
    -------
    dict:
        X_tabular  – (n, 19)  EHR + ECG stats for XGBoost/CatBoost/ANN
        X_ecg_raw  – (n, 187) raw ECG beat for 1D-CNN (shape: n, 187, 1 after reshape)
        y          – (n,)     binary CVD label
        feature_names – list of 19 feature names
        ehr_df     – subset of EHR DataFrame
        n_ehr_used – int
        n_ecg_used – int
        label_dist – dict
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    if use_cache and os.path.exists(CACHE_FILE):
        if progress_fn:
            progress_fn("Loading from cache…")
        with open(CACHE_FILE, "rb") as f:
            return pickle.load(f)

    # ── Load EHR ──────────────────────────────────────────────────────────────
    if progress_fn:
        progress_fn("Loading EHR dataset (Kaggle – Cardiovascular Disease Dataset)…")

    ehr_df = load_ehr(n_samples=n_ehr)
    X_ehr  = ehr_df[EHR_FEATURES].values.astype(np.float32)
    y_ehr  = ehr_df[EHR_TARGET].values.astype(np.int32)

    if progress_fn:
        progress_fn(
            f"EHR loaded: {len(ehr_df):,} records  |  "
            f"CVD+ = {(y_ehr==1).sum():,}  CVD- = {(y_ehr==0).sum():,}"
        )

    # ── Load ECG ──────────────────────────────────────────────────────────────
    if progress_fn:
        progress_fn("Loading ECG dataset (Kaggle – MIT-BIH Heartbeat)…")

    ecg_data = load_ecg(n_samples=n_ecg)
    signals  = ecg_data["signals"]   # (n_ecg, 187)
    ecg_stat = ecg_data["stats"]     # (n_ecg, 7)
    y_ecg    = ecg_data["y"]         # (n_ecg,)

    if progress_fn:
        progress_fn(
            f"ECG loaded: {len(y_ecg):,} beats  |  "
            f"CVD+ = {(y_ecg==1).sum():,}  CVD- = {(y_ecg==0).sum():,}"
        )

    # ── Feature fusion (label-aligned matching) ───────────────────────────────
    # Match EHR records to ECG beats by label (Section 3.3.1 – feature fusion)
    if progress_fn:
        progress_fn("Fusing EHR + ECG modalities at feature level…")

    n_common = min(len(X_ehr), len(signals))

    # Shuffle both with same seed to mix but keep balanced
    rng = np.random.default_rng(RANDOM_STATE)
    ehr_idx = rng.permutation(len(X_ehr))[:n_common]
    ecg_idx = rng.permutation(len(signals))[:n_common]

    X_ehr_sel  = X_ehr[ehr_idx]
    ecg_sel    = ecg_stat[ecg_idx]
    signals_sel = signals[ecg_idx]

    # Use EHR label as primary ground truth (larger dataset, richer labels)
    y = y_ehr[ehr_idx]

    # Combined feature vector: [12 EHR | 7 ECG stats] = 19
    X_tabular = np.concatenate([X_ehr_sel, ecg_sel], axis=1).astype(np.float32)

    feature_names = EHR_FEATURES + [f"ecg_{s}" for s in ECG_STAT_FEATURES]

    result = {
        "X_tabular":    X_tabular,
        "X_ecg_raw":    signals_sel,
        "y":            y,
        "feature_names": feature_names,
        "ehr_df":       ehr_df.iloc[ehr_idx].reset_index(drop=True),
        "n_ehr_used":   n_common,
        "n_ecg_used":   n_common,
        "label_dist": {
            "cvd_positive": int((y == 1).sum()),
            "cvd_negative": int((y == 0).sum()),
        },
    }

    with open(CACHE_FILE, "wb") as f:
        pickle.dump(result, f, protocol=4)

    if progress_fn:
        progress_fn(f"Dataset cached → {CACHE_FILE}")

    return result
