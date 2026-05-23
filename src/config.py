# ─────────────────────────────────────────────────────────────────────────────
# config.py  –  MCDL-CVD Framework Constants
# Aligned with revised report (Chapter 3 – Methodology)
# ─────────────────────────────────────────────────────────────────────────────

# ══════════════════════════════════════════════════════════════════════════════
# DATASET 1 – EHR (Tabular Branch)
# Source : https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
# Records: 70,000 | Target: cardio (0 = no CVD, 1 = CVD)
# ══════════════════════════════════════════════════════════════════════════════
EHR_RAW_FEATURES = [
    "age",          # days in raw CSV → converted to years
    "gender",       # 1=female, 2=male
    "height",       # cm
    "weight",       # kg
    "ap_hi",        # systolic blood pressure (mmHg)
    "ap_lo",        # diastolic blood pressure (mmHg)
    "cholesterol",  # 1=normal, 2=above normal, 3=well above normal
    "gluc",         # 1=normal, 2=above normal, 3=well above normal
    "smoke",        # 0/1
    "alco",         # 0/1
    "active",       # 0/1
]

# Derived features added by feature engineering (Section 3.4.2)
EHR_DERIVED = ["bmi"]   # weight/(height/m)^2

EHR_FEATURES = EHR_RAW_FEATURES + EHR_DERIVED     # 12 tabular features
EHR_FEATURE_COUNT = len(EHR_FEATURES)              # 12

EHR_TARGET   = "cardio"

# Human-readable labels for GUI/SHAP plots
FEATURE_LABELS = {
    "age":         "Age (years)",
    "gender":      "Gender",
    "height":      "Height (cm)",
    "weight":      "Weight (kg)",
    "ap_hi":       "Systolic BP (mmHg)",
    "ap_lo":       "Diastolic BP (mmHg)",
    "cholesterol": "Cholesterol Level",
    "gluc":        "Glucose Level",
    "smoke":       "Smoker",
    "alco":        "Alcohol Consumer",
    "active":      "Physically Active",
    "bmi":         "BMI (kg/m²)",
}

# Physiological clipping ranges (outlier removal – preprocessing pipeline)
EHR_CLIP_BOUNDS = {
    "age":    (18.0,  90.0),
    "height": (140.0, 210.0),
    "weight": (40.0,  200.0),
    "bmi":    (12.0,   55.0),
    "ap_hi":  (80.0,  250.0),
    "ap_lo":  (50.0,  150.0),
}

# ══════════════════════════════════════════════════════════════════════════════
# DATASET 2 – ECG Signal (Signal Branch / 1D-CNN)
# Source : https://www.kaggle.com/datasets/shayanfazeli/heartbeat
# Files  : mitbih_train.csv, mitbih_test.csv
# Records: 188,000+ ECG beat samples | 187 time-steps + 1 label column
# Labels : 0=Normal, 1=Supraventricular, 2=Ventricular, 3=Fusion, 4=Unknown
# ══════════════════════════════════════════════════════════════════════════════
ECG_SIGNAL_LENGTH  = 187        # number of time-steps per beat sample
ECG_NORMAL_LABEL   = 0          # MIT-BIH class 0 = Normal → CVD label 0
ECG_CVD_LABELS     = {1, 2, 3}  # Arrhythmia → CVD label 1  (class 4 = Unknown, excluded)

# ══════════════════════════════════════════════════════════════════════════════
# COMBINED FEATURE VECTOR (tabular branch models: XGBoost, CatBoost, ANN)
# ECG stats extracted per-beat: mean, std, min, max, range, rms, energy
# ══════════════════════════════════════════════════════════════════════════════
ECG_STAT_FEATURES  = ["mean", "std", "min", "max", "range", "rms", "energy"]
ECG_STAT_COUNT     = len(ECG_STAT_FEATURES)        # 7

# Total combined feature dim for XGBoost / CatBoost / ANN
COMBINED_FEATURE_COUNT = EHR_FEATURE_COUNT + ECG_STAT_COUNT  # 19

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS  (Section 3.6.3 – Grid Search tuning)
# ══════════════════════════════════════════════════════════════════════════════

XGBOOST_PARAMS = {
    "n_estimators":      600,
    "max_depth":         6,
    "learning_rate":     0.001,     # from grid: [0.001, 0.0005, 0.0001]
    "subsample":         0.8,
    "colsample_bytree":  0.8,
    "min_child_weight":  3,
    "reg_alpha":         0.1,
    "reg_lambda":        1.0,
    "eval_metric":       "logloss",
    "random_state":      42,
    "n_jobs":            -1,
    "verbosity":         0,
}

CATBOOST_PARAMS = {
    "iterations":        600,
    "depth":             6,
    "learning_rate":     0.001,
    "loss_function":     "Logloss",
    "eval_metric":       "AUC",
    "l2_leaf_reg":       3,
    "random_seed":       42,
    "verbose":           False,
}

ANN_PARAMS = {
    "layers":        [256, 128, 64, 32],
    "dropout":       0.3,
    "learning_rate": 0.001,
    "batch_size":    64,
    "epochs":        80,
    "patience":      10,
}

CNN_PARAMS = {
    "filters":       [32, 64, 128, 256],
    "kernel_sizes":  [7,  5,  3,   3],
    "dropout":       0.3,
    "learning_rate": 0.0005,
    "batch_size":    64,
    "epochs":        60,
    "patience":      10,
}

# ══════════════════════════════════════════════════════════════════════════════
# TRAINING SPLITS  (Section 3.6)
# ══════════════════════════════════════════════════════════════════════════════
TEST_SIZE    = 0.20
VAL_SIZE     = 0.10
RANDOM_STATE = 42

# ══════════════════════════════════════════════════════════════════════════════
# MODEL COLORS  (UI theme)
# ══════════════════════════════════════════════════════════════════════════════
MODEL_COLORS = {
    "XGBoost":  "#3B82F6",
    "CatBoost": "#22C55E",
    "ANN":      "#F97316",
    "1D-CNN":   "#EC4899",
}

# ══════════════════════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════════════════════
DATA_DIR       = "data"
MODELS_DIR     = "saved_models"
EHR_CSV        = "data/cardio_train.csv"
ECG_TRAIN_CSV  = "data/mitbih_train.csv"
ECG_TEST_CSV   = "data/mitbih_test.csv"
CACHE_FILE     = "data/mcdl_dataset_cache.pkl"
