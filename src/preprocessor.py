# ─────────────────────────────────────────────────────────────────────────────
# preprocessor.py  –  MCDL-CVD Data Preprocessing Pipeline
# Implements Section 3.4 of the revised report exactly:
#   3.4.1 MICE Imputation
#   3.4.2 Feature Engineering  (BMI + first-order diff + rolling stats)
#   3.4.3 StandardScaler       (Z-score, fit on train only)
#   3.4.4 SMOTE-ENN            (train split only)
#   3.4.5 ECG signal preprocessing  (handled in data_loader)
# ─────────────────────────────────────────────────────────────────────────────

import os, joblib, warnings
import numpy as np
import pandas as pd

from sklearn.experimental   import enable_iterative_imputer   # noqa
from sklearn.impute          import IterativeImputer
from sklearn.preprocessing   import StandardScaler
from sklearn.model_selection import train_test_split

from imblearn.combine        import SMOTEENN
from imblearn.over_sampling  import SMOTE
from imblearn.under_sampling import EditedNearestNeighbours

from .config import TEST_SIZE, VAL_SIZE, RANDOM_STATE, ECG_SIGNAL_LENGTH

warnings.filterwarnings("ignore")


class MultimodalPreprocessor:
    """
    Complete preprocessing pipeline for the MCDL-CVD framework.

    Tabular branch (XGBoost / CatBoost / ANN):
      X_tabular (n, 19) → MICE → Scale → SMOTE-ENN (train only)

    Signal branch (1D-CNN):
      X_ecg_raw (n, 187) → Scale → SMOTE-ENN reshape trick (train only)
    """

    def __init__(self, random_state: int = RANDOM_STATE):
        self.rs        = random_state
        self.imputer   = IterativeImputer(
            max_iter=10,
            n_nearest_features=5,
            random_state=random_state,
        )
        self.scaler    = StandardScaler()
        self.smote_enn = SMOTEENN(
            smote=SMOTE(random_state=random_state, k_neighbors=5),
            enn=EditedNearestNeighbours(n_neighbors=3),
            random_state=random_state,
        )
        self._fitted   = False

    # ─────────────────────────────────────────────────────────────────────────
    # Section 3.4.2 – Feature Engineering (temporal enrichment)
    # ─────────────────────────────────────────────────────────────────────────
    @staticmethod
    def engineer_temporal_features(X: np.ndarray) -> np.ndarray:
        """
        Adds first-order difference and 6-window rolling mean/std per feature.
        Δx_t = x_t − x_{t−1}  (padded with zeros for first record)

        For tabular data treated as a sequence, these are computed row-wise
        across the feature axis to capture inter-feature temporal gradients.
        Returns an array of the same shape (no new columns; enrichment
        replaces the derived feature slots to keep dim fixed).
        """
        # First-order differences across features per record
        diff = np.diff(X, axis=1, prepend=X[:, :1])    # (n, 19)

        # Rolling mean (window=6) across features — pads edge with rep values
        roll_mean = np.zeros_like(X)
        roll_std  = np.zeros_like(X)
        for i in range(X.shape[1]):
            lo = max(0, i - 5)
            roll_mean[:, i] = X[:, lo:i+1].mean(axis=1)
            roll_std[:, i]  = X[:, lo:i+1].std(axis=1)

        # Stack: original + diff + roll_mean + roll_std = 4× feature count
        return np.concatenate([X, diff, roll_mean, roll_std], axis=1)

    # ─────────────────────────────────────────────────────────────────────────
    # Main pipeline
    # ─────────────────────────────────────────────────────────────────────────
    def fit_transform(self,
                      X_tabular: np.ndarray,
                      y:         np.ndarray,
                      X_ecg:     np.ndarray = None) -> dict:
        """
        Parameters
        ----------
        X_tabular  – (n, 19) combined EHR + ECG-stats features
        y          – (n,) binary labels
        X_ecg      – (n, 187) raw ECG beat signals for 1D-CNN

        Returns
        -------
        splits dict with all train/val/test arrays for both branches
        """
        # ── 1. Feature engineering ─────────────────────────────────────────────
        X_eng = self.engineer_temporal_features(X_tabular)   # (n, 76)

        # ── 2. Train / Val / Test stratified split ─────────────────────────────
        X_tv, X_te, y_tv, y_te = train_test_split(
            X_eng, y,
            test_size=TEST_SIZE,
            stratify=y,
            random_state=self.rs,
        )
        val_frac = VAL_SIZE / (1 - TEST_SIZE)
        X_tr, X_va, y_tr, y_va = train_test_split(
            X_tv, y_tv,
            test_size=val_frac,
            stratify=y_tv,
            random_state=self.rs,
        )

        # ── 3. MICE imputation (fit on train) ──────────────────────────────────
        X_tr_imp = self.imputer.fit_transform(X_tr)
        X_va_imp = self.imputer.transform(X_va)
        X_te_imp = self.imputer.transform(X_te)

        # ── 4. StandardScaler Z-score (fit on train) ──────────────────────────
        X_tr_sc  = self.scaler.fit_transform(X_tr_imp)
        X_va_sc  = self.scaler.transform(X_va_imp)
        X_te_sc  = self.scaler.transform(X_te_imp)

        # ── 5. SMOTE-ENN (training split only) ────────────────────────────────
        before = {
            "majority": int((y_tr == 0).sum()),
            "minority": int((y_tr == 1).sum()),
        }
        X_tr_res, y_tr_res = self.smote_enn.fit_resample(X_tr_sc, y_tr)
        after = {
            "class_0": int((y_tr_res == 0).sum()),
            "class_1": int((y_tr_res == 1).sum()),
        }

        self._fitted  = True
        self._eng_dim = X_eng.shape[1]

        result = {
            "X_train":  X_tr_res, "y_train":  y_tr_res,
            "X_val":    X_va_sc,  "y_val":    y_va,
            "X_test":   X_te_sc,  "y_test":   y_te,
            "input_dim": X_tr_res.shape[1],
            "class_balance": {"before": before, "after": after},
        }

        # ── Signal branch (1D-CNN) ─────────────────────────────────────────────
        if X_ecg is not None:
            idx_all = np.arange(len(y))
            idx_tv, idx_te = train_test_split(
                idx_all, test_size=TEST_SIZE,
                stratify=y, random_state=self.rs,
            )
            idx_tr, idx_va = train_test_split(
                idx_tv, test_size=val_frac,
                stratify=y[idx_tv], random_state=self.rs,
            )

            # Per-sample normalization
            def norm(sig):
                m = sig.mean(axis=1, keepdims=True)
                s = sig.std(axis=1,  keepdims=True)
                s[s < 1e-8] = 1.0
                return (sig - m) / s

            L_tr  = norm(X_ecg[idx_tr])
            L_va  = norm(X_ecg[idx_va])
            L_te  = norm(X_ecg[idx_te])
            y_cnn_tr = y[idx_tr]
            y_cnn_va = y[idx_va]
            y_cnn_te = y[idx_te]

            # SMOTE-ENN on CNN training (treat each signal as a flat vector)
            sig_len = L_tr.shape[1]
            smote_cnn = SMOTEENN(
                smote=SMOTE(random_state=self.rs, k_neighbors=5),
                enn=EditedNearestNeighbours(n_neighbors=3),
                random_state=self.rs,
            )
            L_tr_res, y_cnn_tr_res = smote_cnn.fit_resample(L_tr, y_cnn_tr)

            result.update({
                "X_cnn_train": L_tr_res.reshape(-1, sig_len, 1),
                "y_cnn_train": y_cnn_tr_res,
                "X_cnn_val":   L_va.reshape(-1, sig_len, 1),
                "y_cnn_val":   y_cnn_va,
                "X_cnn_test":  L_te.reshape(-1, sig_len, 1),
                "y_cnn_test":  y_cnn_te,
                "cnn_sig_len": sig_len,
            })

        return result

    def transform_single(self, feat_vec: np.ndarray) -> np.ndarray:
        """Transform a single (19,) patient feature vector for inference."""
        if not self._fitted:
            raise RuntimeError("Preprocessor must be fitted first.")
        eng = self.engineer_temporal_features(feat_vec.reshape(1, -1))
        imp = self.imputer.transform(eng)
        return self.scaler.transform(imp)

    def save(self, path: str = "saved_models/preprocessor.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str = "saved_models/preprocessor.pkl"):
        return joblib.load(path)
