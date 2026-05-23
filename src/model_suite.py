# ─────────────────────────────────────────────────────────────────────────────
# model_suite.py  –  MCDL-CVD Four-Model Architecture Suite
# Implements Section 3.5 of the revised report exactly
# ─────────────────────────────────────────────────────────────────────────────

import os, time, joblib, warnings
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential, Input
from tensorflow.keras.layers import (
    Dense, Dropout, BatchNormalization,
    Conv1D, MaxPooling1D, GlobalAveragePooling1D, Flatten,
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

import xgboost as xgb
from catboost import CatBoostClassifier

from .config import (
    XGBOOST_PARAMS, CATBOOST_PARAMS,
    ANN_PARAMS, CNN_PARAMS,
    MODELS_DIR, RANDOM_STATE,
)

warnings.filterwarnings("ignore")
tf.get_logger().setLevel("ERROR")


def _keras_callbacks(patience: int = 10):
    """EarlyStopping + ReduceLROnPlateau (Section 3.6.3 – patience=10 epochs)."""
    return [
        EarlyStopping(
            monitor="val_auc", mode="max",
            patience=patience,
            restore_best_weights=True,
            verbose=0,
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=patience // 2,
            min_lr=1e-6, verbose=0,
        ),
    ]


# ══════════════════════════════════════════════════════════════════════════════
# 1. XGBoost – Extreme Gradient Boosting  (Section 3.5.1)
#    Objective : binary:logistic
#    Reg term  : Ω(f_k) = γT + λ‖w‖²
#    Input     : combined tabular (EHR + ECG stats) feature vector
# ══════════════════════════════════════════════════════════════════════════════
class XGBoostModel:
    name = "XGBoost"

    def __init__(self):
        p = XGBOOST_PARAMS.copy()
        self.model = xgb.XGBClassifier(**p)
        self.training_time = None

    def fit(self, X_train, y_train, X_val=None, y_val=None, **_):
        t0 = time.time()
        eval_set = [(X_val, y_val)] if X_val is not None else None
        self.model.fit(X_train, y_train,
                       eval_set=eval_set,
                       verbose=False)
        self.training_time = round(time.time() - t0, 1)
        return self

    def predict(self, X):       return self.model.predict(X)
    def predict_proba(self, X): return self.model.predict_proba(X)

    def save(self, d: str = MODELS_DIR):
        os.makedirs(d, exist_ok=True)
        joblib.dump(self, os.path.join(d, "xgboost.pkl"))

    @staticmethod
    def load(d: str = MODELS_DIR):
        return joblib.load(os.path.join(d, "xgboost.pkl"))


# ══════════════════════════════════════════════════════════════════════════════
# 2. CatBoost – Ordered Boosting  (Section 3.5.1)
#    Reduces prediction shift for categorical clinical variables
#    (cholesterol, gluc, gender, smoke, alco, active)
# ══════════════════════════════════════════════════════════════════════════════
class CatBoostModel:
    name = "CatBoost"

    def __init__(self):
        self.model = CatBoostClassifier(**CATBOOST_PARAMS)
        self.training_time = None

    def fit(self, X_train, y_train, X_val=None, y_val=None, **_):
        t0 = time.time()
        eval_set = (X_val, y_val) if X_val is not None else None
        self.model.fit(X_train, y_train,
                       eval_set=eval_set,
                       use_best_model=(eval_set is not None))
        self.training_time = round(time.time() - t0, 1)
        return self

    def predict(self, X):       return self.model.predict(X)
    def predict_proba(self, X): return self.model.predict_proba(X)

    def save(self, d: str = MODELS_DIR):
        os.makedirs(d, exist_ok=True)
        joblib.dump(self, os.path.join(d, "catboost.pkl"))

    @staticmethod
    def load(d: str = MODELS_DIR):
        return joblib.load(os.path.join(d, "catboost.pkl"))


# ══════════════════════════════════════════════════════════════════════════════
# 3. ANN – Artificial Neural Network  (Section 3.5.2)
#    Architecture: Input → [Dense→BN→Dropout] × 4 → Sigmoid output
#    Activation  : ReLU hidden, Sigmoid output
#    Loss        : Binary Cross-Entropy
#    Optimizer   : Adam (lr = 0.001, from grid search)
#    Batch sizes tried: 32, 64, 128 → optimal = 64
#    Units tried : 64, 128, 256 → optimal = [256, 128, 64, 32]
# ══════════════════════════════════════════════════════════════════════════════
class ANNModel:
    name = "ANN"

    def __init__(self, input_dim: int):
        self.input_dim     = input_dim
        self.model         = self._build(input_dim)
        self.history       = None
        self.training_time = None

    @staticmethod
    def _build(input_dim: int) -> Sequential:
        p = ANN_PARAMS
        m = Sequential(name="ANN")
        m.add(Input(shape=(input_dim,)))

        for units in p["layers"]:
            m.add(Dense(units, activation="relu",
                        kernel_initializer="he_uniform"))
            m.add(BatchNormalization())
            m.add(Dropout(p["dropout"]))

        m.add(Dense(1, activation="sigmoid"))

        m.compile(
            optimizer=Adam(learning_rate=p["learning_rate"]),
            loss="binary_crossentropy",
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
        )
        return m

    def fit(self, X_train, y_train, X_val=None, y_val=None, **_):
        t0 = time.time()
        p  = ANN_PARAMS
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val) if X_val is not None else None,
            epochs=p["epochs"],
            batch_size=p["batch_size"],
            callbacks=_keras_callbacks(p["patience"]),
            verbose=0,
        )
        self.training_time = round(time.time() - t0, 1)
        return self

    def predict(self, X):
        return (self.model.predict(X, verbose=0).flatten() >= 0.5).astype(int)

    def predict_proba(self, X):
        p = self.model.predict(X, verbose=0).flatten()
        return np.column_stack([1 - p, p])

    def save(self, d: str = MODELS_DIR):
        os.makedirs(d, exist_ok=True)
        self.model.save(os.path.join(d, "ann.keras"))
        tmp, self.model = self.model, None
        joblib.dump(self, os.path.join(d, "ann_wrapper.pkl"))
        self.model = tmp

    @staticmethod
    def load(d: str = MODELS_DIR):
        w = joblib.load(os.path.join(d, "ann_wrapper.pkl"))
        w.model = tf.keras.models.load_model(os.path.join(d, "ann.keras"))
        return w


# ══════════════════════════════════════════════════════════════════════════════
# 4. 1D-CNN – One-Dimensional Convolutional Neural Network  (Section 3.5.2)
#    Input     : raw ECG beat signal (n, 187, 1) from MIT-BIH dataset
#    Convolution: (x * k)_t = Σ x_{t+i-1} · k_i   (local pattern detection)
#    MaxPool   : p_t = max_{i∈window}(x_i)         (dominant feature extraction)
#    Architecture: 4 Conv blocks → GlobalAvgPool → Dense head → Sigmoid
#    Filters tried: 64, 128, 256 → optimal = [32, 64, 128, 256]
#    Dropout tried: 0.1, 0.2, 0.3 → optimal = 0.3
#    lr tried  : 0.001, 0.0005, 0.0001 → optimal = 0.0005
# ══════════════════════════════════════════════════════════════════════════════
class CNNModel:
    name = "1D-CNN"

    def __init__(self, sig_len: int = 187):
        self.sig_len       = sig_len
        self.model         = self._build(sig_len)
        self.history       = None
        self.training_time = None

    @staticmethod
    def _build(sig_len: int) -> Sequential:
        p       = CNN_PARAMS
        filters = p["filters"]
        ks      = p["kernel_sizes"]

        m = Sequential(name="1D_CNN")
        m.add(Input(shape=(sig_len, 1)))

        # Block 1
        m.add(Conv1D(filters[0], ks[0], activation="relu", padding="same"))
        m.add(BatchNormalization())
        m.add(Conv1D(filters[0], ks[0], activation="relu", padding="same"))
        m.add(MaxPooling1D(pool_size=2))
        m.add(Dropout(p["dropout"]))

        # Block 2
        m.add(Conv1D(filters[1], ks[1], activation="relu", padding="same"))
        m.add(BatchNormalization())
        m.add(Conv1D(filters[1], ks[1], activation="relu", padding="same"))
        m.add(MaxPooling1D(pool_size=2))
        m.add(Dropout(p["dropout"]))

        # Block 3
        m.add(Conv1D(filters[2], ks[2], activation="relu", padding="same"))
        m.add(BatchNormalization())
        m.add(Conv1D(filters[2], ks[2], activation="relu", padding="same"))
        m.add(MaxPooling1D(pool_size=2))
        m.add(Dropout(p["dropout"]))

        # Block 4
        m.add(Conv1D(filters[3], ks[3], activation="relu", padding="same"))
        m.add(BatchNormalization())
        m.add(GlobalAveragePooling1D())

        # Classifier head
        m.add(Dense(128, activation="relu"))
        m.add(Dropout(p["dropout"]))
        m.add(Dense(64,  activation="relu"))
        m.add(Dropout(p["dropout"] * 0.67))
        m.add(Dense(1,   activation="sigmoid"))

        m.compile(
            optimizer=Adam(learning_rate=p["learning_rate"]),
            loss="binary_crossentropy",
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
        )
        return m

    def fit(self, X_train, y_train, X_val=None, y_val=None, **_):
        t0 = time.time()
        p  = CNN_PARAMS
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val) if X_val is not None else None,
            epochs=p["epochs"],
            batch_size=p["batch_size"],
            callbacks=_keras_callbacks(p["patience"]),
            verbose=0,
        )
        self.training_time = round(time.time() - t0, 1)
        return self

    def predict(self, X):
        return (self.model.predict(X, verbose=0).flatten() >= 0.5).astype(int)

    def predict_proba(self, X):
        p = self.model.predict(X, verbose=0).flatten()
        return np.column_stack([1 - p, p])

    def save(self, d: str = MODELS_DIR):
        os.makedirs(d, exist_ok=True)
        self.model.save(os.path.join(d, "cnn.keras"))
        tmp, self.model = self.model, None
        joblib.dump(self, os.path.join(d, "cnn_wrapper.pkl"))
        self.model = tmp

    @staticmethod
    def load(d: str = MODELS_DIR):
        w = joblib.load(os.path.join(d, "cnn_wrapper.pkl"))
        w.model = tf.keras.models.load_model(os.path.join(d, "cnn.keras"))
        return w


# ══════════════════════════════════════════════════════════════════════════════
# ModelSuite  –  Section 3.5.3 + 3.6  (all four together)
# ══════════════════════════════════════════════════════════════════════════════
class ModelSuite:
    def __init__(self, input_dim: int, sig_len: int = 187):
        self.input_dim = input_dim
        self.sig_len   = sig_len
        self.models    = {
            "XGBoost":  XGBoostModel(),
            "CatBoost": CatBoostModel(),
            "ANN":      ANNModel(input_dim),
            "1D-CNN":   CNNModel(sig_len),
        }
        self._trained = False

    def fit(self, splits: dict, progress_fn=None):
        for name, model in self.models.items():
            if progress_fn:
                progress_fn(name)
            if name == "1D-CNN":
                model.fit(splits["X_cnn_train"], splits["y_cnn_train"],
                          splits["X_cnn_val"],   splits["y_cnn_val"])
            else:
                model.fit(splits["X_train"],     splits["y_train"],
                          splits["X_val"],        splits["y_val"])
        self._trained = True
        return self

    def predict_all(self, X, X_cnn=None):
        out = {}
        for name, model in self.models.items():
            inp = X_cnn if (name == "1D-CNN" and X_cnn is not None) else X
            out[name] = model.predict(inp)
        return out

    def predict_proba_all(self, X, X_cnn=None):
        out = {}
        for name, model in self.models.items():
            inp = X_cnn if (name == "1D-CNN" and X_cnn is not None) else X
            out[name] = model.predict_proba(inp)
        return out

    def ensemble_proba(self, X, X_cnn=None):
        return np.mean([
            m.predict_proba(
                X_cnn if (n == "1D-CNN" and X_cnn is not None) else X
            )[:, 1]
            for n, m in self.models.items()
        ], axis=0)

    def save_all(self, d: str = MODELS_DIR):
        for m in self.models.values():
            m.save(d)

    @staticmethod
    def load_all(input_dim: int, sig_len: int = 187,
                 d: str = MODELS_DIR) -> "ModelSuite":
        s = ModelSuite(input_dim, sig_len)
        s.models["XGBoost"]  = XGBoostModel.load(d)
        s.models["CatBoost"] = CatBoostModel.load(d)
        s.models["ANN"]      = ANNModel.load(d)
        s.models["1D-CNN"]   = CNNModel.load(d)
        s._trained = True
        return s
