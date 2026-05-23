# ─────────────────────────────────────────────────────────────────────────────
# explainer.py  –  SHAP Explainability Layer
# Section 2.2.5  – SHAP Force Plots for clinical trust (clinician-first design)
# Section 3.7.2  – Risk Visualization & Explanation Layer
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import matplotlib.pyplot as plt
import shap
from .config import MODEL_COLORS, FEATURE_LABELS

_BG = "#0e1117"
_AX = "#1a1d27"
_TX = "#e0e0e0"
_GR = "#2e3147"


class SHAPExplainer:
    """
    SHAP wrapper for the MCDL-CVD model suite.

    - TreeExplainer (exact SHAP) for XGBoost and CatBoost
    - KernelExplainer (sampling-based) for ANN (1D-CNN is excluded — raw signal input)

    Section 2.2.5A:
      "SHAP assigns each clinical biomarker a Shapley value that represents
       its specific contribution to the final risk prediction for an
       individual patient."
    """

    def __init__(self, model, model_name: str,
                 X_background: np.ndarray,
                 feature_names: list):
        self.model_name    = model_name
        self.feature_names = feature_names
        self._explainer    = self._build(model, X_background)

    def _build(self, model, X_bg):
        if self.model_name in ("XGBoost", "CatBoost"):
            return shap.TreeExplainer(model.model)
        # ANN → KernelExplainer on background sample
        bg  = shap.sample(X_bg, min(200, len(X_bg)))
        def fn(x): return model.predict_proba(x)[:, 1]
        return shap.KernelExplainer(fn, bg, link="logit")

    def shap_values(self, X: np.ndarray) -> np.ndarray:
        sv = self._explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        return sv

    # ── Section 2.2.5A – Global Interpretability ────────────────────────────
    def global_importance_fig(self, X: np.ndarray,
                               top_n: int = 20,
                               figsize=(9, 6)) -> plt.Figure:
        """
        Mean |SHAP| bar chart — which risk factors are most influential
        across the entire patient population.
        """
        sv       = self.shap_values(X)
        mean_abs = np.abs(sv).mean(axis=0)
        order    = np.argsort(mean_abs)[::-1][:top_n]
        color    = MODEL_COLORS.get(self.model_name, "#3B82F6")

        labels = [FEATURE_LABELS.get(self.feature_names[i],
                                      self.feature_names[i])
                  for i in reversed(order)]
        values = [mean_abs[i] for i in reversed(order)]

        fig, ax = plt.subplots(figsize=figsize)
        fig.patch.set_facecolor(_BG)
        ax.set_facecolor(_AX)
        ax.spines[["top","right","bottom","left"]].set_color(_GR)

        ax.barh(labels, values, color=color, height=0.65, edgecolor="none")
        ax.set_xlabel("Mean |SHAP value|",      color=_TX, fontsize=10)
        ax.set_title(
            f"{self.model_name} – Global Feature Importance (SHAP)\n"
            "Section 2.2.5A – Global Interpretability",
            color=_TX, fontsize=11, fontweight="bold",
        )
        ax.tick_params(colors=_TX, labelsize=8)
        ax.grid(axis="x", color=_GR, lw=0.5, alpha=0.6)
        fig.tight_layout()
        return fig

    # ── Section 2.2.5A – Local Interpretability (Force/Waterfall) ───────────
    def local_waterfall_fig(self, x_single: np.ndarray,
                             figsize=(9, 5)) -> plt.Figure:
        """
        Patient-level waterfall plot:
          Red bars  → biomarkers that INCREASE CVD risk
          Blue bars → biomarkers that DECREASE CVD risk

        Section 3.7.2:
          "The system renders a SHAP Force Plot directly within the GUI,
           visually explaining which specific biomarkers (highlighted in red
           for risk or blue for protection) drove that particular patient's score."
        """
        if x_single.ndim == 1:
            x_single = x_single.reshape(1, -1)

        sv    = self.shap_values(x_single)[0]
        order = np.argsort(np.abs(sv))[::-1][:15]
        feats  = [FEATURE_LABELS.get(self.feature_names[i], self.feature_names[i])
                  for i in order]
        vals   = [sv[i] for i in order]
        colors = ["#EF5350" if v > 0 else "#3B82F6" for v in vals]

        fig, ax = plt.subplots(figsize=figsize)
        fig.patch.set_facecolor(_BG)
        ax.set_facecolor(_AX)
        ax.spines[["top","right","bottom","left"]].set_color(_GR)

        ax.barh(list(reversed(feats)),
                list(reversed(vals)),
                color=list(reversed(colors)),
                height=0.6, edgecolor="none")
        ax.axvline(0, color="#888", lw=0.8)

        for bar, val in zip(ax.patches, list(reversed(vals))):
            ax.text(
                val + (0.001 if val >= 0 else -0.001),
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.3f}",
                ha="left" if val >= 0 else "right",
                va="center", color=_TX, fontsize=8,
            )

        ax.set_xlabel("SHAP value (contribution to CVD risk)",
                      color=_TX, fontsize=10)
        ax.set_title(
            f"{self.model_name} – Patient Risk Explanation (SHAP Force Plot)\n"
            "Section 3.7.2 – Risk Visualization & Explanation Layer",
            color=_TX, fontsize=10, fontweight="bold",
        )
        ax.tick_params(colors=_TX, labelsize=8)
        ax.grid(axis="x", color=_GR, lw=0.4, alpha=0.5)

        from matplotlib.patches import Patch
        ax.legend(
            handles=[
                Patch(color="#EF5350", label="Increases CVD risk ↑"),
                Patch(color="#3B82F6", label="Decreases CVD risk ↓"),
            ],
            facecolor=_AX, labelcolor=_TX, fontsize=9,
        )
        fig.tight_layout()
        return fig
