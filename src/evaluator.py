# ─────────────────────────────────────────────────────────────────────────────
# evaluator.py  –  MCDL-CVD Evaluation Metrics
# Section 3.6 of the revised report:
#   3.6.1 Accuracy · Sensitivity · Precision · F1-Score
#   3.6.2 AUC-ROC · Log-Loss
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, recall_score, precision_score,
    f1_score, roc_auc_score, log_loss,
    confusion_matrix, roc_curve, classification_report,
)

from .config import MODEL_COLORS

_BG = "#0e1117"
_AX = "#1a1d27"
_TX = "#e0e0e0"
_GR = "#2e3147"


def _style(ax, title=""):
    ax.set_facecolor(_AX)
    for sp in ax.spines.values():
        sp.set_color(_GR)
    ax.tick_params(colors=_TX, labelsize=9)
    ax.xaxis.label.set_color(_TX)
    ax.yaxis.label.set_color(_TX)
    if title:
        ax.set_title(title, color=_TX, fontsize=11, fontweight="bold", pad=8)
    ax.grid(axis="y", color=_GR, lw=0.5, alpha=0.6)


# ── Core metric computation (Section 3.6.1 & 3.6.2) ──────────────────────────
def compute_metrics(y_true, y_pred, y_prob) -> dict:
    """
    Accuracy    = (TP+TN) / (TP+TN+FP+FN)
    Sensitivity = TP / (TP+FN)
    Precision   = TP / (TP+FP)
    F1-Score    = 2 * (P*R) / (P+R)
    AUC-ROC     = ∫ TPR d(FPR)
    Log-Loss    = -1/N * Σ [y·log(ŷ) + (1-y)·log(1-ŷ)]
    """
    return {
        "Accuracy":    round(accuracy_score(y_true, y_pred)                    * 100, 2),
        "Sensitivity": round(recall_score(y_true, y_pred, zero_division=0)     * 100, 2),
        "Precision":   round(precision_score(y_true, y_pred, zero_division=0)  * 100, 2),
        "F1-Score":    round(f1_score(y_true, y_pred, zero_division=0)         * 100, 2),
        "AUC-ROC":     round(roc_auc_score(y_true, y_prob)                     * 100, 2),
        "Log-Loss":    round(log_loss(y_true, y_prob),                                4),
    }


def compute_all_metrics(suite, splits: dict) -> pd.DataFrame:
    X_te     = splits["X_test"];    y_te = splits["y_test"]
    X_cnn_te = splits.get("X_cnn_test")
    y_cnn_te = splits.get("y_cnn_test", y_te)

    rows = []
    for name, model in suite.models.items():
        X_inp = X_cnn_te if (name == "1D-CNN" and X_cnn_te is not None) else X_te
        y_inp = y_cnn_te if (name == "1D-CNN" and X_cnn_te is not None) else y_te
        yp    = model.predict(X_inp)
        ypr   = model.predict_proba(X_inp)[:, 1]
        m     = compute_metrics(y_inp, yp, ypr)
        m["Model"]         = name
        m["Training Time"] = f"{getattr(model,'training_time',0):.1f}s"
        rows.append(m)

    # Ensemble
    ep   = suite.ensemble_proba(X_te, X_cnn_te)
    epd  = (ep >= 0.5).astype(int)
    em   = compute_metrics(y_te, epd, ep)
    em["Model"] = "Ensemble"; em["Training Time"] = "—"
    rows.append(em)

    return pd.DataFrame(rows).set_index("Model")


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_roc_curves(suite, splits, figsize=(8, 5)):
    X_te     = splits["X_test"];    y_te = splits["y_test"]
    X_cnn_te = splits.get("X_cnn_test")
    y_cnn_te = splits.get("y_cnn_test", y_te)

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(_BG)
    _style(ax, "ROC Curves – All Models (Section 3.6.2)")
    ax.grid(axis="both", color=_GR, lw=0.5, alpha=0.4)

    for name, model in suite.models.items():
        X_inp = X_cnn_te if (name == "1D-CNN" and X_cnn_te is not None) else X_te
        y_inp = y_cnn_te if (name == "1D-CNN" and X_cnn_te is not None) else y_te
        ypr   = model.predict_proba(X_inp)[:, 1]
        fpr, tpr, _ = roc_curve(y_inp, ypr)
        auc = roc_auc_score(y_inp, ypr)
        ax.plot(fpr, tpr, color=MODEL_COLORS[name], lw=2,
                label=f"{name}  AUC={auc:.3f}")

    ep = suite.ensemble_proba(X_te, X_cnn_te)
    fpr, tpr, _ = roc_curve(y_te, ep)
    auc = roc_auc_score(y_te, ep)
    ax.plot(fpr, tpr, color="#A855F7", lw=2.5, ls="--",
            label=f"Ensemble  AUC={auc:.3f}")

    ax.plot([0,1],[0,1],"--", color="#555", lw=1, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(facecolor=_AX, labelcolor=_TX, fontsize=9)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(model, X_test, y_test,
                           model_name="", figsize=(5, 4)):
    yp  = model.predict(X_test)
    cm  = confusion_matrix(y_test, yp)
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(_BG)
    ax.set_facecolor(_AX)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No CVD","CVD"],
                yticklabels=["No CVD","CVD"],
                ax=ax, annot_kws={"fontsize":12,"color":"white"})
    ax.set_xlabel("Predicted",  color=_TX)
    ax.set_ylabel("Actual",     color=_TX)
    ax.set_title(model_name,    color=_TX, fontweight="bold")
    ax.tick_params(colors=_TX)
    fig.tight_layout()
    return fig


def plot_radar(metrics_df, figsize=(7, 6)):
    cats   = ["Accuracy","Sensitivity","Precision","F1-Score","AUC-ROC"]
    models = [m for m in metrics_df.index if m != "Ensemble"]
    angles = np.linspace(0, 2*np.pi, len(cats), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(_BG)
    ax.set_facecolor(_AX)
    ax.spines["polar"].set_color(_GR)
    ax.tick_params(colors=_TX, labelsize=8)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cats, color=_TX, fontsize=9)
    ax.set_ylim(50, 100)

    for name in models:
        vals = metrics_df.loc[name, cats].tolist() + [metrics_df.loc[name, cats[0]]]
        ax.plot(angles, vals, color=MODEL_COLORS.get(name,"#fff"), lw=2, label=name)
        ax.fill(angles, vals, color=MODEL_COLORS.get(name,"#fff"), alpha=0.08)

    ax.set_title("Performance Radar", color=_TX, fontsize=12,
                 fontweight="bold", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3,1.15),
              facecolor=_AX, labelcolor=_TX, fontsize=9)
    fig.tight_layout()
    return fig


def plot_metrics_bar(metrics_df, metric="AUC-ROC", figsize=(7, 4)):
    models = list(metrics_df.index)
    values = metrics_df[metric].values
    colors = [MODEL_COLORS.get(m, "#A855F7") for m in models]

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(_BG)
    _style(ax, f"{metric} – Model Comparison")

    bars = ax.bar(models, values, color=colors, width=0.55, edgecolor="none")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.3,
                f"{val:.1f}{'%' if metric != 'Log-Loss' else ''}",
                ha="center", va="bottom",
                color=_TX, fontsize=10, fontweight="bold")

    ax.set_ylim(max(0, min(values) - 5), min(100, max(values) + 8))
    ax.set_ylabel(metric)
    fig.tight_layout()
    return fig


def plot_ecg_signal(signal: np.ndarray,
                    label: str = "",
                    figsize=(12, 2.5)) -> plt.Figure:
    """Plot a single MIT-BIH ECG beat (187 samples)."""
    t   = np.arange(len(signal))
    col = "#EF5350" if "CVD" in str(label).upper() else "#22C55E"

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(_BG)
    ax.set_facecolor(_AX)
    ax.plot(t, signal, color=col, lw=1.2)
    ax.axhline(0, color=_GR, lw=0.5)
    ax.set_xlabel("Sample (187 time-steps @ 360 Hz)",
                  color=_TX, fontsize=9)
    ax.set_ylabel("Normalised amplitude", color=_TX, fontsize=9)
    ax.set_title(f"MIT-BIH ECG Beat  –  {label}",
                 color=col, fontsize=11, fontweight="bold")
    ax.tick_params(colors=_TX)
    ax.spines[["top","right","bottom","left"]].set_color(_GR)
    ax.grid(color=_GR, lw=0.4, alpha=0.5)
    fig.tight_layout()
    return fig


def get_report(model, X_test, y_test) -> str:
    return classification_report(
        y_test, model.predict(X_test),
        target_names=["No CVD","CVD"], digits=4,
    )
