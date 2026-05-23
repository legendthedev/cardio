# ═══════════════════════════════════════════════════════════════════════════════
#  MCDL-CVD  ·  Multimodal Deep Learning Framework for Cardiovascular Risk
#  Kwara State University, Malete  –  B.Sc. Computer Science Project
#  Streamlit GUI (Section 3.7)
# ═══════════════════════════════════════════════════════════════════════════════

import os, sys, warnings, time
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(__file__))

from src.config       import (MODEL_COLORS, EHR_FEATURES, ECG_STAT_FEATURES,
                               ECG_SIGNAL_LENGTH, EHR_CSV, ECG_TRAIN_CSV,
                               ECG_TEST_CSV, FEATURE_LABELS)
from src.data_loader  import (build_multimodal_dataset, load_ecg,
                               DOWNLOAD_INSTRUCTIONS)
from src.preprocessor import MultimodalPreprocessor
from src.model_suite  import ModelSuite
from src.evaluator    import (compute_all_metrics, plot_roc_curves,
                               plot_confusion_matrix, plot_radar,
                               plot_metrics_bar, get_report, plot_ecg_signal)
from src.explainer    import SHAPExplainer


# ══════════════════════════════════════════════════════════════════════════════
# Page config
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title  = "MCDL-CVD CDSS",
    page_icon   = "🫀",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"]{background:#0e1117;}
[data-testid="stSidebar"]{background:#111520;border-right:1px solid #1e2535;}
h1,h2,h3,h4,h5,h6,p,label,div{color:#e0e0e0!important;}
.card{background:#1a1d27;border-radius:10px;padding:16px;
      border:0.5px solid #2a2f45;margin-bottom:10px;}
.stButton>button{background:linear-gradient(135deg,#1565C0,#1E88E5);
  color:white!important;border:none;border-radius:8px;
  padding:10px 26px;font-size:.9rem;font-weight:600;}
.stButton>button:hover{opacity:.85;}
a{color:#60a5fa!important;}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar – Section 3.7.2 navigation
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🫀 MCDL-CVD")
    st.markdown("**Multimodal CVD Risk Assessment**  \nKwara State University")
    st.markdown("---")
    page = st.radio("", [
        "🏠 Overview",
        "📥 Data Setup",
        "🔬 Train Models",
        "📡 ECG Signal Viewer",
        "🩺 Risk Assessment",
        "📊 Model Comparison",
        "📐 Methodology",
    ], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("""<small style='color:#4a5a7a'>
<b>EHR Dataset:</b><br>Kaggle – Cardiovascular Disease<br>
sulianova · 70,000 records<br><br>
<b>ECG Dataset:</b><br>Kaggle – MIT-BIH Heartbeat<br>
shayanfazeli · 188,000+ beats<br><br>
<b>Models:</b> XGBoost · CatBoost · ANN · 1D-CNN<br>
<b>Preprocessing:</b> MICE + SMOTE-ENN<br>
<b>XAI:</b> SHAP (Force Plots)
</small>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 – Overview
# ══════════════════════════════════════════════════════════════════════════════
def page_overview():
    st.title("MCDL-CVD · Multimodal Deep Learning Framework")
    st.markdown(
        "**Development of a Multimodal Deep Learning Framework for Cardiovascular Risk Assessment**  \n"
        "Kwara State University, Malete — B.Sc. Computer Science, May 2026"
    )
    st.markdown("---")

    # Dataset cards
    st.subheader("📂 Datasets (Section 3.3)")
    d1, d2 = st.columns(2)
    with d1:
        st.markdown("""<div class='card'>
<b style='color:#3B82F6'>Dataset 1 – EHR (Tabular Branch)</b><br>
<b>Cardiovascular Disease Dataset</b><br>
<small style='color:#9aaac5'>
🔗 <a href='https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset'>
kaggle.com/datasets/sulianova/cardiovascular-disease-dataset</a><br><br>
• 70,000 patient records<br>
• 11 clinical features: age, gender, height, weight,<br>
&nbsp;&nbsp;systolic/diastolic BP, cholesterol, glucose,<br>
&nbsp;&nbsp;smoking, alcohol, physical activity<br>
• Binary target: cardio (0=No CVD, 1=CVD)<br>
• Derived feature: BMI (Section 3.4.2)<br>
• File: <code>cardio_train.csv</code>
</small></div>""", unsafe_allow_html=True)

    with d2:
        st.markdown("""<div class='card'>
<b style='color:#EC4899'>Dataset 2 – ECG Signal Branch (1D-CNN)</b><br>
<b>ECG Heartbeat Categorization (MIT-BIH)</b><br>
<small style='color:#9aaac5'>
🔗 <a href='https://www.kaggle.com/datasets/shayanfazeli/heartbeat'>
kaggle.com/datasets/shayanfazeli/heartbeat</a><br><br>
• 188,000+ ECG beat samples<br>
• 187 time-steps per beat @ 360 Hz (MIT-BIH)<br>
• Labels: 0=Normal, 1=Supraventricular,<br>
&nbsp;&nbsp;2=Ventricular, 3=Fusion, 4=Unknown<br>
• CVD mapping: 0→No CVD, 1/2/3→CVD<br>
• Files: <code>mitbih_train.csv</code>, <code>mitbih_test.csv</code>
</small></div>""", unsafe_allow_html=True)

    # Architecture diagram
    st.subheader("⚙️ Framework Architecture (Section 3.2)")
    stages = [
        ("📥 Data Acquisition", "#1565C0",
         "EHR: Kaggle CVD Dataset\nECG: MIT-BIH Heartbeat\nSection 3.3"),
        ("⚙️ Preprocessing", "#1976D2",
         "MICE Imputation\nBMI + rolling features\nStandardScaler\nSection 3.4"),
        ("⚖️ SMOTE-ENN", "#1E88E5",
         "Class balancing\nSynthetic minority\nNoise removal\nSection 3.4.4"),
        ("🤖 Tabular Branch", "#2196F3",
         "XGBoost\nCatBoost\nANN\nEHR + ECG stats"),
        ("📡 Signal Branch", "#EC4899",
         "1D-CNN\nRaw ECG beats\n187 time-steps\nSection 3.5.2"),
        ("🔀 Fusion + XAI", "#A855F7",
         "Feature fusion\nSHAP Force Plots\nCDSS output\nSection 3.5.3"),
    ]
    cols = st.columns(6)
    for col, (t, c, d) in zip(cols, stages):
        with col:
            st.markdown(
                f"<div style='background:{c}18;border:1px solid {c}55;"
                f"border-radius:10px;padding:12px;text-align:center;min-height:140px'>"
                f"<b style='color:{c};font-size:.82rem'>{t}</b><br>"
                f"<small style='color:#8897b5;white-space:pre-line'>{d}</small></div>",
                unsafe_allow_html=True,
            )

    # KPIs
    st.markdown("---")
    k = st.columns(5)
    for col, (v, l, c) in zip(k, [
        ("70,000", "EHR Records",        "#3B82F6"),
        ("188k+",  "ECG Beat Samples",   "#EC4899"),
        ("4",      "ML/DL Architectures","#F97316"),
        ("6",      "Evaluation Metrics", "#22C55E"),
        ("SHAP",   "Explainability (XAI)","#A855F7"),
    ]):
        with col:
            st.markdown(
                f"<div class='card' style='text-align:center'>"
                f"<div style='font-size:1.6rem;font-weight:500;color:{c}'>{v}</div>"
                f"<div style='font-size:.72rem;color:#9aaac5;margin-top:4px'>{l}</div></div>",
                unsafe_allow_html=True,
            )

    st.info("👈 Start with **📥 Data Setup** to place the Kaggle datasets, then proceed to **Train Models**.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 – Data Setup
# ══════════════════════════════════════════════════════════════════════════════
def page_data_setup():
    st.title("📥 Dataset Setup")
    st.markdown("Place both Kaggle datasets in the `data/` folder, then click **Load Datasets** below.")
    st.markdown("---")

    # Download instructions box
    st.subheader("Step 1 — Download from Kaggle")
    st.code("""
# Dataset 1 – EHR
# URL: https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
# Save as: data/cardio_train.csv

# Dataset 2 – ECG (MIT-BIH Heartbeat)
# URL: https://www.kaggle.com/datasets/shayanfazeli/heartbeat
# Save as: data/mitbih_train.csv  AND  data/mitbih_test.csv

# ── OR via Kaggle CLI ────────────────────────────────────────
kaggle datasets download -d sulianova/cardiovascular-disease-dataset -p data --unzip
kaggle datasets download -d shayanfazeli/heartbeat -p data --unzip
""", language="bash")

    # Check file status
    st.subheader("Step 2 — File Status")
    files = {
        "data/cardio_train.csv":  "EHR  (Cardiovascular Disease Dataset)",
        "data/mitbih_train.csv":  "ECG  (MIT-BIH train)",
        "data/mitbih_test.csv":   "ECG  (MIT-BIH test)",
    }
    all_present = True
    for path, label in files.items():
        exists = os.path.exists(path)
        if not exists:
            all_present = False
        icon = "✅" if exists else "❌"
        size = f"  ({os.path.getsize(path)/1e6:.1f} MB)" if exists else ""
        st.markdown(f"{icon} `{path}` — {label}{size}")

    if not all_present:
        st.warning("One or more dataset files are missing. Please download and place them as shown above.")

    st.markdown("---")
    st.subheader("Step 3 — Load & Fuse Datasets")

    c1, c2 = st.columns(2)
    with c1:
        n_ehr = st.slider("EHR records to use",   5000, 70000, 50000, 5000)
        n_ecg = st.slider("ECG beats to use",     5000, 50000, 30000, 5000)
        use_cache = st.checkbox("Use cache if available", value=True)

    with c2:
        st.markdown("**Feature fusion strategy (Section 3.3.1):**")
        st.markdown("""
Combined feature vector per sample:
- **12 EHR features** (age, gender, height, weight, BMI, AP_hi, AP_lo, cholesterol, glucose, smoke, alco, active)
- **7 ECG statistics** (mean, std, min, max, range, RMS, energy) extracted from each MIT-BIH beat
- **Total tabular vector: 19 features** → feeds XGBoost, CatBoost, ANN
- **Raw 187-point ECG signal** → feeds 1D-CNN separately
""")

    load_btn = st.button("📦 Load & Fuse Datasets", use_container_width=True)

    if load_btn:
        if not all_present:
            st.error("Cannot load — files missing. See instructions above.")
            return

        log  = st.empty()
        pbar = st.progress(0, "Starting…")
        logs = []

        def progress_fn(msg):
            logs.append(f"  ✓ {msg}")
            log.code("\n".join(logs[-10:]), language="text")

        try:
            with st.spinner(""):
                dataset = build_multimodal_dataset(
                    n_ehr=n_ehr, n_ecg=n_ecg,
                    use_cache=use_cache,
                    progress_fn=progress_fn,
                )
            pbar.progress(100, "Complete ✅")
            st.session_state["dataset"]    = dataset
            st.session_state["data_ready"] = True

            st.success(
                f"✅ Dataset loaded: {len(dataset['y']):,} records | "
                f"CVD+ = {dataset['label_dist']['cvd_positive']:,} | "
                f"CVD− = {dataset['label_dist']['cvd_negative']:,}"
            )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Records", f"{len(dataset['y']):,}")
            c2.metric("CVD Positive",  f"{dataset['label_dist']['cvd_positive']:,}")
            c3.metric("CVD Negative",  f"{dataset['label_dist']['cvd_negative']:,}")
            c4.metric("Feature Dim",   dataset["X_tabular"].shape[1])

            st.subheader("EHR Preview (first 10 records)")
            prev = dataset["ehr_df"][EHR_FEATURES].head(10).copy()
            prev.insert(0, "CVD", ["CVD" if dataset["y"][i]==1 else "NORM"
                                    for i in range(10)])
            st.dataframe(
                prev.style.map(
                    lambda v: "color:#EF5350;font-weight:bold" if v=="CVD"
                              else "color:#22C55E",
                    subset=["CVD"],
                ),
                use_container_width=True,
            )
        except Exception as e:
            pbar.progress(0, "Failed")
            st.error(f"❌ Load failed: {e}")

    elif st.session_state.get("data_ready"):
        st.success("✅ Datasets already loaded in session.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 – Train Models
# ══════════════════════════════════════════════════════════════════════════════
def page_train():
    st.title("🔬 Model Training Pipeline")
    st.markdown("Sections 3.4 (preprocessing) + 3.5 (model implementation) + 3.6 (evaluation)")
    st.markdown("---")

    if not st.session_state.get("data_ready"):
        st.warning("⚠️ Load datasets first from **📥 Data Setup**.")
        return

    dataset = st.session_state["dataset"]
    c1, c2  = st.columns([2, 1])

    with c1:
        st.subheader("Pipeline Steps")
        st.markdown("""
| Step | Method | Section |
|------|--------|---------|
| Feature engineering | BMI derivation, 1st-order diff, rolling mean/std | 3.4.2 |
| Missing data | MICE – Multivariate Imputation by Chained Equations | 3.4.1 |
| Scaling | StandardScaler Z-score (fit on train) | 3.4.3 |
| Class balancing | SMOTE-ENN (train split only) | 3.4.4 |
| ECG preprocessing | Bandpass filter + per-sample normalisation | 3.4.5 |
| Split | 80/10/10 stratified train/val/test | 3.6 |
""")

        st.markdown("**Models to train:**")
        mc = st.columns(4)
        flags = {}
        for col, (name, color) in zip(mc, MODEL_COLORS.items()):
            with col:
                flags[name] = st.checkbox(name, value=True,
                    help="Tabular branch" if name != "1D-CNN" else "Signal branch (raw ECG)")

    with c2:
        st.subheader("Dataset Summary")
        st.metric("Total Records",  f"{len(dataset['y']):,}")
        st.metric("Tabular Dim",    dataset["X_tabular"].shape[1])
        st.metric("ECG Signal Len", dataset["X_ecg_raw"].shape[1])
        st.metric("CVD Positive",   dataset["label_dist"]["cvd_positive"])
        st.metric("CVD Negative",   dataset["label_dist"]["cvd_negative"])

    st.markdown("---")
    run_btn = st.button("🚀 Run Training Pipeline", use_container_width=True)

    if run_btn:
        with st.status("⚙️ Preprocessing (Section 3.4)…", expanded=True) as s:
            st.write("Applying feature engineering → MICE → StandardScaler → SMOTE-ENN…")
            prep = MultimodalPreprocessor()
            splits = prep.fit_transform(
                dataset["X_tabular"],
                dataset["y"],
                dataset["X_ecg_raw"],
            )
            cb = splits["class_balance"]
            st.write(
                f"✅ Train: {len(splits['X_train']):,}  "
                f"Val: {len(splits['X_val']):,}  "
                f"Test: {len(splits['X_test']):,}"
            )
            st.write(
                f"✅ SMOTE-ENN: "
                f"Before [{cb['before']['majority']:,} / {cb['before']['minority']:,}]  →  "
                f"After [{cb['after']['class_0']:,} / {cb['after']['class_1']:,}]"
            )
            s.update(label="Preprocessing complete ✅", state="complete")

        input_dim = splits["input_dim"]
        sig_len   = splits["cnn_sig_len"]
        suite     = ModelSuite(input_dim=input_dim, sig_len=sig_len)

        for name in MODEL_COLORS:
            if not flags.get(name, True):
                continue
            with st.status(f"🤖 Training {name}…", expanded=False) as s:
                if name == "1D-CNN":
                    suite.models[name].fit(
                        splits["X_cnn_train"], splits["y_cnn_train"],
                        splits["X_cnn_val"],   splits["y_cnn_val"],
                    )
                else:
                    suite.models[name].fit(
                        splits["X_train"], splits["y_train"],
                        splits["X_val"],   splits["y_val"],
                    )
                t = suite.models[name].training_time
                s.update(label=f"✅ {name} trained in {t}s", state="complete")

        with st.status("📏 Computing evaluation metrics (Section 3.6)…", expanded=False) as s:
            metrics_df = compute_all_metrics(suite, splits)
            s.update(label="Evaluation complete ✅", state="complete")

        st.session_state.update({
            "suite":      suite,
            "splits":     splits,
            "metrics_df": metrics_df,
            "prep":       prep,
            "feature_names": dataset["feature_names"],
            "ecg_raw":    dataset["X_ecg_raw"],
            "ecg_y":      dataset["y"],
            "trained":    True,
        })

        st.markdown("---")
        st.subheader("Results")
        mc = ["Accuracy","Sensitivity","Precision","F1-Score","AUC-ROC","Log-Loss"]
        st.dataframe(
            metrics_df[mc].style
                .format({c: "{:.2f}%" for c in mc if c != "Log-Loss"})
                .format({"Log-Loss": "{:.4f}"})
                .highlight_max(subset=mc[:-1], color="#1a3a1a")
                .highlight_min(subset=["Log-Loss"], color="#1a3a1a"),
            use_container_width=True,
        )
        st.pyplot(plot_roc_curves(suite, splits), use_container_width=True)
        st.success("✅ Training complete.")

    elif st.session_state.get("trained"):
        st.info("ℹ️ Models already trained.")
        st.dataframe(st.session_state["metrics_df"])


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 – ECG Signal Viewer  (Section 3.3.1 – MIT-BIH)
# ══════════════════════════════════════════════════════════════════════════════
def page_ecg_viewer():
    st.title("📡 ECG Signal Viewer")
    st.markdown(
        "Real ECG beat waveforms from the **MIT-BIH Arrhythmia Dataset** "
        "(Kaggle / shayanfazeli · 187 time-steps · 360 Hz · pre-processed 1D signals)"
    )
    st.markdown("---")

    if not st.session_state.get("data_ready"):
        st.warning("⚠️ Load datasets first from **📥 Data Setup**.")
        return

    ecg_raw = st.session_state["ecg_raw"]    # (n, 187)
    y_all   = st.session_state["ecg_y"]      # (n,)
    n_total = len(y_all)

    c1, c2, c3 = st.columns(3)
    with c1:
        filter_cls = st.radio("Filter", ["All", "CVD (Positive)", "Normal (Negative)"])
    with c2:
        show_stats = st.checkbox("Show signal statistics", value=True)

    indices = (
        [i for i, l in enumerate(y_all) if l == 1] if filter_cls == "CVD (Positive)" else
        [i for i, l in enumerate(y_all) if l == 0] if filter_cls == "Normal (Negative)" else
        list(range(n_total))
    )

    if not indices:
        st.error("No records match filter.")
        return

    with c3:
        idx = st.slider("Record index", 0, len(indices)-1, 0)

    sel    = indices[idx]
    signal = ecg_raw[sel]
    label  = "CVD" if y_all[sel] == 1 else "Normal"

    # Stats
    if show_stats:
        st.subheader("Signal Statistics")
        sc = st.columns(7)
        stats_vals = [
            ("Mean",   float(np.mean(signal))),
            ("Std",    float(np.std(signal))),
            ("Min",    float(np.min(signal))),
            ("Max",    float(np.max(signal))),
            ("Range",  float(np.max(signal)-np.min(signal))),
            ("RMS",    float(np.sqrt(np.mean(signal**2)))),
            ("Energy", float(np.sum(signal**2))),
        ]
        for col, (nm, val) in zip(sc, stats_vals):
            with col:
                st.markdown(
                    f"<div style='background:#1a1d27;border-radius:8px;"
                    f"padding:10px;text-align:center'>"
                    f"<div style='color:#3B82F6;font-size:.8rem;font-weight:600'>{nm}</div>"
                    f"<div style='font-size:.85rem;color:#e0e0e0;margin-top:4px'>{val:.3f}</div></div>",
                    unsafe_allow_html=True,
                )

    # ECG plot
    lc = "#EF5350" if label == "CVD" else "#22C55E"
    st.subheader(f"MIT-BIH ECG Beat  ·  Record {sel}  ·  Label: {label}")
    fig = plot_ecg_signal(signal, label=label)
    st.pyplot(fig, use_container_width=True)

    # Annotation
    t    = np.arange(187)
    fig2, axes = plt.subplots(1, 2, figsize=(13, 2.5))
    fig2.patch.set_facecolor("#0e1117")
    for ax in axes:
        ax.set_facecolor("#1a1d27")
        ax.tick_params(colors="#e0e0e0")
        ax.spines[["top","right","bottom","left"]].set_color("#2e3147")
        ax.grid(color="#2e3147", lw=0.4, alpha=0.5)

    axes[0].plot(t, signal, color=lc, lw=1.0)
    axes[0].set_title("Raw normalised beat", color="#e0e0e0", fontsize=10)
    axes[0].set_xlabel("Sample", color="#e0e0e0", fontsize=9)
    axes[0].set_ylabel("Amplitude", color="#e0e0e0", fontsize=9)

    # Frequency spectrum
    fft  = np.abs(np.fft.rfft(signal))
    freq = np.fft.rfftfreq(len(signal), d=1/360.0)
    axes[1].plot(freq[:50], fft[:50], color="#A855F7", lw=1.0)
    axes[1].set_title("Frequency spectrum (0–50 Hz)", color="#e0e0e0", fontsize=10)
    axes[1].set_xlabel("Frequency (Hz)", color="#e0e0e0", fontsize=9)
    axes[1].set_ylabel("|FFT|", color="#e0e0e0", fontsize=9)

    fig2.tight_layout()
    st.pyplot(fig2, use_container_width=True)

    st.caption(
        "Data: MIT-BIH Arrhythmia Dataset · Kaggle/shayanfazeli · "
        "[kaggle.com/datasets/shayanfazeli/heartbeat](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)"
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 – Risk Assessment  (Section 3.7.2 – 3 functional segments)
# ══════════════════════════════════════════════════════════════════════════════
def page_assessment():
    st.title("🩺 Patient Risk Assessment")
    st.markdown(
        "Section 3.7.2 — **Clinician-First GUI**: Patient Data Input → "
        "Model Prediction → Risk Visualization + SHAP Force Plot"
    )
    st.markdown("---")

    if not st.session_state.get("trained"):
        st.warning("⚠️ Train models first from **🔬 Train Models**.")
        return

    suite  = st.session_state["suite"]
    prep   = st.session_state["prep"]
    feats  = st.session_state["feature_names"]

    # ── SEGMENT 1: Patient Data Input Panel (Section 3.7.2) ───────────────────
    st.subheader("① Patient Data Input Panel")
    st.markdown("<small style='color:#6b7a99'>Section 3.7.2 – Critical Clinical Biomarkers (EHR Dataset features)</small>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Demographics & Physical**")
        age     = st.slider("Age (years)", 18, 80, 50)
        gender  = st.selectbox("Gender", [1, 2],
                                format_func=lambda x: "Female (1)" if x==1 else "Male (2)")
        height  = st.slider("Height (cm)", 140, 210, 167)
        weight  = st.slider("Weight (kg)", 40, 180, 75)
        bmi     = round(weight / (height/100)**2, 1)
        bmi_col = "#EF5350" if bmi>=30 else "#F97316" if bmi>=25 else "#22C55E"
        st.markdown(
            f"<div class='card' style='text-align:center;padding:10px'>"
            f"<div style='color:{bmi_col};font-size:1.5rem;font-weight:500'>{bmi}</div>"
            f"<div style='font-size:.72rem;color:#9aaac5'>Derived BMI (Section 3.4.2)</div></div>",
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown("**Cardiovascular Measurements**")
        ap_hi = st.slider("Systolic BP (mmHg)", 80, 240, 125)
        ap_lo = st.slider("Diastolic BP (mmHg)", 50, 150, 82)

        bp_class = (
            "🔴 High Stage 2 (≥140)"    if ap_hi >= 140 else
            "🟠 High Stage 1 (130-139)" if ap_hi >= 130 else
            "🟡 Elevated (120-129)"     if ap_hi >= 120 else
            "🟢 Normal (<120)"
        )
        st.info(f"BP Classification: {bp_class}")

        chol = st.selectbox("Cholesterol", [1,2,3],
            format_func=lambda x: {1:"1–Normal",2:"2–Above Normal",3:"3–Well Above"}[x])
        gluc = st.selectbox("Glucose", [1,2,3],
            format_func=lambda x: {1:"1–Normal",2:"2–Above Normal",3:"3–Well Above"}[x])

    with c3:
        st.markdown("**Lifestyle Factors**")
        smoke  = int(st.checkbox("🚬 Smoker"))
        alco   = int(st.checkbox("🍺 Alcohol Consumer"))
        active = int(st.checkbox("🏃 Physically Active", value=True))
        st.markdown("**ECG Data Source**")
        ecg_from_dataset = st.checkbox("Use ECG beat from dataset", value=True)
        ecg_idx = 0
        if ecg_from_dataset and st.session_state.get("data_ready"):
            ecg_raw = st.session_state["ecg_raw"]
            ecg_y   = st.session_state["ecg_y"]
            ecg_idx = st.slider("ECG sample index", 0, len(ecg_y)-1, 0)

    st.markdown("---")

    # ── SEGMENT 2: Model Selection & Prediction Engine (Section 3.7.2) ────────
    st.subheader("② Model Selection & Prediction Engine")
    analyse = st.button("🔍 Analyse Patient Risk → All 4 Models + Ensemble",
                         use_container_width=True)

    if analyse:
        # Build EHR feature vector
        ehr_vec = np.array([age, gender, height, weight,
                             ap_hi, ap_lo, chol, gluc,
                             smoke, alco, active, bmi],
                            dtype=np.float32)

        # ECG stats from selected signal
        if ecg_from_dataset and st.session_state.get("data_ready"):
            ecg_signal = st.session_state["ecg_raw"][ecg_idx]
            from src.data_loader import _extract_ecg_stats
            ecg_stats  = _extract_ecg_stats(ecg_signal)
        else:
            ecg_signal  = np.zeros(187, dtype=np.float32)
            ecg_stats   = np.zeros(7, dtype=np.float32)

        feat_vec = np.concatenate([ehr_vec, ecg_stats])   # (19,)
        X_proc   = prep.transform_single(feat_vec)        # scaled + engineered

        # CNN input
        m, s = ecg_signal.mean(), ecg_signal.std()
        if s < 1e-8: s = 1.0
        X_cnn = ((ecg_signal - m) / s).reshape(1, 187, 1)

        # Run all models
        preds, probas = {}, {}
        for name, model in suite.models.items():
            inp = X_cnn if name == "1D-CNN" else X_proc
            preds[name]  = int(model.predict(inp)[0])
            probas[name] = float(model.predict_proba(inp)[0, 1])

        ens_prob = float(np.mean(list(probas.values())))
        ens_pred = int(ens_prob >= 0.5)

        # Model cards
        mc = st.columns(5)
        for col, (name, color) in zip(mc[:4], MODEL_COLORS.items()):
            prob = probas[name]; pred = preds[name]
            lc   = "#EF5350" if pred==1 else "#22C55E"
            with col:
                st.markdown(
                    f"<div class='card' style='border-top:3px solid {color};text-align:center'>"
                    f"<div style='color:{color};font-size:.8rem;font-weight:600'>{name}</div>"
                    f"<div style='font-size:1.6rem;font-weight:500;color:{lc}'>{prob*100:.1f}%</div>"
                    f"<div style='font-size:.72rem;color:{lc}'>{'HIGH RISK' if pred else 'LOW RISK'}</div></div>",
                    unsafe_allow_html=True,
                )
        with mc[4]:
            ec = "#EF5350" if ens_pred else "#22C55E"
            st.markdown(
                f"<div class='card' style='border-top:3px solid #A855F7;text-align:center'>"
                f"<div style='color:#A855F7;font-size:.8rem;font-weight:600'>⚡ Ensemble</div>"
                f"<div style='font-size:1.6rem;font-weight:500;color:{ec}'>{ens_prob*100:.1f}%</div>"
                f"<div style='font-size:.72rem;color:{ec}'>{'HIGH RISK' if ens_pred else 'LOW RISK'}</div></div>",
                unsafe_allow_html=True,
            )

        # ── SEGMENT 3: Risk Visualisation & Explanation Layer (Section 3.7.2) ──
        st.markdown("---")
        st.subheader("③ Risk Visualization & Explanation Layer")

        cg, cr = st.columns(2)

        with cg:
            bar_color = "#EF5350" if ens_prob>0.6 else "#F97316" if ens_prob>0.4 else "#22C55E"
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=ens_prob*100,
                title={"text": "Ensemble CVD Risk (%)",
                       "font": {"color": "#e0e0e0", "size": 14}},
                gauge={
                    "axis": {"range":[0,100], "tickcolor":"#e0e0e0"},
                    "bar":  {"color": bar_color},
                    "bgcolor": "#1a1d27",
                    "steps":[
                        {"range":[0,40],  "color":"#1b3a1f"},
                        {"range":[40,60], "color":"#3a2c0f"},
                        {"range":[60,100],"color":"#3a1010"},
                    ],
                    "threshold":{"line":{"color":"white","width":3},
                                 "thickness":.8,"value":50},
                },
                number={"suffix":"%","font":{"color":"#e0e0e0","size":26}},
            ))
            fig_g.update_layout(paper_bgcolor="#0e1117", height=270,
                                font=dict(color="#e0e0e0"))
            st.plotly_chart(fig_g, use_container_width=True)

        with cr:
            st.markdown("**Risk Level**")
            if ens_prob >= 0.65:
                st.error("🔴 **High CVD Risk** — Urgent cardiology referral recommended")
            elif ens_prob >= 0.45:
                st.warning("🟡 **Moderate CVD Risk** — Follow-up ECG + lipid panel advised")
            else:
                st.success("🟢 **Low CVD Risk** — Annual preventive monitoring")

            st.markdown("**Clinical Indicators:**")
            recs = []
            if ap_hi >= 140: recs.append("🔴 Hypertension (SBP ≥ 140 mmHg)")
            if chol >= 2:    recs.append("🟠 Elevated cholesterol")
            if bmi >= 30:    recs.append("🟠 Obesity (BMI ≥ 30)")
            if smoke:        recs.append("🔴 Smoker — cessation recommended")
            if gluc >= 2:    recs.append("🟡 Elevated glucose — diabetes screen")
            if not active:   recs.append("🟡 Physically inactive — exercise prescription")
            if not recs:     recs.append("✅ No major risk indicators detected")
            for r in recs:
                st.markdown(r)

        # ECG used for 1D-CNN
        if ecg_from_dataset:
            st.markdown("---")
            st.subheader("ECG Beat used by 1D-CNN")
            ecg_lbl = "CVD" if st.session_state["ecg_y"][ecg_idx]==1 else "Normal"
            st.pyplot(plot_ecg_signal(ecg_signal, ecg_lbl), use_container_width=True)

        # SHAP Force Plot (Section 3.7.2 – Explanation Layer)
        st.markdown("---")
        st.subheader("SHAP Force Plot (Section 3.7.2)")
        shap_mdl = st.selectbox("Select model for SHAP explanation",
                                 ["XGBoost","CatBoost","ANN"],
                                 key="shap_mdl")
        if st.button("Generate SHAP Force Plot"):
            with st.spinner("Computing SHAP values…"):
                try:
                    bg_X = st.session_state["splits"]["X_train"][:300]
                    exp  = SHAPExplainer(suite.models[shap_mdl], shap_mdl,
                                          bg_X, feats)
                    st.pyplot(exp.local_waterfall_fig(X_proc),
                              use_container_width=True)
                    st.caption(
                        "🔴 Red bars = features increasing CVD risk  ·  "
                        "🔵 Blue bars = features decreasing CVD risk  ·  "
                        "Bar length ∝ feature contribution magnitude"
                    )
                except Exception as e:
                    st.warning(f"SHAP failed: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6 – Model Comparison
# ══════════════════════════════════════════════════════════════════════════════
def page_comparison():
    st.title("📊 Model Performance Comparison")
    st.markdown("Section 3.6 — Evaluation on 20% held-out test set")
    st.markdown("---")

    if not st.session_state.get("trained"):
        st.warning("⚠️ Train models first.")
        return

    suite      = st.session_state["suite"]
    splits     = st.session_state["splits"]
    metrics_df = st.session_state["metrics_df"]
    feats      = st.session_state["feature_names"]

    mc = ["Accuracy","Sensitivity","Precision","F1-Score","AUC-ROC","Log-Loss"]
    st.dataframe(
        metrics_df[mc].style
            .format({c: "{:.2f}%" for c in mc if c != "Log-Loss"})
            .format({"Log-Loss": "{:.4f}"})
            .highlight_max(subset=mc[:-1], color="#1a3a1a")
            .highlight_min(subset=["Log-Loss"], color="#1a3a1a"),
        use_container_width=True,
    )

    t1, t2, t3, t4 = st.tabs([
        "📈 ROC Curves", "🎯 Radar Chart",
        "🔲 Confusion Matrices", "📊 Bar Charts",
    ])

    with t1:
        st.pyplot(plot_roc_curves(suite, splits, (9, 5)), use_container_width=True)
    with t2:
        st.pyplot(plot_radar(metrics_df, (8, 6)), use_container_width=True)
    with t3:
        cc = st.columns(4)
        Xte = splits["X_test"]; yte = splits["y_test"]
        Xce = splits.get("X_cnn_test"); yce = splits.get("y_cnn_test", yte)
        for col, (name, model) in zip(cc, suite.models.items()):
            Xi = Xce if (name=="1D-CNN" and Xce is not None) else Xte
            yi = yce if (name=="1D-CNN" and Xce is not None) else yte
            with col:
                st.pyplot(plot_confusion_matrix(model, Xi, yi, name, (4,3.5)))
    with t4:
        sel = st.selectbox("Metric", ["AUC-ROC","Accuracy","Sensitivity","F1-Score","Precision"])
        st.pyplot(plot_metrics_bar(metrics_df, sel, (8,4)), use_container_width=True)

    st.markdown("---")
    st.subheader("🔍 Global SHAP Feature Importance")
    shap_sel = st.selectbox("Model", ["XGBoost","CatBoost"], key="gs2")
    if st.button("Compute Global SHAP"):
        with st.spinner("Computing SHAP on 500 samples…"):
            try:
                bg   = splits["X_train"][:300]
                exp  = SHAPExplainer(suite.models[shap_sel], shap_sel, bg, feats)
                fig  = exp.global_importance_fig(splits["X_test"][:500], top_n=19)
                st.pyplot(fig, use_container_width=True)
            except Exception as e:
                st.error(str(e))

    st.markdown("---")
    st.subheader("Classification Report")
    cr_sel = st.selectbox("Model", list(suite.models.keys()), key="cr2")
    Xi = splits.get("X_cnn_test") if cr_sel=="1D-CNN" else splits["X_test"]
    yi = splits.get("y_cnn_test", splits["y_test"]) if cr_sel=="1D-CNN" else splits["y_test"]
    st.code(get_report(suite.models[cr_sel], Xi, yi), language="text")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 7 – Methodology Reference
# ══════════════════════════════════════════════════════════════════════════════
def page_methodology():
    st.title("📐 Methodology Reference")
    st.markdown("Chapter 3 equations and design decisions from the research report")
    st.markdown("---")

    st.subheader("3.4.1 MICE Imputation")
    st.markdown("For variable *X_j* with missing values:")
    st.latex(r"X_j = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \ldots + \beta_p X_p + \epsilon")

    st.subheader("3.4.2 Feature Engineering – BMI Derivation")
    st.latex(r"\text{BMI} = \frac{\text{weight (kg)}}{\text{height (m)}^2}")
    st.markdown("Additional temporal features (first-order difference + rolling stats):")
    st.latex(r"\Delta x_t = x_t - x_{t-1}")

    st.subheader("3.4.3 StandardScaler (Z-score)")
    st.latex(r"z = \frac{x - \mu}{\sigma}")

    st.subheader("3.4.4 SMOTE-ENN")
    st.markdown("SMOTE synthetic sample generation:")
    st.latex(r"x_{\text{new}} = x_i + \text{rand}(0,1) \times (x_{nn} - x_i)")

    st.subheader("3.5.1 XGBoost Objective")
    st.latex(r"\text{Obj} = \sum_{i=1}^{n} l(y_i, \hat{y}_i) + \sum_{k=1}^{K} \Omega(f_k), \quad \Omega(f_k) = \gamma T + \lambda \|w\|^2")

    st.subheader("3.5.2 ANN – Forward Propagation")
    st.latex(r"z_j = \sum_{i=1}^{n} w_{ji} x_i + b_j, \quad h_j = \phi(z_j) = \text{ReLU}(z_j)")
    st.latex(r"\hat{y} = \sigma(z) = \frac{1}{1+e^{-z}}")

    st.subheader("3.5.2 1D-CNN – Convolution + MaxPool")
    st.latex(r"(x * k)_t = \sum_{i=1}^{m} x_{t+i-1} \cdot k_i")
    st.latex(r"p_t = \max_{i \in \text{window}} x_i")

    st.subheader("3.5.4 Binary Cross-Entropy Loss")
    st.latex(r"\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i) + (1-y_i) \log(1-\hat{y}_i) \right]")

    st.subheader("3.6 Evaluation Metrics")
    m_cols = st.columns(3)
    for i, (name, formula) in enumerate([
        ("Accuracy",    r"\frac{TP+TN}{TP+TN+FP+FN}"),
        ("Sensitivity", r"\frac{TP}{TP+FN}"),
        ("Precision",   r"\frac{TP}{TP+FP}"),
        ("F1-Score",    r"2 \cdot \frac{P \cdot R}{P+R}"),
        ("AUC-ROC",     r"\int_0^1 \text{TPR}\, d(\text{FPR})"),
        ("Log-Loss",    r"-\frac{1}{N}\sum[y\log\hat{y}+(1{-}y)\log(1{-}\hat{y})]"),
    ]):
        with m_cols[i % 3]:
            st.markdown(f"**{name}**")
            st.latex(formula)

    st.subheader("3.6.3 Hyperparameter Grid Search")
    st.markdown("""
| Hyperparameter | Values Tried | Optimal |
|---------------|-------------|---------|
| Learning rate | 0.001 · 0.0005 · 0.0001 | 0.001 (tabular) · 0.0005 (CNN) |
| Batch size | 32 · 64 · 128 | 64 |
| Units/filters | 64 · 128 · 256 | [256,128,64,32] (ANN) · [32,64,128,256] (CNN) |
| Dropout rate | 0.1 · 0.2 · 0.3 | 0.3 |
| Early stopping | patience = 10 epochs | — |
""")


# ══════════════════════════════════════════════════════════════════════════════
# Router
# ══════════════════════════════════════════════════════════════════════════════
if   page == "🏠 Overview":           page_overview()
elif page == "📥 Data Setup":         page_data_setup()
elif page == "🔬 Train Models":       page_train()
elif page == "📡 ECG Signal Viewer":  page_ecg_viewer()
elif page == "🩺 Risk Assessment":    page_assessment()
elif page == "📊 Model Comparison":   page_comparison()
elif page == "📐 Methodology":        page_methodology()
