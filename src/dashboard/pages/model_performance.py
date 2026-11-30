"""
Model Performance page for the NIDS dashboard (Task 11.1).

Reads shared session state (data_source) established by app.py.
The Model Performance page does not depend on the data-source selection —
it always reads from models/ and reports/ on disk.

All data-loading and computation logic lives in
src.dashboard.utils.model_utils so it can be unit-tested independently.
This module contains only Streamlit rendering calls.

Requirements covered: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6
"""

import streamlit as st

from src.dashboard.utils.model_utils import (
    MSG_NO_MODELS,
    MSG_MODEL_MISSING,
    MSG_REPORT_MISSING,
    MSG_ARTEFACT_ERROR,
    discover_models,
    read_classification_report,
    read_confusion_matrix_png,
    read_confusion_matrix_npy,
    build_confusion_heatmap_from_array,
    extract_summary_metrics,
    build_per_class_table,
)

st.header("Model Performance")

# ---------------------------------------------------------------------------
# Step 1: Discover trained models (Requirement 7.1)
# ---------------------------------------------------------------------------
@st.cache_data
def _cached_discover_models():
    return discover_models()

algorithms = _cached_discover_models()

if not algorithms:
    st.info(MSG_NO_MODELS)
    st.stop()

# ---------------------------------------------------------------------------
# Step 2: Algorithm selector
# ---------------------------------------------------------------------------
algorithm = st.selectbox(
    "Select algorithm",
    options=algorithms,
    key="selected_algorithm",
)

st.divider()

# ---------------------------------------------------------------------------
# Step 3: Classification report metrics (Requirement 7.2 / 7.5)
# ---------------------------------------------------------------------------
@st.cache_data
def _cached_read_report(algo):
    return read_classification_report(algo)

report_text, report_error = _cached_read_report(algorithm)

if report_error:
    st.error(report_error)
    # Do not stop — still attempt to show the confusion matrix if artefacts
    # exist, but skip the metrics and table sections.
    report_text = None

if report_text:
    metrics = extract_summary_metrics(report_text)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy",         f"{metrics['accuracy']:.2f}")
    col2.metric("Precision (macro)", f"{metrics['precision']:.2f}")
    col3.metric("Recall (macro)",    f"{metrics['recall']:.2f}")
    col4.metric("F1-Score (macro)",  f"{metrics['f1']:.2f}")

# ---------------------------------------------------------------------------
# Step 4: Confusion matrix (Requirement 7.3 / 7.6)
# Interactive Plotly heatmap from saved .npy; PNG fallback if .npy absent.
# ---------------------------------------------------------------------------
# Load class names from the label encoder (sub-KB file, never triggers model load)
import os, joblib
import src.config as _cfg
_enc_path = os.path.join(os.path.abspath(_cfg.MODELS_DIR), "label_encoder.joblib")
_class_names = None
if os.path.exists(_enc_path):
    try:
        _class_names = list(joblib.load(_enc_path).classes_)
    except Exception:
        pass

@st.cache_data
def _cached_read_npy(algo, classes):
    return read_confusion_matrix_npy(algo, classes)

@st.cache_data
def _cached_read_png(algo):
    return read_confusion_matrix_png(algo)

_npy_classes = tuple(_class_names) if _class_names else None
cm_array, cm_classes, npy_error = _cached_read_npy(algorithm, _npy_classes)

if cm_array is not None:
    st.subheader("Confusion Matrix")
    st.plotly_chart(
        build_confusion_heatmap_from_array(cm_array, cm_classes),
        use_container_width=True,
    )
else:
    # Fallback: static PNG (e.g. KNN where .npy has not been generated)
    png_bytes, png_error = _cached_read_png(algorithm)
    if png_error:
        st.error(png_error)
    else:
        st.subheader("Confusion Matrix")
        st.image(png_bytes, use_container_width=True)

# ---------------------------------------------------------------------------
# Step 5: Per-class metrics table (Requirement 7.4)
# ---------------------------------------------------------------------------
if report_text:
    st.subheader("Per-Class Metrics")
    class_df = build_per_class_table(report_text)
    if not class_df.empty:
        st.dataframe(
            class_df,
            use_container_width=True,
            hide_index=True,
            # column_config enables ascending/descending sort on header click
            # (Streamlit st.dataframe supports this natively)
        )
    else:
        st.warning("Could not parse per-class metrics from the classification report.")