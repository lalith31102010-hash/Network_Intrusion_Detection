"""
Traffic Overview page for the NIDS dashboard (Task 10.1).

Reads the shared session state written by app.py:
    st.session_state["data_source"]   : "Use Preprocessed Data" | "Upload CSV File"
    st.session_state["uploaded_file"] : UploadedFile | None

All data-loading, validation, and chart-building logic lives in
src.dashboard.utils.traffic_utils so it can be unit-tested independently.
This module contains only Streamlit rendering calls.

Requirements covered: 6.1 (via app.py), 6.2, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8, 6.9
"""

import streamlit as st

from src.dashboard.utils.traffic_utils import (
    MSG_NO_SOURCE,
    MSG_FILES_MISSING,
    MSG_MISALIGNED,
    MSG_BAD_UPLOAD,
    MSG_NO_LABEL,
    load_preprocessed_data,
    load_uploaded_data,
    find_label_column,
    find_timestamp_column,
    compute_traffic_metrics,
    build_class_bar_chart,
    build_timeline_chart,
)

st.header("Traffic Overview")

# ---------------------------------------------------------------------------
# Step 1: Determine data source from shared session state
# ---------------------------------------------------------------------------
data_source = st.session_state.get("data_source", "Use Preprocessed Data")

# Requirement 6.5 — no source selected yet
if not data_source:
    st.info(MSG_NO_SOURCE)
    st.stop()

# ---------------------------------------------------------------------------
# Step 2: Load data according to selected source
# ---------------------------------------------------------------------------
if data_source == "Use Preprocessed Data":
    df, error = load_preprocessed_data()
else:
    # "Upload CSV File"
    uploaded_file = st.session_state.get("uploaded_file", None)
    if uploaded_file is None:
        # Uploader is visible in the sidebar; nothing uploaded yet
        st.info(MSG_NO_SOURCE)
        st.stop()
    df, error = load_uploaded_data(uploaded_file)

# Surface any loading / alignment error and stop (Req 6.6, 6.7, 6.8)
if error is not None:
    st.error(error)
    st.stop()

# df is guaranteed non-None past this point
assert df is not None

# ---------------------------------------------------------------------------
# Step 3: Validate Label column (Requirement 6.9)
# ---------------------------------------------------------------------------
label_col = find_label_column(df)
if label_col is None:
    st.error(MSG_NO_LABEL)
    st.stop()

# ---------------------------------------------------------------------------
# Step 4: Four metric cards (Requirement 6.2)
# ---------------------------------------------------------------------------
metrics = compute_traffic_metrics(df, label_col)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Flows",       f"{metrics['total_flows']:,}")
col2.metric("Distinct Classes",  str(metrics["distinct_classes"]))
col3.metric("Benign Flows",      f"{metrics['benign_count']:,}")
col4.metric("Non-Benign Flows",  f"{metrics['non_benign_count']:,}")

# ---------------------------------------------------------------------------
# Step 5: Flow Count by Attack Class bar chart (Requirement 6.3)
# ---------------------------------------------------------------------------
st.plotly_chart(
    build_class_bar_chart(df, label_col),
    use_container_width=True,
)

# ---------------------------------------------------------------------------
# Step 6: Traffic Volume Over Time line chart (Requirement 6.4)
# Silently omit when Timestamp column is absent or unparseable.
# ---------------------------------------------------------------------------
ts_col = find_timestamp_column(df)
if ts_col is not None:
    fig_timeline = build_timeline_chart(df, ts_col)
    if fig_timeline is not None:
        st.plotly_chart(fig_timeline, use_container_width=True)