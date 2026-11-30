"""
Utility functions for the Traffic Overview dashboard page (Task 10.1).

All functions in this module are pure Python (no Streamlit calls) so they
can be unit-tested independently of a running Streamlit server.

The page module (src/dashboard/pages/traffic_overview.py) calls these
functions and passes their results to Streamlit rendering primitives.
"""

import io
import os
from typing import Optional, Tuple

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import src.config as config


# ---------------------------------------------------------------------------
# Error / informational message strings — exact wording from Requirement 6
# ---------------------------------------------------------------------------
MSG_NO_SOURCE    = "Please select a data source from the sidebar to begin."
MSG_FILES_MISSING = "Preprocessed data not found. Please run the pipeline first."
MSG_MISALIGNED   = "Data files are misaligned. Please re-run the pipeline to regenerate consistent output."
MSG_BAD_UPLOAD   = "Could not read the uploaded file. Please upload a valid CSV."
MSG_NO_LABEL     = "Label column not found in the data."
MSG_ENCODER_MISSING = (
    "Label encoder not found. Please run the pipeline first "
    "(models/label_encoder.joblib is missing or unreadable)."
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_preprocessed_data() -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Load X_processed.csv, y_processed.csv, and metadata.csv from the
    configured processed-data directory and combine them by positional
    row alignment (Requirement 6.8).

    Returns:
        (df, error_message) — if loading succeeds, df is the combined
        DataFrame and error_message is None.  On any failure, df is None
        and error_message is the exact string to display to the user.
    """
    processed_dir = os.path.abspath(config.PROCESSED_DIR)
    x_path    = os.path.join(processed_dir, "X_processed.csv")
    y_path    = os.path.join(processed_dir, "y_processed.csv")
    meta_path = os.path.join(processed_dir, "metadata.csv")

    # Requirement 6.6 — any missing file → error message, no charts
    for path in (x_path, y_path, meta_path):
        if not os.path.exists(path):
            return None, MSG_FILES_MISSING

    try:
        X    = pd.read_csv(x_path)
        y_df = pd.read_csv(y_path)
        meta = pd.read_csv(meta_path)
    except Exception:
        return None, MSG_FILES_MISSING

    # Requirement 6.8 — row-count alignment validation
    if not (len(X) == len(y_df) == len(meta)):
        return None, MSG_MISALIGNED

    # -----------------------------------------------------------------------
    # Decode integer Label column back to class-name strings.
    #
    # y_processed.csv holds integer codes produced by LabelEncoder in
    # Feature_Engineer.engineer_features.  Displaying raw integers would
    # make every metric and chart incorrect (e.g. BENIGN count always 0).
    # We load label_encoder.joblib — written to config.MODELS_DIR by the
    # same pipeline step — to recover the original class names.
    # -----------------------------------------------------------------------
    models_dir   = os.path.abspath(config.MODELS_DIR)
    encoder_path = os.path.join(models_dir, "label_encoder.joblib")

    if not os.path.exists(encoder_path):
        return None, MSG_ENCODER_MISSING

    try:
        le = joblib.load(encoder_path)
        # y_df is a single-column DataFrame; squeeze to a Series of integers
        y_int = y_df.squeeze().astype(int)
        y_labels = pd.Series(
            le.inverse_transform(y_int.to_numpy()),
            name=config.LABEL_COLUMN,
        )
    except Exception:
        return None, MSG_ENCODER_MISSING

    # Combine by positional alignment (index-based join).
    # Use the decoded label series instead of the raw integer y_df.
    combined = pd.concat(
        [X.reset_index(drop=True),
         y_labels.reset_index(drop=True),
         meta.reset_index(drop=True)],
        axis=1,
    )
    return combined, None


def load_uploaded_data(uploaded_file) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Parse a Streamlit UploadedFile object as CSV (Requirement 6.7).

    Parameters:
        uploaded_file: A Streamlit UploadedFile, or None if nothing has been
                       uploaded yet.

    Returns:
        (df, error_message) — df is the parsed DataFrame on success, None on
        failure; error_message is the exact string to display on failure.
    """
    if uploaded_file is None:
        return None, None   # nothing uploaded yet — not an error

    try:
        df = pd.read_csv(uploaded_file)
        return df, None
    except Exception:
        return None, MSG_BAD_UPLOAD


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def find_label_column(df: pd.DataFrame) -> Optional[str]:
    """
    Return the name of the Label column in *df*, or None if absent.

    Matching is performed by stripping whitespace and comparing to "Label"
    (Requirement 6.9).

    Parameters:
        df (pd.DataFrame): The combined display DataFrame.

    Returns:
        str | None: The exact column name, or None.
    """
    for col in df.columns:
        if col.strip() == config.LABEL_COLUMN:
            return col
    return None


def find_timestamp_column(df: pd.DataFrame) -> Optional[str]:
    """
    Return the name of a Timestamp column in *df*, or None if absent.

    Matching is case-insensitive after stripping whitespace
    (Requirement 6.4).

    Parameters:
        df (pd.DataFrame): The combined display DataFrame.

    Returns:
        str | None: The exact column name, or None.
    """
    for col in df.columns:
        if col.strip().lower() == "timestamp":
            return col
    return None


# ---------------------------------------------------------------------------
# Metric computations
# ---------------------------------------------------------------------------

def compute_traffic_metrics(df: pd.DataFrame, label_col: str) -> dict:
    """
    Compute the four metric values for the Traffic Overview page
    (Requirement 6.2).

    Parameters:
        df        (pd.DataFrame): Combined display DataFrame.
        label_col (str):          Name of the Label column.

    Returns:
        dict with keys:
            total_flows    (int)  — total row count
            distinct_classes (int) — number of distinct attack class labels
            benign_count   (int)  — rows where label == "BENIGN" (case-insensitive)
            non_benign_count (int) — rows where label != "BENIGN" (case-insensitive)
    """
    labels = df[label_col].astype(str)
    benign_mask = labels.str.strip().str.upper() == "BENIGN"
    return {
        "total_flows":       int(len(df)),
        "distinct_classes":  int(labels.nunique()),
        "benign_count":      int(benign_mask.sum()),
        "non_benign_count":  int((~benign_mask).sum()),
    }


# ---------------------------------------------------------------------------
# Chart builders — return Plotly figures, never call st.*
# ---------------------------------------------------------------------------

def build_class_bar_chart(df: pd.DataFrame, label_col: str) -> go.Figure:
    """
    Build the "Flow Count by Attack Class" bar chart (Requirement 6.3).

    Parameters:
        df        (pd.DataFrame): Combined display DataFrame.
        label_col (str):          Name of the Label column.

    Returns:
        plotly.graph_objects.Figure
    """
    counts = (
        df[label_col]
        .astype(str)
        .value_counts()
        .reset_index()
    )
    counts.columns = ["Attack Class", "Flow Count"]
    fig = px.bar(
        counts,
        x="Attack Class",
        y="Flow Count",
        title="Flow Count by Attack Class",
        labels={"Attack Class": "Attack Class", "Flow Count": "Flow Count"},
    )
    fig.update_layout(xaxis_tickangle=-40)
    return fig


def build_timeline_chart(df: pd.DataFrame, timestamp_col: str) -> Optional[go.Figure]:
    """
    Build the "Traffic Volume Over Time" line chart using 1-minute time
    buckets (Requirement 6.4).

    Returns None if the timestamp column cannot be parsed as datetime
    (silently omit the chart per Requirement 6.4).

    Parameters:
        df            (pd.DataFrame): Combined display DataFrame.
        timestamp_col (str):          Name of the Timestamp column.

    Returns:
        plotly.graph_objects.Figure | None
    """
    try:
        ts = pd.to_datetime(df[timestamp_col], errors="coerce")
        # Drop rows where parsing failed
        ts = ts.dropna()
        if ts.empty:
            return None
        # Bucket into 1-minute bins
        bucketed = ts.dt.floor("min").value_counts().sort_index().reset_index()
        bucketed.columns = ["Time (1-min bucket)", "Flow Count"]
        fig = px.line(
            bucketed,
            x="Time (1-min bucket)",
            y="Flow Count",
            title="Traffic Volume Over Time",
            labels={"Time (1-min bucket)": "Time", "Flow Count": "Flow Count"},
        )
        return fig
    except Exception:
        return None