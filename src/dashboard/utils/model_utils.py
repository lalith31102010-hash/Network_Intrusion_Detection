"""
Utility functions for the Model Performance dashboard page (Task 11.1).

All functions in this module are pure Python (no Streamlit calls) so they
can be unit-tested independently of a running Streamlit server.

The page module (src/dashboard/pages/model_performance.py) calls these
functions and passes their results to Streamlit rendering primitives.

Requirement 7 coverage:
  7.1  discover_models           — find *_model.joblib files in models/
  7.2  parse_classification_report / extract_summary_metrics — read report txt
  7.3  reload_and_predict        — reconstruct test split, load saved artefacts,
                                   re-run prediction for confusion matrix
       build_confusion_heatmap   — Plotly annotated heatmap
  7.4  build_per_class_table     — per-class metrics DataFrame
  7.5  MSG_REPORT_MISSING        — missing classification_report.txt
  7.6  MSG_MODEL_MISSING         — missing model .joblib file
"""

import math
import os
import re
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import src.config as config


# ---------------------------------------------------------------------------
# Error / informational message strings — exact wording from Requirement 7
# ---------------------------------------------------------------------------
MSG_NO_MODELS   = "No trained models found. Please run the pipeline to train a model."
MSG_MODEL_MISSING  = "Model file not found. Please train the model first."
MSG_REPORT_MISSING = (
    "Classification report not found. "
    "Please re-run the pipeline to regenerate evaluation results."
)
MSG_ARTEFACT_ERROR = (
    "Required pipeline artefacts are missing or inconsistent. "
    "Please re-run the pipeline to regenerate all outputs."
)


# ---------------------------------------------------------------------------
# 7.1 — Model discovery
# ---------------------------------------------------------------------------

def discover_models() -> List[str]:
    """
    Scan the configured models directory for trained model files matching
    the pattern ``{algorithm_name}_model.joblib`` and return the list of
    algorithm names (Requirement 7.1).

    Returns:
        List[str]: Algorithm names derived from matching file names, e.g.
                   ["random_forest", "decision_tree"].  Empty list if none found.
    """
    models_dir = os.path.abspath(config.MODELS_DIR)
    if not os.path.isdir(models_dir):
        return []
    names = []
    for fname in sorted(os.listdir(models_dir)):
        if fname.endswith("_model.joblib"):
            algo = fname[: -len("_model.joblib")]
            if algo:
                names.append(algo)
    return names


# ---------------------------------------------------------------------------
# 7.2 — Classification report parsing
# ---------------------------------------------------------------------------

def read_classification_report(algorithm: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Read the saved classification report text for *algorithm*.

    Parameters:
        algorithm (str): Algorithm name, e.g. "random_forest".

    Returns:
        (report_text, error_message) — report_text is the raw text on success,
        None on failure; error_message is MSG_REPORT_MISSING on failure.
    """
    report_path = os.path.join(
        os.path.abspath(config.REPORTS_DIR), algorithm, "classification_report.txt"
    )
    if not os.path.exists(report_path):
        return None, MSG_REPORT_MISSING
    try:
        with open(report_path, encoding="utf-8") as fh:
            return fh.read(), None
    except OSError:
        return None, MSG_REPORT_MISSING




def read_confusion_matrix_png(algorithm):
    png_path = os.path.join(os.path.abspath(config.REPORTS_DIR), algorithm, 'confusion_matrix.png')
    if not os.path.exists(png_path):
        return None, MSG_REPORT_MISSING
    try:
        with open(png_path, 'rb') as fh:
            return fh.read(), None
    except OSError:
        return None, MSG_REPORT_MISSING


def extract_summary_metrics(report_text: str) -> Dict[str, float]:
    """
    Parse accuracy, macro-averaged precision, recall, and f1-score from
    a ``sklearn.metrics.classification_report`` text (Requirement 7.2).

    sklearn report format (excerpt):
        ...
                           precision    recall  f1-score   support
        accuracy                            0.97      1200
        macro avg       0.96      0.97      0.96      1200

    Parameters:
        report_text (str): Raw text of the classification report.

    Returns:
        dict with keys: accuracy, precision, recall, f1
        Values are floats in [0, 1].  Missing values default to 0.0.
    """
    metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    # accuracy line: "    accuracy                           0.97      NNN"
    m = re.search(r"accuracy\s+([\d.]+)", report_text)
    if m:
        metrics["accuracy"] = float(m.group(1))

    # macro avg line: "   macro avg       P      R      F1     NNN"
    m = re.search(
        r"macro avg\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", report_text
    )
    if m:
        metrics["precision"] = float(m.group(1))
        metrics["recall"]    = float(m.group(2))
        metrics["f1"]        = float(m.group(3))

    return metrics


def read_confusion_matrix_npy(algorithm, label_encoder_classes=None):
    npy_path = os.path.join(os.path.abspath(config.REPORTS_DIR), algorithm, 'confusion_matrix.npy')
    if not os.path.exists(npy_path):
        return None, None, MSG_REPORT_MISSING
    try:
        cm = np.load(npy_path)
        classes = list(label_encoder_classes) if label_encoder_classes is not None else [str(i) for i in range(cm.shape[0])]
        return cm, classes, None
    except Exception:
        return None, None, MSG_REPORT_MISSING


def build_confusion_heatmap_from_array(cm, class_names):
    n = len(class_names)
    annotations = []
    for i in range(n):
        for j in range(n):
            count = int(cm[i][j])
            annotations.append(go.layout.Annotation(
                x=class_names[j], y=class_names[i], text=str(count),
                showarrow=False,
                font=dict(color='white' if count > cm.max() / 2 else 'black', size=13),
            ))
    fig = go.Figure(data=go.Heatmap(
        z=cm, x=class_names, y=class_names,
        colorscale='Blues', showscale=True,
        hovertemplate='Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>',
    ))
    fig.update_layout(
        title_text='Confusion Matrix',
        xaxis_title='Predicted', yaxis_title='Actual',
        yaxis_autorange='reversed',
        annotations=annotations,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def build_per_class_table(report_text: str) -> pd.DataFrame:
    """
    Extract per-class precision, recall, and f1-score from a
    classification report text (Requirement 7.4).

    Parameters:
        report_text (str): Raw text of the classification report.

    Returns:
        pd.DataFrame with columns [class, precision, recall, f1-score].
        Rows for "accuracy", "macro avg", and "weighted avg" are excluded.
        Returns an empty DataFrame if parsing fails.
    """
    rows = []
    # Match lines like: "  BENIGN       0.99      0.98      0.99      1234"
    # Class names may contain spaces; the four trailing numbers are
    # precision, recall, f1-score, support
    pattern = re.compile(
        r"^\s*(\S.*?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+\d+\s*$"
    )
    skip = {"accuracy", "macro avg", "weighted avg"}
    for line in report_text.splitlines():
        m = pattern.match(line)
        if m:
            label = m.group(1).strip()
            if label in skip:
                continue
            rows.append({
                "class":     label,
                "precision": float(m.group(2)),
                "recall":    float(m.group(3)),
                "f1-score":  float(m.group(4)),
            })
    return pd.DataFrame(rows, columns=["class", "precision", "recall", "f1-score"])


# ---------------------------------------------------------------------------
# 7.3 — Reconstruct test-split predictions
# ---------------------------------------------------------------------------

def reload_and_predict(
    algorithm: str,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[LabelEncoder], Optional[str]]:
    """
    Reconstruct the original test-split predictions for *algorithm* by
    loading all saved artefacts and re-applying the identical split
    (Requirement 7.3).

    This replicates the logic in ``Classifier.train_and_evaluate`` exactly:
      1. Load X_processed.csv and y_processed.csv.
      2. Re-derive test_indices using the same train_test_split parameters
         (test_size, random_state, stratify).
      3. Load scaler.joblib; transform X_test (do NOT re-fit).
      4. Load {algorithm}_model.joblib; call model.predict(X_test_scaled).
      5. Load label_encoder.joblib for label decoding.

    No new training or fitting occurs.  The confusion matrix produced from
    these predictions is identical to what the Classifier computed at
    training time.

    Parameters:
        algorithm (str): Algorithm name, e.g. "random_forest".

    Returns:
        (y_true, y_pred, label_encoder, error_message)
        On success: y_true and y_pred are integer-coded numpy arrays of the
        same length; label_encoder is the fitted LabelEncoder; error_message
        is None.
        On any artefact failure: all three arrays are None; error_message is
        the string to display.
    """
    # --- Check model file first (Requirement 7.6) ---
    models_dir  = os.path.abspath(config.MODELS_DIR)
    model_path  = os.path.join(models_dir, f"{algorithm}_model.joblib")
    scaler_path = os.path.join(models_dir, "scaler.joblib")
    encoder_path = os.path.join(models_dir, "label_encoder.joblib")

    if not os.path.exists(model_path):
        return None, None, None, MSG_MODEL_MISSING

    # --- Check other required artefacts ---
    processed_dir = os.path.abspath(config.PROCESSED_DIR)
    x_path = os.path.join(processed_dir, "X_processed.csv")
    y_path = os.path.join(processed_dir, "y_processed.csv")

    for path in (scaler_path, encoder_path, x_path, y_path):
        if not os.path.exists(path):
            return None, None, None, MSG_ARTEFACT_ERROR

    try:
        X    = pd.read_csv(x_path).to_numpy(dtype=float)
        y    = pd.read_csv(y_path).squeeze().to_numpy(dtype=int)
        le   = joblib.load(encoder_path)
        scaler = joblib.load(scaler_path)
        model  = joblib.load(model_path)
    except Exception:
        return None, None, None, MSG_ARTEFACT_ERROR

    # --- Reproduce the identical stratified split ---
    # Minimum samples per class check (mirrors Classifier validation).
    min_required = max(2, math.ceil(1.0 / config.TEST_SIZE))
    counts = pd.Series(y).value_counts()
    if (counts < min_required).any():
        return None, None, None, MSG_ARTEFACT_ERROR

    try:
        all_indices = np.arange(len(X))
        _, test_indices = train_test_split(
            all_indices,
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE,
            stratify=y,
        )
        X_test  = X[test_indices]
        y_true  = y[test_indices]

        # Transform only — do NOT fit the scaler again
        X_test_scaled = scaler.transform(X_test)
        y_pred = model.predict(X_test_scaled)
    except Exception:
        return None, None, None, MSG_ARTEFACT_ERROR

    return y_true, y_pred, le, None


# ---------------------------------------------------------------------------
# 7.3 — Confusion-matrix heatmap
# ---------------------------------------------------------------------------

def build_confusion_heatmap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_encoder: LabelEncoder,
) -> go.Figure:
    """
    Build an annotated Plotly confusion-matrix heatmap (Requirement 7.3).

    True labels on the y-axis, predicted labels on the x-axis, as specified.

    Parameters:
        y_true        (np.ndarray):   Integer-coded true labels.
        y_pred        (np.ndarray):   Integer-coded predicted labels.
        label_encoder (LabelEncoder): Fitted encoder to map codes to names.

    Returns:
        plotly.graph_objects.Figure
    """
    class_names = list(label_encoder.classes_)
    # Explicit labels ensures a full n×n matrix even when some classes have
    # zero samples in y_true or y_pred (avoids shape mismatch with class_names).
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    n  = len(class_names)

    # Build cell annotations (count value centred in each cell)
    layout_annotations = []
    for i in range(n):
        for j in range(n):
            layout_annotations.append(
                go.layout.Annotation(
                    x=class_names[j],
                    y=class_names[i],
                    text=str(cm[i][j]),
                    showarrow=False,
                    font=dict(color="white" if cm[i][j] > cm.max() / 2 else "black"),
                )
            )

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=class_names,
            y=class_names,
            colorscale="Blues",
            showscale=True,
        )
    )
    # Axes: x = predicted, y = true (Requirement 7.3)
    fig.update_layout(
        title_text="Confusion Matrix",
        xaxis_title="Predicted label",
        yaxis_title="True label",
        yaxis_autorange="reversed",   # top-left = class 0 vs 0
        annotations=layout_annotations,
    )
    return fig