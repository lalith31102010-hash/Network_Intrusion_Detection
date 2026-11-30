"""
Unit tests for src/dashboard/utils/model_utils.py (Task 11.1).

All tests target pure-Python functions — no Streamlit server required.

Covers:
  Req 7.1  — discover_models: empty dir, partial match, correct names
  Req 7.2  — extract_summary_metrics: accuracy, precision, recall, f1
             build_per_class_table: row count, columns, values, skipped rows
  Req 7.3  — reload_and_predict: reconstruct identical split, correct y_true/y_pred
             build_confusion_heatmap: title, axis labels, cm values
  Req 7.5  — read_classification_report: missing file → MSG_REPORT_MISSING
  Req 7.6  — reload_and_predict: missing model → MSG_MODEL_MISSING
  Design   — missing scaler/encoder/CSVs → MSG_ARTEFACT_ERROR
  Design   — message string constants match spec exactly
"""

import math
import os
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

import src.config as config
from src.dashboard.utils.model_utils import (
    MSG_ARTEFACT_ERROR,
    MSG_MODEL_MISSING,
    MSG_NO_MODELS,
    MSG_REPORT_MISSING,
    build_confusion_heatmap,
    build_per_class_table,
    discover_models,
    extract_summary_metrics,
    read_classification_report,
    reload_and_predict,
)


# ---------------------------------------------------------------------------
# Full-pipeline fixture — creates all artefacts Classifier.train_and_evaluate
# would produce, using the same logic, so reload_and_predict can reconstruct.
# ---------------------------------------------------------------------------

CLASSES = ["BENIGN", "DDoS", "PortScan"]
N_PER_CLASS = 20   # 60 total → 12 test rows (20 %)
N_FEATURES  = 5


def _build_pipeline_artefacts(tmp_path, algorithm: str = "random_forest"):
    """
    Reproduce exactly what Classifier.train_and_evaluate does for a given
    algorithm, writing all artefacts under tmp_path/{processed,models,reports}.
    Returns (processed_dir, models_dir, reports_dir).
    """
    rng = np.random.default_rng(42)
    processed_dir = str(tmp_path / "processed")
    models_dir    = str(tmp_path / "models")
    reports_dir   = str(tmp_path / "reports")
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(os.path.join(reports_dir, algorithm), exist_ok=True)

    # --- Raw data ---
    rows, labels_raw = [], []
    for cls in CLASSES:
        rows.append(rng.random((N_PER_CLASS, N_FEATURES)))
        labels_raw.extend([cls] * N_PER_CLASS)

    X_full = np.vstack(rows)
    le = LabelEncoder()
    le.fit(CLASSES)
    y_full = le.transform(labels_raw)

    # --- Write processed CSVs ---
    pd.DataFrame(X_full, columns=[f"feat_{i}" for i in range(N_FEATURES)]).to_csv(
        os.path.join(processed_dir, "X_processed.csv"), index=False
    )
    pd.Series(y_full, name="Label").to_csv(
        os.path.join(processed_dir, "y_processed.csv"), index=False
    )

    # --- Split (identical parameters to Classifier) ---
    all_idx = np.arange(len(X_full))
    train_idx, test_idx = train_test_split(
        all_idx,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y_full,
    )
    X_train, X_test = X_full[train_idx], X_full[test_idx]
    y_train, y_test = y_full[train_idx], y_full[test_idx]

    # --- Scaler: fit on train only ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # --- Train model ---
    model = RandomForestClassifier(random_state=config.RANDOM_STATE)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    # --- Persist artefacts ---
    joblib.dump(le,     os.path.join(models_dir, "label_encoder.joblib"))
    joblib.dump(scaler, os.path.join(models_dir, "scaler.joblib"))
    joblib.dump(model,  os.path.join(models_dir, f"{algorithm}_model.joblib"))

    # --- Write classification report ---
    report_text = classification_report(y_test, y_pred, target_names=le.classes_,
                                        zero_division=0)
    with open(os.path.join(reports_dir, algorithm, "classification_report.txt"),
              "w", encoding="utf-8") as fh:
        fh.write(report_text)

    return processed_dir, models_dir, reports_dir, y_test, y_pred, le


def _patch(monkeypatch, processed_dir, models_dir, reports_dir):
    monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(config, "MODELS_DIR",    models_dir)
    monkeypatch.setattr(config, "REPORTS_DIR",   reports_dir)


# ---------------------------------------------------------------------------
# Req 7.1 — discover_models
# ---------------------------------------------------------------------------

class TestDiscoverModels:
    def test_empty_models_dir_returns_empty_list(self, tmp_path, monkeypatch):
        models_dir = str(tmp_path / "models")
        os.makedirs(models_dir)
        monkeypatch.setattr(config, "MODELS_DIR", models_dir)
        assert discover_models() == []

    def test_nonexistent_models_dir_returns_empty_list(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "nonexistent"))
        assert discover_models() == []

    def test_single_model_file_discovered(self, tmp_path, monkeypatch):
        models_dir = str(tmp_path / "models")
        os.makedirs(models_dir)
        open(os.path.join(models_dir, "random_forest_model.joblib"), "w").close()
        monkeypatch.setattr(config, "MODELS_DIR", models_dir)
        assert discover_models() == ["random_forest"]

    def test_multiple_model_files_discovered_sorted(self, tmp_path, monkeypatch):
        models_dir = str(tmp_path / "models")
        os.makedirs(models_dir)
        for name in ("knn_model.joblib", "random_forest_model.joblib",
                     "decision_tree_model.joblib"):
            open(os.path.join(models_dir, name), "w").close()
        monkeypatch.setattr(config, "MODELS_DIR", models_dir)
        result = discover_models()
        assert set(result) == {"knn", "random_forest", "decision_tree"}
        assert result == sorted(result)   # must be sorted

    def test_non_model_joblib_files_ignored(self, tmp_path, monkeypatch):
        """scaler.joblib and label_encoder.joblib must NOT appear in results."""
        models_dir = str(tmp_path / "models")
        os.makedirs(models_dir)
        for name in ("scaler.joblib", "label_encoder.joblib",
                     "random_forest_model.joblib"):
            open(os.path.join(models_dir, name), "w").close()
        monkeypatch.setattr(config, "MODELS_DIR", models_dir)
        result = discover_models()
        assert result == ["random_forest"]


# ---------------------------------------------------------------------------
# Req 7.5 — read_classification_report
# ---------------------------------------------------------------------------

class TestReadClassificationReport:
    def test_missing_report_returns_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "REPORTS_DIR", str(tmp_path / "reports"))
        text, err = read_classification_report("random_forest")
        assert text is None
        assert err == MSG_REPORT_MISSING

    def test_existing_report_returned_as_text(self, tmp_path, monkeypatch):
        reports_dir = str(tmp_path / "reports")
        os.makedirs(os.path.join(reports_dir, "random_forest"), exist_ok=True)
        path = os.path.join(reports_dir, "random_forest", "classification_report.txt")
        with open(path, "w") as f:
            f.write("accuracy   0.97\nmacro avg  0.96  0.97  0.96  100\n")
        monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)
        text, err = read_classification_report("random_forest")
        assert err is None
        assert "accuracy" in text


# ---------------------------------------------------------------------------
# Req 7.2 — extract_summary_metrics
# ---------------------------------------------------------------------------

class TestExtractSummaryMetrics:
    # Sample sklearn classification_report output
    SAMPLE_REPORT = (
        "              precision    recall  f1-score   support\n"
        "\n"
        "      BENIGN       0.99      0.98      0.99       800\n"
        "        DDoS       0.95      0.96      0.95       200\n"
        "    PortScan       0.97      0.98      0.97       200\n"
        "\n"
        "    accuracy                           0.98      1200\n"
        "   macro avg       0.97      0.97      0.97      1200\n"
        "weighted avg       0.98      0.98      0.98      1200\n"
    )

    def test_accuracy_parsed(self):
        m = extract_summary_metrics(self.SAMPLE_REPORT)
        assert abs(m["accuracy"] - 0.98) < 1e-9

    def test_macro_precision_parsed(self):
        m = extract_summary_metrics(self.SAMPLE_REPORT)
        assert abs(m["precision"] - 0.97) < 1e-9

    def test_macro_recall_parsed(self):
        m = extract_summary_metrics(self.SAMPLE_REPORT)
        assert abs(m["recall"] - 0.97) < 1e-9

    def test_macro_f1_parsed(self):
        m = extract_summary_metrics(self.SAMPLE_REPORT)
        assert abs(m["f1"] - 0.97) < 1e-9

    def test_all_four_keys_present(self):
        m = extract_summary_metrics(self.SAMPLE_REPORT)
        assert set(m.keys()) == {"accuracy", "precision", "recall", "f1"}

    def test_missing_macro_avg_defaults_to_zero(self):
        m = extract_summary_metrics("accuracy  0.90\n")
        assert m["precision"] == 0.0
        assert m["recall"]    == 0.0
        assert m["f1"]        == 0.0

    def test_all_values_in_valid_range(self):
        m = extract_summary_metrics(self.SAMPLE_REPORT)
        for v in m.values():
            assert 0.0 <= v <= 1.0


# ---------------------------------------------------------------------------
# Req 7.4 — build_per_class_table
# ---------------------------------------------------------------------------

class TestBuildPerClassTable:
    SAMPLE_REPORT = (
        "              precision    recall  f1-score   support\n"
        "\n"
        "      BENIGN       0.99      0.98      0.99       800\n"
        "        DDoS       0.95      0.96      0.95       200\n"
        "    PortScan       0.97      0.98      0.97       200\n"
        "\n"
        "    accuracy                           0.98      1200\n"
        "   macro avg       0.97      0.97      0.97      1200\n"
        "weighted avg       0.98      0.98      0.98      1200\n"
    )

    def test_correct_columns(self):
        df = build_per_class_table(self.SAMPLE_REPORT)
        assert list(df.columns) == ["class", "precision", "recall", "f1-score"]

    def test_per_class_row_count(self):
        """3 classes, excluding accuracy/macro avg/weighted avg."""
        df = build_per_class_table(self.SAMPLE_REPORT)
        assert len(df) == 3

    def test_class_names_present(self):
        df = build_per_class_table(self.SAMPLE_REPORT)
        assert set(df["class"]) == {"BENIGN", "DDoS", "PortScan"}

    def test_aggregate_rows_excluded(self):
        df = build_per_class_table(self.SAMPLE_REPORT)
        for skip in ("accuracy", "macro avg", "weighted avg"):
            assert skip not in df["class"].values

    def test_values_correct(self):
        df = build_per_class_table(self.SAMPLE_REPORT)
        benign_row = df[df["class"] == "BENIGN"].iloc[0]
        assert abs(benign_row["precision"] - 0.99) < 1e-9
        assert abs(benign_row["recall"]    - 0.98) < 1e-9
        assert abs(benign_row["f1-score"]  - 0.99) < 1e-9

    def test_empty_report_returns_empty_dataframe(self):
        df = build_per_class_table("")
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0


# ---------------------------------------------------------------------------
# Req 7.6 — reload_and_predict: missing model file
# ---------------------------------------------------------------------------

class TestReloadAndPredictMissingModel:
    def test_missing_model_returns_model_missing_error(self, tmp_path, monkeypatch):
        """Missing model file → MSG_MODEL_MISSING (Req 7.6)."""
        models_dir = str(tmp_path / "models")
        os.makedirs(models_dir)
        # Provide scaler and encoder but NOT the model file
        joblib.dump(StandardScaler(), os.path.join(models_dir, "scaler.joblib"))
        le = LabelEncoder(); le.fit(CLASSES)
        joblib.dump(le, os.path.join(models_dir, "label_encoder.joblib"))
        _patch(monkeypatch,
               str(tmp_path / "processed"), models_dir, str(tmp_path / "reports"))
        y_t, y_p, enc, err = reload_and_predict("random_forest")
        assert y_t is None and y_p is None and enc is None
        assert err == MSG_MODEL_MISSING

    def test_missing_scaler_returns_artefact_error(self, tmp_path, monkeypatch):
        """Missing scaler.joblib → MSG_ARTEFACT_ERROR."""
        _, models_dir, reports_dir, *_ = _build_pipeline_artefacts(
            tmp_path, "random_forest"
        )
        os.remove(os.path.join(models_dir, "scaler.joblib"))
        _patch(monkeypatch, str(tmp_path / "processed"), models_dir, reports_dir)
        _, _, _, err = reload_and_predict("random_forest")
        assert err == MSG_ARTEFACT_ERROR

    def test_missing_x_csv_returns_artefact_error(self, tmp_path, monkeypatch):
        processed_dir, models_dir, reports_dir, *_ = _build_pipeline_artefacts(
            tmp_path, "random_forest"
        )
        os.remove(os.path.join(processed_dir, "X_processed.csv"))
        _patch(monkeypatch, processed_dir, models_dir, reports_dir)
        _, _, _, err = reload_and_predict("random_forest")
        assert err == MSG_ARTEFACT_ERROR

    def test_missing_y_csv_returns_artefact_error(self, tmp_path, monkeypatch):
        processed_dir, models_dir, reports_dir, *_ = _build_pipeline_artefacts(
            tmp_path, "random_forest"
        )
        os.remove(os.path.join(processed_dir, "y_processed.csv"))
        _patch(monkeypatch, processed_dir, models_dir, reports_dir)
        _, _, _, err = reload_and_predict("random_forest")
        assert err == MSG_ARTEFACT_ERROR


# ---------------------------------------------------------------------------
# Req 7.3 — reload_and_predict: correct reconstruction
# ---------------------------------------------------------------------------

class TestReloadAndPredictCorrectness:
    def test_returns_no_error_on_complete_artefacts(self, tmp_path, monkeypatch):
        processed_dir, models_dir, reports_dir, *_ = _build_pipeline_artefacts(
            tmp_path, "random_forest"
        )
        _patch(monkeypatch, processed_dir, models_dir, reports_dir)
        y_t, y_p, le, err = reload_and_predict("random_forest")
        assert err is None
        assert y_t is not None and y_p is not None and le is not None

    def test_y_true_and_y_pred_same_length(self, tmp_path, monkeypatch):
        processed_dir, models_dir, reports_dir, *_ = _build_pipeline_artefacts(
            tmp_path, "random_forest"
        )
        _patch(monkeypatch, processed_dir, models_dir, reports_dir)
        y_t, y_p, _, _ = reload_and_predict("random_forest")
        assert len(y_t) == len(y_p)

    def test_test_split_size_is_20_percent(self, tmp_path, monkeypatch):
        processed_dir, models_dir, reports_dir, *_ = _build_pipeline_artefacts(
            tmp_path, "random_forest"
        )
        _patch(monkeypatch, processed_dir, models_dir, reports_dir)
        y_t, _, _, _ = reload_and_predict("random_forest")
        total = N_PER_CLASS * len(CLASSES)
        expected_test = int(total * config.TEST_SIZE)
        assert abs(len(y_t) - expected_test) <= 1

    def test_y_true_matches_reference_split(self, tmp_path, monkeypatch):
        """
        The reconstructed y_true must equal the y_test produced by the same
        deterministic split in _build_pipeline_artefacts.
        """
        processed_dir, models_dir, reports_dir, ref_y_true, _, _ = (
            _build_pipeline_artefacts(tmp_path, "random_forest")
        )
        _patch(monkeypatch, processed_dir, models_dir, reports_dir)
        y_t, _, _, _ = reload_and_predict("random_forest")
        np.testing.assert_array_equal(y_t, ref_y_true)

    def test_y_pred_matches_reference_predictions(self, tmp_path, monkeypatch):
        """
        Predictions from reload_and_predict must be identical to the
        reference predictions produced at training time (deterministic model).
        """
        processed_dir, models_dir, reports_dir, _, ref_y_pred, _ = (
            _build_pipeline_artefacts(tmp_path, "random_forest")
        )
        _patch(monkeypatch, processed_dir, models_dir, reports_dir)
        _, y_p, _, _ = reload_and_predict("random_forest")
        np.testing.assert_array_equal(y_p, ref_y_pred)

    def test_label_encoder_classes_correct(self, tmp_path, monkeypatch):
        processed_dir, models_dir, reports_dir, *_ = _build_pipeline_artefacts(
            tmp_path, "random_forest"
        )
        _patch(monkeypatch, processed_dir, models_dir, reports_dir)
        _, _, le, _ = reload_and_predict("random_forest")
        assert set(le.classes_) == set(CLASSES)


# ---------------------------------------------------------------------------
# Req 7.3 — build_confusion_heatmap
# ---------------------------------------------------------------------------

class TestBuildConfusionHeatmap:
    def _make_inputs(self):
        le = LabelEncoder()
        le.fit(CLASSES)
        y_true = le.transform(["BENIGN", "BENIGN", "DDoS", "PortScan",
                               "BENIGN", "DDoS",   "DDoS", "PortScan"])
        y_pred = le.transform(["BENIGN", "DDoS",   "DDoS", "PortScan",
                               "BENIGN", "DDoS",   "DDoS", "PortScan"])
        return y_true, y_pred, le

    def test_figure_title(self):
        y_t, y_p, le = self._make_inputs()
        fig = build_confusion_heatmap(y_t, y_p, le)
        assert fig.layout.title.text == "Confusion Matrix"

    def test_x_axis_label(self):
        y_t, y_p, le = self._make_inputs()
        fig = build_confusion_heatmap(y_t, y_p, le)
        assert fig.layout.xaxis.title.text == "Predicted label"

    def test_y_axis_label(self):
        y_t, y_p, le = self._make_inputs()
        fig = build_confusion_heatmap(y_t, y_p, le)
        assert fig.layout.yaxis.title.text == "True label"

    def test_x_axis_ticks_are_class_names(self):
        y_t, y_p, le = self._make_inputs()
        fig = build_confusion_heatmap(y_t, y_p, le)
        x_vals = list(fig.data[0].x)
        for cls in CLASSES:
            assert cls in x_vals

    def test_y_axis_ticks_are_class_names(self):
        y_t, y_p, le = self._make_inputs()
        fig = build_confusion_heatmap(y_t, y_p, le)
        y_vals = list(fig.data[0].y)
        for cls in CLASSES:
            assert cls in y_vals

    def test_z_values_match_sklearn_confusion_matrix(self):
        y_t, y_p, le = self._make_inputs()
        fig = build_confusion_heatmap(y_t, y_p, le)
        ref_cm = confusion_matrix(y_t, y_p)
        # ff.create_annotated_heatmap stores z as a 2D array
        z = np.array(fig.data[0].z)
        np.testing.assert_array_equal(z, ref_cm)

    def test_figure_has_data(self):
        y_t, y_p, le = self._make_inputs()
        fig = build_confusion_heatmap(y_t, y_p, le)
        assert len(fig.data) > 0


# ---------------------------------------------------------------------------
# Message string constants match spec exactly
# ---------------------------------------------------------------------------

class TestMessageConstants:
    def test_no_models_message(self):
        assert MSG_NO_MODELS == (
            "No trained models found. Please run the pipeline to train a model."
        )

    def test_model_missing_message(self):
        assert MSG_MODEL_MISSING == "Model file not found. Please train the model first."

    def test_report_missing_message(self):
        assert MSG_REPORT_MISSING == (
            "Classification report not found. "
            "Please re-run the pipeline to regenerate evaluation results."
        )


# ---------------------------------------------------------------------------
# Regression — Fix 1: per-class table with long (column-0) class names
# ---------------------------------------------------------------------------

class TestBuildPerClassTableLongNames:
    """
    When a class name is longer than the report indent, sklearn emits the
    row with no leading spaces.  The old ^\\s+ pattern silently dropped it.
    The fixed ^\\s* pattern must capture it.
    """

    # Realistic report snippet for CIC-IDS2017 attack classes, where
    # "Web Attack -- XSS" and "Web Attack -- Brute Force" start at column 0
    LONG_NAME_REPORT = (
        "                          precision    recall  f1-score   support\n"
        "\n"
        "                  BENIGN       0.99      0.98      0.99       800\n"
        "                DoS Hulk       0.95      0.96      0.95       200\n"
        "Web Attack -- XSS             0.88      0.85      0.86        50\n"
        "Web Attack -- Brute Force     0.91      0.90      0.90        40\n"
        "\n"
        "                accuracy                           0.97      1090\n"
        "               macro avg       0.93      0.92      0.93      1090\n"
        "            weighted avg       0.97      0.97      0.97      1090\n"
    )

    def test_long_class_name_at_column_zero_included(self):
        """'Web Attack -- XSS' must appear in the per-class table."""
        df = build_per_class_table(self.LONG_NAME_REPORT)
        assert "Web Attack -- XSS" in df["class"].values, (
            "Long class name starting at column 0 was dropped — "
            "regex Fix 1 may not be applied"
        )

    def test_second_long_class_name_included(self):
        df = build_per_class_table(self.LONG_NAME_REPORT)
        assert "Web Attack -- Brute Force" in df["class"].values

    def test_all_four_classes_included(self):
        df = build_per_class_table(self.LONG_NAME_REPORT)
        expected = {"BENIGN", "DoS Hulk", "Web Attack -- XSS",
                    "Web Attack -- Brute Force"}
        assert set(df["class"].values) == expected

    def test_aggregate_rows_still_excluded(self):
        """The fix must not accidentally admit accuracy/macro avg/weighted avg."""
        df = build_per_class_table(self.LONG_NAME_REPORT)
        for skip in ("accuracy", "macro avg", "weighted avg"):
            assert skip not in df["class"].values, (
                f"Summary row '{skip}' leaked into per-class table after fix"
            )

    def test_long_name_values_correct(self):
        df = build_per_class_table(self.LONG_NAME_REPORT)
        row = df[df["class"] == "Web Attack -- XSS"].iloc[0]
        assert abs(row["precision"] - 0.88) < 1e-9
        assert abs(row["recall"]    - 0.85) < 1e-9
        assert abs(row["f1-score"]  - 0.86) < 1e-9


# ---------------------------------------------------------------------------
# Regression — Fix 2: confusion matrix with absent class
# ---------------------------------------------------------------------------

class TestBuildConfusionHeatmapAbsentClass:
    """
    When a class has zero samples in y_true (or zero predictions in y_pred),
    sklearn's confusion_matrix without explicit labels returns a smaller matrix.
    The fix passes labels=list(range(n)) to force a full n×n matrix.
    """

    def _make_inputs_missing_class(self):
        """
        Return (y_true, y_pred, le) where PortScan (class 2) is entirely
        absent from both y_true and y_pred.
        """
        le = LabelEncoder()
        le.fit(CLASSES)   # BENIGN=0, DDoS=1, PortScan=2
        y_true = le.transform(["BENIGN", "BENIGN", "DDoS", "DDoS", "BENIGN"])
        y_pred = le.transform(["BENIGN", "DDoS",   "DDoS", "DDoS", "BENIGN"])
        # PortScan (code 2) is absent from both arrays
        assert 2 not in y_true and 2 not in y_pred
        return y_true, y_pred, le

    def test_heatmap_x_axis_has_all_class_names(self):
        """All three class names must appear on the x-axis (predicted)."""
        y_t, y_p, le = self._make_inputs_missing_class()
        fig = build_confusion_heatmap(y_t, y_p, le)
        x_vals = list(fig.data[0].x)
        for cls in CLASSES:
            assert cls in x_vals, (
                f"Class '{cls}' missing from x-axis despite Fix 2 — "
                "confusion_matrix may still be called without explicit labels"
            )

    def test_heatmap_y_axis_has_all_class_names(self):
        """All three class names must appear on the y-axis (true)."""
        y_t, y_p, le = self._make_inputs_missing_class()
        fig = build_confusion_heatmap(y_t, y_p, le)
        y_vals = list(fig.data[0].y)
        for cls in CLASSES:
            assert cls in y_vals

    def test_z_matrix_is_full_square(self):
        """z must be a 3×3 matrix (one row/col per class in le.classes_)."""
        y_t, y_p, le = self._make_inputs_missing_class()
        fig = build_confusion_heatmap(y_t, y_p, le)
        z = np.array(fig.data[0].z)
        assert z.shape == (len(CLASSES), len(CLASSES)), (
            f"Expected {(len(CLASSES), len(CLASSES))}, got {z.shape}"
        )

    def test_absent_class_row_is_all_zeros(self):
        """PortScan (index 2) has no true samples → its row must be all zeros."""
        y_t, y_p, le = self._make_inputs_missing_class()
        fig = build_confusion_heatmap(y_t, y_p, le)
        z = np.array(fig.data[0].z)
        # Row index for PortScan = 2 (LabelEncoder alphabetical order)
        np.testing.assert_array_equal(
            z[2], np.zeros(len(CLASSES)),
            err_msg="PortScan row (absent class) is not all zeros"
        )

    def test_absent_class_column_is_all_zeros(self):
        """PortScan (index 2) has no predictions → its column must be all zeros."""
        y_t, y_p, le = self._make_inputs_missing_class()
        fig = build_confusion_heatmap(y_t, y_p, le)
        z = np.array(fig.data[0].z)
        np.testing.assert_array_equal(
            z[:, 2], np.zeros(len(CLASSES)),
            err_msg="PortScan column (absent class) is not all zeros"
        )

    def test_annotations_count_matches_matrix_cells(self):
        """There must be n² layout annotations — one per cell."""
        y_t, y_p, le = self._make_inputs_missing_class()
        fig = build_confusion_heatmap(y_t, y_p, le)
        n = len(CLASSES)
        assert len(fig.layout.annotations) == n * n, (
            f"Expected {n*n} annotations, got {len(fig.layout.annotations)}"
        )

    def test_annotations_text_matches_z_values(self):
        """Every annotation text must equal str(cm[row][col]) for that cell."""
        y_t, y_p, le = self._make_inputs_missing_class()
        fig = build_confusion_heatmap(y_t, y_p, le)
        z = np.array(fig.data[0].z)
        class_names = list(le.classes_)
        for ann in fig.layout.annotations:
            col_idx = class_names.index(ann.x)
            row_idx = class_names.index(ann.y)
            expected_text = str(z[row_idx][col_idx])
            assert ann.text == expected_text, (
                f"Annotation at ({ann.y},{ann.x}) is '{ann.text}', "
                f"expected '{expected_text}'"
            )


# ---------------------------------------------------------------------------
# Regression -- Fix 1: per-class table with long (column-0) class names
# ---------------------------------------------------------------------------

class TestBuildPerClassTableLongNames:
    LONG_NAME_REPORT = (
        "                          precision    recall  f1-score   support\n"
        "\n"
        "                  BENIGN       0.99      0.98      0.99       800\n"
        "                DoS Hulk       0.95      0.96      0.95       200\n"
        "Web Attack -- XSS             0.88      0.85      0.86        50\n"
        "Web Attack -- Brute Force     0.91      0.90      0.90        40\n"
        "\n"
        "                accuracy                           0.97      1090\n"
        "               macro avg       0.93      0.92      0.93      1090\n"
        "            weighted avg       0.97      0.97      0.97      1090\n"
    )

    def test_long_class_name_at_column_zero_included(self):
        df = build_per_class_table(self.LONG_NAME_REPORT)
        assert "Web Attack -- XSS" in df["class"].values

    def test_second_long_class_name_included(self):
        df = build_per_class_table(self.LONG_NAME_REPORT)
        assert "Web Attack -- Brute Force" in df["class"].values

    def test_all_four_classes_included(self):
        df = build_per_class_table(self.LONG_NAME_REPORT)
        expected = {"BENIGN", "DoS Hulk", "Web Attack -- XSS",
                    "Web Attack -- Brute Force"}
        assert set(df["class"].values) == expected

    def test_aggregate_rows_still_excluded(self):
        df = build_per_class_table(self.LONG_NAME_REPORT)
        for skip in ("accuracy", "macro avg", "weighted avg"):
            assert skip not in df["class"].values

    def test_long_name_values_correct(self):
        df = build_per_class_table(self.LONG_NAME_REPORT)
        row = df[df["class"] == "Web Attack -- XSS"].iloc[0]
        assert abs(row["precision"] - 0.88) < 1e-9
        assert abs(row["recall"]    - 0.85) < 1e-9
        assert abs(row["f1-score"]  - 0.86) < 1e-9


# ---------------------------------------------------------------------------
# Regression -- Fix 2: confusion matrix with absent class
# ---------------------------------------------------------------------------

class TestBuildConfusionHeatmapAbsentClass:
    def _make_inputs_missing_class(self):
        le = LabelEncoder()
        le.fit(CLASSES)
        y_true = le.transform(["BENIGN", "BENIGN", "DDoS", "DDoS", "BENIGN"])
        y_pred = le.transform(["BENIGN", "DDoS",   "DDoS", "DDoS", "BENIGN"])
        return y_true, y_pred, le

    def test_heatmap_x_axis_has_all_class_names(self):
        y_t, y_p, le = self._make_inputs_missing_class()
        fig = build_confusion_heatmap(y_t, y_p, le)
        x_vals = list(fig.data[0].x)
        for cls in CLASSES:
            assert cls in x_vals

    def test_heatmap_y_axis_has_all_class_names(self):
        y_t, y_p, le = self._make_inputs_missing_class()
        fig = build_confusion_heatmap(y_t, y_p, le)
        y_vals = list(fig.data[0].y)
        for cls in CLASSES:
            assert cls in y_vals

    def test_z_matrix_is_full_square(self):
        y_t, y_p, le = self._make_inputs_missing_class()
        fig = build_confusion_heatmap(y_t, y_p, le)
        z = np.array(fig.data[0].z)
        assert z.shape == (len(CLASSES), len(CLASSES))

    def test_absent_class_row_is_all_zeros(self):
        y_t, y_p, le = self._make_inputs_missing_class()
        fig = build_confusion_heatmap(y_t, y_p, le)
        z = np.array(fig.data[0].z)
        np.testing.assert_array_equal(z[2], np.zeros(len(CLASSES)))

    def test_absent_class_column_is_all_zeros(self):
        y_t, y_p, le = self._make_inputs_missing_class()
        fig = build_confusion_heatmap(y_t, y_p, le)
        z = np.array(fig.data[0].z)
        np.testing.assert_array_equal(z[:, 2], np.zeros(len(CLASSES)))

    def test_annotations_count_matches_matrix_cells(self):
        y_t, y_p, le = self._make_inputs_missing_class()
        fig = build_confusion_heatmap(y_t, y_p, le)
        n = len(CLASSES)
        assert len(fig.layout.annotations) == n * n

    def test_annotations_text_matches_z_values(self):
        y_t, y_p, le = self._make_inputs_missing_class()
        fig = build_confusion_heatmap(y_t, y_p, le)
        z = np.array(fig.data[0].z)
        class_names = list(le.classes_)
        for ann in fig.layout.annotations:
            col_idx = class_names.index(ann.x)
            row_idx = class_names.index(ann.y)
            expected = str(z[row_idx][col_idx])
            assert ann.text == expected