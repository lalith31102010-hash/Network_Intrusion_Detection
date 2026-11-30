"""
Unit tests for Classifier.train_and_evaluate (Tasks 5.1 / 5.4).

Covers:
  Requirement 3.1  — algorithm name validation
  Requirement 3.2  — class-count validation before split
  Requirement 3.3  — stratified 80/20 split
  Requirement 3.4  — scaler fit on X_train only; scaler.joblib written
  Requirement 3.5  — model persisted to models/{algorithm}_model.joblib
  Requirement 3.6  — metrics dict returned with four keys
  Requirement 3.7  — classification_report.txt written per algorithm
  Requirement 3.8  — confusion_matrix.png written per algorithm
  Requirement 3.9  — FileNotFoundError for missing processed CSVs
  Requirement 3.10 — class_weight="balanced" when minority fraction < threshold
  Design contract  — returns (y_pred, test_indices, metrics) 3-tuple
  Design contract  — len(y_pred) == len(test_indices)
  Design contract  — test_indices are valid positional indices into X
  Design contract  — no full-dataset inference / scaler not fit on X_test
"""

import math
import os

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder

import src.config as config
from src.detection.classifier import Classifier


# ---------------------------------------------------------------------------
# Helpers — synthetic dataset factory
# ---------------------------------------------------------------------------

def _write_processed_csvs(
    tmp_path,
    n_per_class: int = 20,
    n_features: int = 5,
    classes: tuple = ("BENIGN", "DoS Hulk", "PortScan"),
    minority_class: str | None = None,
    minority_n: int | None = None,
) -> tuple:
    """
    Create synthetic X_processed.csv and y_processed.csv under tmp_path
    and patch config paths.  Returns (processed_dir, models_dir, reports_dir).
    """
    processed_dir = str(tmp_path / "processed")
    models_dir    = str(tmp_path / "models")
    reports_dir   = str(tmp_path / "reports")
    os.makedirs(processed_dir, exist_ok=True)

    rng = np.random.default_rng(seed=42)

    rows = []
    labels = []
    for cls in classes:
        n = minority_n if (minority_class and cls == minority_class) else n_per_class
        rows.append(rng.random((n, n_features)))
        labels.extend([cls] * n)

    X = np.vstack(rows)
    le = LabelEncoder()
    y = le.fit_transform(labels)

    pd.DataFrame(X, columns=[f"feat_{i}" for i in range(n_features)]).to_csv(
        os.path.join(processed_dir, "X_processed.csv"), index=False
    )
    pd.Series(y, name="Label").to_csv(
        os.path.join(processed_dir, "y_processed.csv"), index=False
    )

    return processed_dir, models_dir, reports_dir


def _patch_config(monkeypatch, processed_dir, models_dir, reports_dir):
    monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(config, "MODELS_DIR",    models_dir)
    monkeypatch.setattr(config, "REPORTS_DIR",   reports_dir)


# ---------------------------------------------------------------------------
# Req 3.1 — Algorithm name validation
# ---------------------------------------------------------------------------

class TestAlgorithmValidation:
    def test_unsupported_algorithm_raises_value_error(self, tmp_path, monkeypatch):
        """Unsupported algorithm name raises ValueError before any file I/O."""
        processed_dir, models_dir, reports_dir = _write_processed_csvs(tmp_path)
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        with pytest.raises(ValueError, match="[Uu]nsupported algorithm"):
            Classifier().train_and_evaluate("gradient_boosting")

    @pytest.mark.parametrize("algo", ["random_forest", "decision_tree", "knn"])
    def test_valid_algorithms_complete_without_error(self, tmp_path, monkeypatch, algo):
        """All three valid algorithm names must complete training without raising."""
        processed_dir, models_dir, reports_dir = _write_processed_csvs(tmp_path)
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        Classifier().train_and_evaluate(algo)   # should not raise


# ---------------------------------------------------------------------------
# Req 3.2 — Class-count validation BEFORE split
# ---------------------------------------------------------------------------

class TestClassCountValidation:
    def test_class_with_one_sample_raises_value_error(self, tmp_path, monkeypatch):
        """A class with 1 sample must raise ValueError before any split."""
        processed_dir, models_dir, reports_dir = _write_processed_csvs(
            tmp_path,
            minority_class="DoS Hulk",
            minority_n=1,
        )
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        with pytest.raises(ValueError, match="[Ss]tratified"):
            Classifier().train_and_evaluate("random_forest")

    def test_class_with_four_samples_raises_value_error(self, tmp_path, monkeypatch):
        """
        With TEST_SIZE=0.2, min required = ceil(1/0.2) = 5.
        A class with 4 samples must still raise ValueError.
        """
        processed_dir, models_dir, reports_dir = _write_processed_csvs(
            tmp_path,
            minority_class="PortScan",
            minority_n=4,
        )
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        with pytest.raises(ValueError):
            Classifier().train_and_evaluate("decision_tree")

    def test_class_with_exactly_min_samples_passes(self, tmp_path, monkeypatch):
        """
        A class with exactly ceil(1/TEST_SIZE) = 5 samples must pass validation.
        """
        min_required = math.ceil(1.0 / config.TEST_SIZE)   # 5
        processed_dir, models_dir, reports_dir = _write_processed_csvs(
            tmp_path,
            minority_class="PortScan",
            minority_n=min_required,
        )
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        # Must not raise
        Classifier().train_and_evaluate("knn")

    def test_error_message_identifies_offending_class(self, tmp_path, monkeypatch):
        """The ValueError message must include the offending class and its count."""
        processed_dir, models_dir, reports_dir = _write_processed_csvs(
            tmp_path,
            minority_class="DoS Hulk",
            minority_n=2,
        )
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        with pytest.raises(ValueError) as exc_info:
            Classifier().train_and_evaluate("random_forest")
        msg = str(exc_info.value)
        # The encoded integer for "DoS Hulk" should appear alongside its count
        assert "2" in msg or "fewer" in msg.lower()


# ---------------------------------------------------------------------------
# Req 3.3 — Stratified 80/20 split + test_indices contract
# ---------------------------------------------------------------------------

class TestSplitAndTestIndices:
    def test_return_is_three_tuple(self, tmp_path, monkeypatch):
        """train_and_evaluate must return exactly (y_pred, test_indices, metrics)."""
        processed_dir, models_dir, reports_dir = _write_processed_csvs(tmp_path)
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        result = Classifier().train_and_evaluate("decision_tree")
        assert len(result) == 3

    def test_y_pred_and_test_indices_same_length(self, tmp_path, monkeypatch):
        """len(y_pred) must equal len(test_indices)."""
        processed_dir, models_dir, reports_dir = _write_processed_csvs(tmp_path)
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        y_pred, test_indices, _ = Classifier().train_and_evaluate("knn")
        assert len(y_pred) == len(test_indices)

    def test_test_split_is_approximately_20_percent(self, tmp_path, monkeypatch):
        """The test set should contain approximately 20 % of total rows."""
        n_per_class = 25           # 3 classes × 25 = 75 total
        processed_dir, models_dir, reports_dir = _write_processed_csvs(
            tmp_path, n_per_class=n_per_class
        )
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        y_pred, test_indices, _ = Classifier().train_and_evaluate("decision_tree")
        total = n_per_class * 3
        expected_test = int(total * config.TEST_SIZE)
        # Allow ±1 for rounding in stratified split
        assert abs(len(test_indices) - expected_test) <= 1

    def test_test_indices_are_valid_positional_indices(self, tmp_path, monkeypatch):
        """Every value in test_indices must be a valid positional index into X."""
        n_per_class = 20
        processed_dir, models_dir, reports_dir = _write_processed_csvs(
            tmp_path, n_per_class=n_per_class
        )
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        _, test_indices, _ = Classifier().train_and_evaluate("random_forest")
        total = n_per_class * 3
        assert all(0 <= idx < total for idx in test_indices), \
            "test_indices contains out-of-range positional index"

    def test_test_indices_match_raw_df_slice_length(self, tmp_path, monkeypatch):
        """raw_df.iloc[test_indices] must have the same row count as y_pred."""
        n_per_class = 20
        processed_dir, models_dir, reports_dir = _write_processed_csvs(
            tmp_path, n_per_class=n_per_class
        )
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        y_pred, test_indices, _ = Classifier().train_and_evaluate("knn")
        # Simulate main.py slicing raw_df (here: X_processed acts as a proxy)
        X = pd.read_csv(os.path.join(processed_dir, "X_processed.csv"))
        sliced = X.iloc[test_indices]
        assert len(sliced) == len(y_pred)


# ---------------------------------------------------------------------------
# Req 3.4 — Scaler fit on X_train only
# ---------------------------------------------------------------------------

class TestScaler:
    def test_scaler_joblib_written(self, tmp_path, monkeypatch):
        """scaler.joblib must be created in models/."""
        processed_dir, models_dir, reports_dir = _write_processed_csvs(tmp_path)
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        Classifier().train_and_evaluate("random_forest")
        assert os.path.exists(os.path.join(models_dir, "scaler.joblib"))

    def test_scaler_mean_matches_train_set_only(self, tmp_path, monkeypatch):
        """
        The persisted scaler's mean_ must equal np.mean(X_train, axis=0),
        NOT np.mean(X_full, axis=0) — confirming it was fit on train only.
        Property 7: Scaler is fit exclusively on training data.
        """
        n_per_class = 25
        n_features = 5
        processed_dir, models_dir, reports_dir = _write_processed_csvs(
            tmp_path, n_per_class=n_per_class, n_features=n_features
        )
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        _, test_indices, _ = Classifier().train_and_evaluate("decision_tree")

        X_full = pd.read_csv(
            os.path.join(processed_dir, "X_processed.csv")
        ).to_numpy(dtype=float)
        # Reconstruct train indices
        all_idx = np.arange(len(X_full))
        train_indices = np.setdiff1d(all_idx, test_indices)
        X_train = X_full[train_indices]

        scaler = joblib.load(os.path.join(models_dir, "scaler.joblib"))
        np.testing.assert_allclose(
            scaler.mean_, np.mean(X_train, axis=0), rtol=1e-5,
            err_msg="Scaler mean does not match X_train mean — possible data leakage"
        )

        # Also confirm it does NOT match the full-dataset mean (unless coincidental)
        full_mean = np.mean(X_full, axis=0)
        # With a 25/25/25 balanced split the train mean and full mean will differ;
        # just check at least one feature differs by more than numeric noise
        assert not np.allclose(scaler.mean_, full_mean, rtol=1e-8), \
            "Scaler mean equals full-dataset mean — possible leakage"


# ---------------------------------------------------------------------------
# Req 3.5 — Model persistence
# ---------------------------------------------------------------------------

class TestModelPersistence:
    @pytest.mark.parametrize("algo", ["random_forest", "decision_tree", "knn"])
    def test_model_joblib_written(self, tmp_path, monkeypatch, algo):
        """Each algorithm must write its model file to models/{algo}_model.joblib."""
        processed_dir, models_dir, reports_dir = _write_processed_csvs(tmp_path)
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        Classifier().train_and_evaluate(algo)
        assert os.path.exists(os.path.join(models_dir, f"{algo}_model.joblib")), \
            f"{algo}_model.joblib not found after training"

    def test_model_file_overwritten_on_second_run(self, tmp_path, monkeypatch):
        """Running again must overwrite, not append to, the existing model file."""
        processed_dir, models_dir, reports_dir = _write_processed_csvs(tmp_path)
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        Classifier().train_and_evaluate("knn")
        mtime1 = os.path.getmtime(os.path.join(models_dir, "knn_model.joblib"))
        import time; time.sleep(0.05)
        Classifier().train_and_evaluate("knn")
        mtime2 = os.path.getmtime(os.path.join(models_dir, "knn_model.joblib"))
        assert mtime2 > mtime1, "Model file was not overwritten on second run"


# ---------------------------------------------------------------------------
# Req 3.6 — Metrics dict
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_metrics_has_four_keys(self, tmp_path, monkeypatch):
        """metrics dict must contain exactly accuracy, precision, recall, f1."""
        processed_dir, models_dir, reports_dir = _write_processed_csvs(tmp_path)
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        _, _, metrics = Classifier().train_and_evaluate("decision_tree")
        assert set(metrics.keys()) == {"accuracy", "precision", "recall", "f1"}

    def test_metrics_values_in_valid_range(self, tmp_path, monkeypatch):
        """All metric values must be floats in [0.0, 1.0]."""
        processed_dir, models_dir, reports_dir = _write_processed_csvs(tmp_path)
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        _, _, metrics = Classifier().train_and_evaluate("random_forest")
        for key, val in metrics.items():
            assert isinstance(val, float), f"{key} is not a float"
            assert 0.0 <= val <= 1.0, f"{key}={val} is outside [0, 1]"


# ---------------------------------------------------------------------------
# Req 3.7 — Classification report
# ---------------------------------------------------------------------------

class TestClassificationReport:
    @pytest.mark.parametrize("algo", ["random_forest", "decision_tree", "knn"])
    def test_classification_report_txt_written(self, tmp_path, monkeypatch, algo):
        """classification_report.txt must be created under reports/{algo}/."""
        processed_dir, models_dir, reports_dir = _write_processed_csvs(tmp_path)
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        Classifier().train_and_evaluate(algo)
        report_path = os.path.join(reports_dir, algo, "classification_report.txt")
        assert os.path.exists(report_path), f"Report missing for {algo}"
        content = open(report_path).read()
        assert len(content) > 0, "classification_report.txt is empty"

    def test_report_overwritten_on_second_run(self, tmp_path, monkeypatch):
        """The report file must be overwritten (not appended) on a second run."""
        processed_dir, models_dir, reports_dir = _write_processed_csvs(tmp_path)
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        Classifier().train_and_evaluate("decision_tree")
        path = os.path.join(reports_dir, "decision_tree", "classification_report.txt")
        size1 = os.path.getsize(path)
        Classifier().train_and_evaluate("decision_tree")
        size2 = os.path.getsize(path)
        # File should exist and be a reasonable size (not growing unboundedly)
        assert size2 > 0
        assert size2 == size1   # same content → same size confirms overwrite not append


# ---------------------------------------------------------------------------
# Req 3.8 — Confusion matrix PNG
# ---------------------------------------------------------------------------

class TestConfusionMatrix:
    @pytest.mark.parametrize("algo", ["random_forest", "decision_tree", "knn"])
    def test_confusion_matrix_png_written(self, tmp_path, monkeypatch, algo):
        """confusion_matrix.png must be created under reports/{algo}/."""
        processed_dir, models_dir, reports_dir = _write_processed_csvs(tmp_path)
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        Classifier().train_and_evaluate(algo)
        png_path = os.path.join(reports_dir, algo, "confusion_matrix.png")
        assert os.path.exists(png_path), f"PNG missing for {algo}"
        assert os.path.getsize(png_path) > 0, "confusion_matrix.png is empty"


# ---------------------------------------------------------------------------
# Req 3.9 — Missing processed CSVs
# ---------------------------------------------------------------------------

class TestMissingProcessedCsvs:
    def test_missing_x_processed_raises_file_not_found(self, tmp_path, monkeypatch):
        """Missing X_processed.csv raises FileNotFoundError with the path."""
        processed_dir = str(tmp_path / "processed")
        os.makedirs(processed_dir)
        # Only write y_processed.csv
        pd.Series([0, 1, 0], name="Label").to_csv(
            os.path.join(processed_dir, "y_processed.csv"), index=False
        )
        _patch_config(monkeypatch, processed_dir, str(tmp_path / "models"), str(tmp_path / "reports"))
        with pytest.raises(FileNotFoundError, match="X_processed.csv"):
            Classifier().train_and_evaluate("random_forest")

    def test_missing_y_processed_raises_file_not_found(self, tmp_path, monkeypatch):
        """Missing y_processed.csv raises FileNotFoundError with the path."""
        processed_dir = str(tmp_path / "processed")
        os.makedirs(processed_dir)
        # Only write X_processed.csv
        pd.DataFrame({"a": [1.0], "b": [2.0]}).to_csv(
            os.path.join(processed_dir, "X_processed.csv"), index=False
        )
        _patch_config(monkeypatch, processed_dir, str(tmp_path / "models"), str(tmp_path / "reports"))
        with pytest.raises(FileNotFoundError, match="y_processed.csv"):
            Classifier().train_and_evaluate("knn")


# ---------------------------------------------------------------------------
# Req 3.10 — class_weight="balanced" for imbalanced data
# ---------------------------------------------------------------------------

class TestClassImbalance:
    def test_class_weight_balanced_used_when_minority_fraction_below_threshold(
        self, tmp_path, monkeypatch
    ):
        """
        When the minority class fraction < IMBALANCE_THRESHOLD, the fitted RF/DT
        model should have class_weight='balanced' recorded in its get_params().
        """
        # Dominant class: 100 samples; tiny class: 1 sample per remaining class.
        # minority_fraction = 5 / (100+5+5) ≈ 0.045 < 0.10 → balanced
        # Use minority_n=5 to satisfy the min-samples-required guard (ceil(1/0.2)=5)
        processed_dir, models_dir, reports_dir = _write_processed_csvs(
            tmp_path,
            n_per_class=100,
            minority_class="PortScan",
            minority_n=5,
        )
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        Classifier().train_and_evaluate("random_forest")

        model = joblib.load(os.path.join(models_dir, "random_forest_model.joblib"))
        assert model.get_params()["class_weight"] == "balanced"

    def test_class_weight_none_when_balanced_data(self, tmp_path, monkeypatch):
        """
        When all classes are well-represented (fraction >= threshold),
        class_weight should be None for RF/DT.
        """
        processed_dir, models_dir, reports_dir = _write_processed_csvs(
            tmp_path, n_per_class=50
        )
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        Classifier().train_and_evaluate("random_forest")

        model = joblib.load(os.path.join(models_dir, "random_forest_model.joblib"))
        assert model.get_params()["class_weight"] is None

    def test_knn_runs_without_error_when_imbalanced(self, tmp_path, monkeypatch):
        """KNN must silently ignore class_weight even when data is imbalanced."""
        processed_dir, models_dir, reports_dir = _write_processed_csvs(
            tmp_path,
            n_per_class=100,
            minority_class="PortScan",
            minority_n=5,
        )
        _patch_config(monkeypatch, processed_dir, models_dir, reports_dir)
        # Must not raise — KNN ignores class_weight
        Classifier().train_and_evaluate("knn")
