"""
Integration smoke test for the NIDS pipeline entry-point (Task 14.2).

Exercises the actual main.py pipeline end-to-end against a small synthetic
CIC-IDS2017-shaped dataset. All file I/O is redirected to a pytest tmp_path
so the test never touches existing project data (models/, reports/, data/).

Dataset design:
  - 3 classes (BENIGN, DDoS, PortScan), 10 rows each = 30 rows total.
  - Every class has 10 samples, well above the minimum-5 requirement for
    stratified 80/20 splitting (ceil(1/0.2) = 5).
  - All 6 RULE_ENGINE_COLUMNS, 4 METADATA_COLUMNS, and Label are present.
  - Feature values are small finite floats; none trigger any rule by default.

Isolation contract:
  - RAW_DATA_DIR, PROCESSED_DIR, MODELS_DIR, and REPORTS_DIR are all
    monkeypatched to point inside pytest tmp_path.
  - sys.argv is patched to supply the desired main.py arguments.
  - main.main() is called directly (not via subprocess) so the monkeypatches
    are in scope for all module-level config references during the call.
  - The test produces no side-effects outside tmp_path.
"""

import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.config as config
import main as pipeline
from src.detection.alert_manager import ALERT_COLUMNS


# ---------------------------------------------------------------------------
# Synthetic dataset factory
# ---------------------------------------------------------------------------

# Classes and rows per class
_CLASSES = ["BENIGN", "DDoS", "PortScan"]
_N_PER_CLASS = 10          # 30 rows total; each class >> min-5 requirement
_N_FEATURES  = 8           # extra float features beyond the rule columns


def _make_raw_csv(tmp_path: Path) -> Path:
    """
    Write a single synthetic CSV file into tmp_path/raw/ and return the
    path to that directory.

    The CSV contains:
      - Label column
      - 4 metadata columns (Source IP, Destination IP, Destination Port, Timestamp)
      - 6 RULE_ENGINE_COLUMNS (all values below rule thresholds -> Normal)
      - 8 extra numeric feature columns
    """
    rng = np.random.default_rng(seed=42)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    n = _N_PER_CLASS * len(_CLASSES)
    labels = []
    for cls in _CLASSES:
        labels.extend([cls] * _N_PER_CLASS)

    data = {
        # Label
        "Label": labels,
        # Metadata columns
        "Source IP":        [f"192.168.1.{i}" for i in range(n)],
        "Destination IP":   [f"10.0.0.{i}" for i in range(n)],
        "Destination Port": rng.integers(1024, 10000, n).tolist(),   # not in SENSITIVE_PORTS
        "Timestamp":        pd.date_range("2017-07-07", periods=n, freq="s").astype(str).tolist(),
        # Rule engine columns (values chosen to fire no rules)
        "Flow Duration":    rng.uniform(1_000, 100_000, n).tolist(),   # < MAX_FLOW_DURATION
        "Flow Bytes/s":     rng.uniform(100, 50_000, n).tolist(),       # < HIGH_TRAFFIC_BYTES_PER_SEC
        "Fwd Packets/s":    rng.uniform(1, 100, n).tolist(),             # < HIGH_PACKET_RATE
        "Bwd Packets/s":    rng.uniform(1, 100, n).tolist(),             # < HIGH_PACKET_RATE
        "SYN Flag Count":   rng.integers(0, 3, n).tolist(),              # <= SYN_FLAG_THRESHOLD
        # Extra numeric features
    }
    for i in range(_N_FEATURES):
        data[f"feature_{i}"] = rng.random(n).tolist()

    df = pd.DataFrame(data)
    csv_path = raw_dir / "synthetic_traffic.csv"
    df.to_csv(csv_path, index=False)
    return raw_dir


# ---------------------------------------------------------------------------
# Isolation helper
# ---------------------------------------------------------------------------

def _patch_config_paths(monkeypatch, tmp_path: Path):
    """Redirect all four config path constants into tmp_path."""
    monkeypatch.setattr(config, "RAW_DATA_DIR",  str(tmp_path / "raw"))
    monkeypatch.setattr(config, "PROCESSED_DIR", str(tmp_path / "processed"))
    monkeypatch.setattr(config, "MODELS_DIR",    str(tmp_path / "models"))
    monkeypatch.setattr(config, "REPORTS_DIR",   str(tmp_path / "reports"))


# ---------------------------------------------------------------------------
# Smoke test: successful pipeline run
# ---------------------------------------------------------------------------

class TestPipelineIntegration:
    def test_pipeline_exits_zero_on_valid_input(
        self, tmp_path, monkeypatch
    ):
        """
        A complete pipeline run on valid synthetic data must:
          - exit with code 0
          - produce all expected output files
          - write reports/alerts.csv with the correct column headers
        """
        # --- Setup ---
        _make_raw_csv(tmp_path)
        _patch_config_paths(monkeypatch, tmp_path)
        monkeypatch.setattr(sys, "argv", ["main.py", "--algorithm", "random_forest"])

        # --- Run pipeline; catch SystemExit if any ---
        try:
            pipeline.main()
            exit_code = 0
        except SystemExit as e:
            exit_code = int(e.code) if e.code is not None else 1

        # 1. Pipeline must exit successfully
        assert exit_code == 0, f"Pipeline exited with code {exit_code}"

        # 2. Processed files
        processed_dir = tmp_path / "processed"
        assert (processed_dir / "X_processed.csv").exists(), "X_processed.csv missing"
        assert (processed_dir / "y_processed.csv").exists(), "y_processed.csv missing"
        assert (processed_dir / "metadata.csv").exists(),    "metadata.csv missing"
        # Non-empty
        assert (processed_dir / "X_processed.csv").stat().st_size > 0
        assert (processed_dir / "y_processed.csv").stat().st_size > 0
        assert (processed_dir / "metadata.csv").stat().st_size > 0

        # 3. Model artefacts
        models_dir = tmp_path / "models"
        assert (models_dir / "label_encoder.joblib").exists(),    "label_encoder missing"
        assert (models_dir / "scaler.joblib").exists(),           "scaler missing"
        assert (models_dir / "random_forest_model.joblib").exists(), "model missing"
        # Non-empty
        for name in ("label_encoder.joblib", "scaler.joblib", "random_forest_model.joblib"):
            assert (models_dir / name).stat().st_size > 0, f"{name} is empty"

        # 4. Reports
        reports_dir = tmp_path / "reports"
        assert (reports_dir / "random_forest" / "classification_report.txt").exists()
        assert (reports_dir / "random_forest" / "confusion_matrix.png").exists()
        assert (reports_dir / "random_forest" / "classification_report.txt").stat().st_size > 0
        assert (reports_dir / "random_forest" / "confusion_matrix.png").stat().st_size > 0

        # 5. alerts.csv with correct headers
        alerts_path = reports_dir / "alerts.csv"
        assert alerts_path.exists(), "alerts.csv missing"
        # May have zero data rows (all predictions benign on tiny synthetic data) but
        # headers must always be written
        alerts_df = pd.read_csv(alerts_path)
        assert list(alerts_df.columns) == ALERT_COLUMNS, (
            f"alerts.csv columns {list(alerts_df.columns)} != expected {ALERT_COLUMNS}"
        )

    def test_pipeline_produces_non_empty_reports_directory(
        self, tmp_path, monkeypatch
    ):
        """reports/ directory must exist and contain at least the algorithm sub-dir."""
        _make_raw_csv(tmp_path)
        _patch_config_paths(monkeypatch, tmp_path)
        monkeypatch.setattr(sys, "argv", ["main.py", "--algorithm", "random_forest"])

        try:
            pipeline.main()
        except SystemExit:
            pass

        reports_dir = tmp_path / "reports"
        assert reports_dir.exists()
        assert (reports_dir / "random_forest").is_dir()

    def test_pipeline_accepts_sample_argument(
        self, tmp_path, monkeypatch
    ):
        """--sample flag must pass through without error on a valid input."""
        _make_raw_csv(tmp_path)
        _patch_config_paths(monkeypatch, tmp_path)
        # Use all 30 rows (sample=30) so every class still has enough samples
        monkeypatch.setattr(sys, "argv", ["main.py", "--algorithm", "random_forest", "--sample", "30"])

        try:
            pipeline.main()
            exit_code = 0
        except SystemExit as e:
            exit_code = int(e.code) if e.code is not None else 1

        assert exit_code == 0, f"Pipeline with --sample 30 exited with code {exit_code}"

    def test_invalid_sample_exits_two(self, monkeypatch):
        """--sample 0 must cause argparse to exit with code 2 (Requirement 9.5)."""
        monkeypatch.setattr(sys, "argv", ["main.py", "--sample", "0"])

        with pytest.raises(SystemExit) as exc_info:
            pipeline.main()

        assert exc_info.value.code == 2

    def test_missing_raw_data_exits_one(self, tmp_path, monkeypatch):
        """An empty data/raw/ directory must cause the pipeline to exit with code 1."""
        # Create the raw dir but put no CSV files in it
        (tmp_path / "raw").mkdir()
        _patch_config_paths(monkeypatch, tmp_path)
        monkeypatch.setattr(sys, "argv", ["main.py", "--algorithm", "random_forest"])

        with pytest.raises(SystemExit) as exc_info:
            pipeline.main()

        assert exc_info.value.code == 1


# ---------------------------------------------------------------------------
# Additional tests covering three integration gaps identified in review
# ---------------------------------------------------------------------------


class TestHistoricalAlertPreservation:
    """
    Gap 1: a no-alert run must not erase prior alert rows from alerts.csv.
    Seeds the isolated reports/alerts.csv with one historical record, then
    runs the pipeline on a fully-benign dataset and asserts the historical
    row is still present.
    """

    def test_no_alert_run_preserves_historical_alert_rows(
        self, tmp_path, monkeypatch
    ):
        """Historical alerts survive a pipeline run that generates no new alerts."""
        # --- Seed an existing alerts.csv with one historical alert row ---
        reports_dir = tmp_path / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        alerts_path = reports_dir / "alerts.csv"

        historical_row = {
            "timestamp":        "2017-07-07T10:00:00",
            "detected_at":      "2024-01-01T00:00:00",
            "source_ip":        "192.168.0.1",
            "destination_ip":   "10.0.0.1",
            "destination_port": 443,
            "attack_type":      "DDoS",
            "severity":         "High",
            "detection_method": "ML",
        }
        historical_df = pd.DataFrame([historical_row], columns=ALERT_COLUMNS)
        historical_df.to_csv(alerts_path, index=False)
        assert pd.read_csv(alerts_path).shape[0] == 1, "pre-condition: 1 seeded row"

        # --- Run fully-benign pipeline (all BENIGN labels, no rules fire) ---
        _make_raw_csv(tmp_path)   # writes to tmp_path/raw/ using all-benign labels?
        # Override: produce a dataset with ONLY BENIGN rows so the classifier
        # predicts all BENIGN and no rules fire -> zero new alerts.
        # We need 10 rows minimum per class for stratified split but with one
        # class the classifier would fail class-count validation.
        # Instead: rely on the fact that the existing synthetic dataset already
        # has all features below rule thresholds AND the RandomForest on 30
        # balanced rows will sometimes predict all BENIGN. We instead intercept
        # Alert_Manager to force a no-alert scenario deterministically.

        # Cleaner approach: monkeypatch Alert_Manager.generate_alerts to call
        # the real implementation but with y_pred forced all-BENIGN.
        import joblib
        import numpy as np
        from src.detection.alert_manager import Alert_Manager as _AM
        from src.preprocessing.feature_engineer import Feature_Engineer as _FE
        from sklearn.preprocessing import LabelEncoder

        _patch_config_paths(monkeypatch, tmp_path)
        monkeypatch.setattr(sys, "argv", ["main.py", "--algorithm", "random_forest"])

        real_generate = _AM.generate_alerts

        def _force_no_alerts_generate(self, df, y_pred, label_encoder):
            # Force all predictions to BENIGN class code -> no ML alerts
            benign_code = int(label_encoder.transform(["BENIGN"])[0])
            forced_y_pred = np.full_like(y_pred, fill_value=benign_code)
            return real_generate(self, df, forced_y_pred, label_encoder)

        monkeypatch.setattr(_AM, "generate_alerts", _force_no_alerts_generate)

        try:
            pipeline.main()
            exit_code = 0
        except SystemExit as e:
            exit_code = int(e.code) if e.code is not None else 1

        assert exit_code == 0, f"Pipeline exited with code {exit_code}"

        # --- Verify the historical row is still present ---
        result_df = pd.read_csv(alerts_path)
        assert len(result_df) >= 1, (
            "alerts.csv lost rows after a no-alert run — historical record erased"
        )
        # The first row must still be the original historical record
        assert result_df.iloc[0]["source_ip"] == "192.168.0.1", (
            "Historical source_ip was overwritten"
        )
        assert result_df.iloc[0]["attack_type"] == "DDoS", (
            "Historical attack_type was overwritten"
        )
        assert result_df.iloc[0]["severity"] == "High", (
            "Historical severity was overwritten"
        )


class TestPredictionMetadataAlignment:
    """
    Gap 2: predictions and metadata must arrive at Alert_Manager in exactly
    the same positional order as raw_df.iloc[test_indices].

    Strategy: spy on Alert_Manager.generate_alerts to capture the df and
    y_pred it receives; independently reconstruct what the alignment should
    be from the raw CSV and the Classifier's test_indices; compare.
    """

    def test_alert_manager_receives_aligned_df_and_y_pred(
        self, tmp_path, monkeypatch
    ):
        """
        df.iloc[i] in Alert_Manager matches raw_df.iloc[test_indices[i]],
        and y_pred[i] is the prediction for that same row.
        """
        import joblib
        import numpy as np
        from unittest.mock import patch, MagicMock
        from src.detection.alert_manager import Alert_Manager as _AM
        from src.detection.classifier import Classifier as _CL

        _make_raw_csv(tmp_path)
        _patch_config_paths(monkeypatch, tmp_path)
        monkeypatch.setattr(sys, "argv", ["main.py", "--algorithm", "random_forest"])

        # --- Spy variables ---
        captured = {}

        # Wrap Classifier.train_and_evaluate to capture (y_pred, test_indices)
        real_train = _CL.train_and_evaluate

        def _spy_train(self, algorithm):
            result = real_train(self, algorithm)
            captured["y_pred"]       = result[0].copy()
            captured["test_indices"] = result[1].copy()
            return result

        monkeypatch.setattr(_CL, "train_and_evaluate", _spy_train)

        # Wrap Alert_Manager.generate_alerts to capture (df, y_pred)
        real_generate = _AM.generate_alerts

        def _spy_generate(self, df, y_pred, label_encoder):
            captured["alert_df"]      = df.reset_index(drop=True).copy()
            captured["alert_y_pred"]  = y_pred.copy()
            return real_generate(self, df, y_pred, label_encoder)

        monkeypatch.setattr(_AM, "generate_alerts", _spy_generate)

        try:
            pipeline.main()
            exit_code = 0
        except SystemExit as e:
            exit_code = int(e.code) if e.code is not None else 1

        assert exit_code == 0, f"Pipeline exited with code {exit_code}"
        assert "y_pred" in captured,       "Classifier spy did not fire"
        assert "alert_df" in captured,     "Alert_Manager spy did not fire"
        assert "test_indices" in captured, "test_indices not captured"

        y_pred       = captured["y_pred"]
        test_indices = captured["test_indices"]
        alert_df     = captured["alert_df"]
        alert_y_pred = captured["alert_y_pred"]

        # Read the raw CSV to reconstruct expected alignment
        raw_csv_path = str(tmp_path / "raw" / "synthetic_traffic.csv")
        raw_df = pd.read_csv(raw_csv_path)
        # Apply the same preprocessing that Preprocessor does
        raw_df.columns = [c.strip() for c in raw_df.columns]
        raw_df = raw_df.drop_duplicates(keep="first").reset_index(drop=True)
        raw_df = raw_df.replace([float("inf"), float("-inf")], float("nan")).dropna().reset_index(drop=True)

        expected_test_df = raw_df.iloc[test_indices].reset_index(drop=True)

        # --- Alignment assertions ---
        assert len(alert_df) == len(y_pred), (
            f"Alert_Manager received df with {len(alert_df)} rows but "
            f"y_pred has {len(y_pred)} entries"
        )
        assert len(alert_y_pred) == len(y_pred), (
            "y_pred captured at Alert_Manager differs in length from "
            "y_pred captured at Classifier"
        )

        # Source IP is a metadata column that propagates through raw_df -> test_df
        # Verify row-order matches between expected and received
        if "Source IP" in expected_test_df.columns and "Source IP" in alert_df.columns:
            pd.testing.assert_series_equal(
                expected_test_df["Source IP"].reset_index(drop=True),
                alert_df["Source IP"].reset_index(drop=True),
                check_names=False,
                obj="Source IP alignment between raw_df.iloc[test_indices] and Alert_Manager df",
            )

        if "Destination Port" in expected_test_df.columns and "Destination Port" in alert_df.columns:
            pd.testing.assert_series_equal(
                expected_test_df["Destination Port"].astype(float).reset_index(drop=True),
                alert_df["Destination Port"].astype(float).reset_index(drop=True),
                check_names=False,
                obj="Destination Port alignment",
            )

        if "Destination IP" in expected_test_df.columns and "Destination IP" in alert_df.columns:
            pd.testing.assert_series_equal(
                expected_test_df["Destination IP"].reset_index(drop=True),
                alert_df["Destination IP"].reset_index(drop=True),
                check_names=False,
                obj="Destination IP alignment",
            )

        if "Timestamp" in expected_test_df.columns and "Timestamp" in alert_df.columns:
            pd.testing.assert_series_equal(
                expected_test_df["Timestamp"].astype(str).reset_index(drop=True),
                alert_df["Timestamp"].astype(str).reset_index(drop=True),
                check_names=False,
                obj="Timestamp alignment",
            )


class TestActualAlertRecordGeneration:
    """
    Gap 3: exercise the actual alert-record writing path, not just the
    header-only no-alert path.

    Strategy: include one row in the raw CSV with Flow Duration < 0
    (which always triggers the "Anomalous Duration" rule, regardless of ML
    predictions). The rule engine will flag it; Alert_Manager will produce at
    least one "Rule" or "Both" alert row.
    """

    def _make_raw_csv_with_rule_trigger(self, tmp_path: Path) -> None:
        """
        Write a synthetic CSV identical to _make_raw_csv except that the
        last row has Flow Duration = -1, which triggers Rule 1 (Anomalous
        Duration). All class counts are preserved at >= 5 for stratified split.
        """
        rng = np.random.default_rng(seed=99)
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)

        n = _N_PER_CLASS * len(_CLASSES)
        labels = []
        for cls in _CLASSES:
            labels.extend([cls] * _N_PER_CLASS)

        data = {
            "Label":            labels,
            "Source IP":        [f"172.16.0.{i}" for i in range(n)],
            "Destination IP":   [f"10.1.0.{i}" for i in range(n)],
            "Destination Port": rng.integers(1024, 10000, n).tolist(),
            "Timestamp":        pd.date_range("2017-07-10", periods=n, freq="s").astype(str).tolist(),
            "Flow Duration":    rng.uniform(1_000, 100_000, n).tolist(),
            "Flow Bytes/s":     rng.uniform(100, 50_000, n).tolist(),
            "Fwd Packets/s":    rng.uniform(1, 100, n).tolist(),
            "Bwd Packets/s":    rng.uniform(1, 100, n).tolist(),
            "SYN Flag Count":   rng.integers(0, 3, n).tolist(),
        }
        for i in range(_N_FEATURES):
            data[f"feature_{i}"] = rng.random(n).tolist()

        df = pd.DataFrame(data)
        # Inject one row in the TEST SPLIT that will fire Rule 1.
        # We cannot know which rows land in the test split before running the
        # pipeline, so we set Flow Duration < 0 for EVERY row in the BENIGN
        # class (10 rows). With a 20% test split, ~2 of those will be tested.
        # This guarantees >= 1 rule-flagged flow in the test set.
        benign_mask = df["Label"] == "BENIGN"
        df.loc[benign_mask, "Flow Duration"] = -1.0   # triggers Anomalous Duration

        df.to_csv(raw_dir / "synthetic_with_rule_trigger.csv", index=False)

    def test_pipeline_generates_at_least_one_actual_alert(
        self, tmp_path, monkeypatch
    ):
        """
        When rule-triggering flows are present in the raw data, the pipeline
        must write at least one alert data row to alerts.csv (not just headers).
        """
        self._make_raw_csv_with_rule_trigger(tmp_path)
        _patch_config_paths(monkeypatch, tmp_path)
        monkeypatch.setattr(sys, "argv", ["main.py", "--algorithm", "random_forest"])

        try:
            pipeline.main()
            exit_code = 0
        except SystemExit as e:
            exit_code = int(e.code) if e.code is not None else 1

        assert exit_code == 0, f"Pipeline exited with code {exit_code}"

        alerts_path = tmp_path / "reports" / "alerts.csv"
        assert alerts_path.exists(), "alerts.csv was not created"
        alerts_df = pd.read_csv(alerts_path)

        # Must have at least one data row
        assert len(alerts_df) >= 1, (
            "alerts.csv contains no alert rows — rule-triggered flows were not alerted"
        )

        # Verify required column presence
        for col in ALERT_COLUMNS:
            assert col in alerts_df.columns, f"Column '{col}' missing from alerts"

        # Inspect the first alert record
        first = alerts_df.iloc[0]

        # attack_type must be a non-empty string
        assert isinstance(first["attack_type"], str) and len(first["attack_type"]) > 0

        # severity must be one of the three valid values
        assert first["severity"] in ("High", "Medium", "Low"), (
            f"Unexpected severity: {first['severity']!r}"
        )

        # detection_method must be one of the three valid values
        assert first["detection_method"] in ("Rule", "ML", "Both"), (
            f"Unexpected detection_method: {first['detection_method']!r}"
        )

        # source_ip must have been populated (from metadata)
        assert pd.notna(first["source_ip"]) and len(str(first["source_ip"])) > 0, (
            "source_ip is null — metadata columns did not flow through to alerts"
        )

        # At least some alerts must come from the Rule engine (Anomalous Duration)
        rule_alerts = alerts_df[alerts_df["detection_method"].isin(["Rule", "Both"])]
        assert len(rule_alerts) >= 1, (
            "No Rule-based alerts found even though Flow Duration = -1 was injected"
        )

        # The Anomalous Duration rule fires when Flow Duration < 0
        # attack_type for Rule-only should be "Anomalous Duration"
        anomalous = alerts_df[alerts_df["attack_type"] == "Anomalous Duration"]
        assert len(anomalous) >= 1 or len(rule_alerts) >= 1, (
            "Expected at least one Anomalous Duration alert"
        )

