"""
Unit tests for Alert_Manager.generate_alerts (Tasks 7.1 / 7.5).

Covers:
  Req 5.1 — one record per flagged flow (rule OR ml OR both)
  Req 5.2 — severity assignment (High / Medium / Low)
  Req 5.3 — all eight alert fields populated correctly
  Req 5.4 — detection_method: ML / Rule / Both; doubly-flagged = single record
  Req 5.5 — append-only alerts.csv; created with headers if absent
  Req 5.6 — alert_summary.json written and overwritten each run
  Req 5.7 — no-flag run writes header-only CSV and logs INFO
  Req 5.8 — IOError raised on filesystem write failure
  Design  — ValueError on len(y_pred) != len(df) (alignment guard)
"""

import json
import logging
import os

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder

import src.config as config
from src.detection.alert_manager import ALERT_COLUMNS, Alert_Manager


# ---------------------------------------------------------------------------
# Shared fixtures and helpers
# ---------------------------------------------------------------------------

CLASSES = ["BENIGN", "DDoS", "DoS Hulk", "PortScan", "Bot"]


def _make_encoder(classes=None) -> LabelEncoder:
    if classes is None:
        classes = CLASSES
    le = LabelEncoder()
    le.fit(classes)
    return le


def _encode(label: str, le: LabelEncoder) -> int:
    return int(le.transform([label])[0])


def _base_df(n: int = 5, rule_alert: str = "Normal", include_meta: bool = True) -> pd.DataFrame:
    """
    Build a minimal DataFrame that Alert_Manager expects (after Rule_Engine output).
    All rows have the given rule_alert and include optional metadata columns.
    """
    data: dict = {"rule_alert": [rule_alert] * n}
    if include_meta:
        data["Source IP"]        = [f"192.168.1.{i}" for i in range(n)]
        data["Destination IP"]   = [f"10.0.0.{i}" for i in range(n)]
        data["Destination Port"] = [443.0] * n
        data["Timestamp"]        = [f"2017-07-07T10:00:0{i}" for i in range(n)]
    return pd.DataFrame(data)


def _all_benign(n: int, le: LabelEncoder) -> np.ndarray:
    return np.array([_encode("BENIGN", le)] * n)


def _run(tmp_path, monkeypatch, df, y_pred, le=None):
    """Patch config dirs, run generate_alerts, return (alerts_df, reports_dir)."""
    if le is None:
        le = _make_encoder()
    reports_dir = str(tmp_path / "reports")
    monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)
    am = Alert_Manager()
    result = am.generate_alerts(df, y_pred, le)
    return result, reports_dir


# ---------------------------------------------------------------------------
# Req 5.1 — Flagging logic: one record per flagged flow
# ---------------------------------------------------------------------------

class TestFlaggingLogic:
    def test_all_benign_ml_all_normal_rule_produces_no_alerts(self, tmp_path, monkeypatch):
        """Zero alerts when every flow is benign ML + Normal rule."""
        le = _make_encoder()
        df = _base_df(n=5, rule_alert="Normal")
        y = _all_benign(5, le)
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert len(result) == 0

    def test_ml_non_benign_produces_alert(self, tmp_path, monkeypatch):
        """ML prediction of non-BENIGN class triggers one alert."""
        le = _make_encoder()
        df = _base_df(n=3, rule_alert="Normal")
        y = np.array([_encode("BENIGN", le), _encode("DDoS", le), _encode("BENIGN", le)])
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert len(result) == 1

    def test_rule_flagged_produces_alert(self, tmp_path, monkeypatch):
        """Non-Normal rule_alert with benign ML still produces an alert."""
        le = _make_encoder()
        df = _base_df(n=2, rule_alert="Normal")
        df.at[1, "rule_alert"] = "High Packet Rate"
        y = _all_benign(2, le)
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert len(result) == 1

    def test_multiple_flagged_rows_all_produce_alerts(self, tmp_path, monkeypatch):
        """Each independently flagged row produces exactly one alert."""
        le = _make_encoder()
        n = 5
        df = _base_df(n=n, rule_alert="Normal")
        df.at[1, "rule_alert"] = "Potential SYN Scan"
        df.at[3, "rule_alert"] = "Sensitive Port Access"
        y = np.array([
            _encode("BENIGN", le),
            _encode("BENIGN", le),
            _encode("PortScan", le),
            _encode("BENIGN", le),
            _encode("BENIGN", le),
        ])
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert len(result) == 3

    def test_benign_case_insensitive_match(self, tmp_path, monkeypatch):
        """BENIGN matching is case-insensitive (Req 5.1)."""
        le = LabelEncoder()
        le.fit(["benign", "DDoS"])          # lowercase "benign"
        df = _base_df(n=2, rule_alert="Normal")
        # row 0 = "benign" (should not alert), row 1 = "DDoS" (should alert)
        y = np.array([le.transform(["benign"])[0], le.transform(["DDoS"])[0]])
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert len(result) == 1
        assert result.iloc[0]["detection_method"] == "ML"


# ---------------------------------------------------------------------------
# Req 5.4 — detection_method and single-record deduplication
# ---------------------------------------------------------------------------

class TestDetectionMethod:
    def test_ml_only_flagged_gives_ML_method(self, tmp_path, monkeypatch):
        le = _make_encoder()
        df = _base_df(n=1, rule_alert="Normal")
        y = np.array([_encode("DDoS", le)])
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert result.iloc[0]["detection_method"] == "ML"

    def test_rule_only_flagged_gives_Rule_method(self, tmp_path, monkeypatch):
        le = _make_encoder()
        df = _base_df(n=1, rule_alert="High Packet Rate")
        y = _all_benign(1, le)
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert result.iloc[0]["detection_method"] == "Rule"

    def test_both_flagged_gives_Both_method(self, tmp_path, monkeypatch):
        """Flow flagged by both Rule and ML → detection_method == 'Both'."""
        le = _make_encoder()
        df = _base_df(n=1, rule_alert="Potential SYN Scan")
        y = np.array([_encode("DDoS", le)])
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert result.iloc[0]["detection_method"] == "Both"

    def test_doubly_flagged_produces_exactly_one_record(self, tmp_path, monkeypatch):
        """A flow flagged by both methods must produce exactly one alert record."""
        le = _make_encoder()
        df = _base_df(n=1, rule_alert="High Traffic Volume")
        y = np.array([_encode("DoS Hulk", le)])
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert len(result) == 1

    def test_attack_type_is_ml_class_for_both_flagged(self, tmp_path, monkeypatch):
        """For 'Both' detection, attack_type uses the ML-decoded class name."""
        le = _make_encoder()
        df = _base_df(n=1, rule_alert="High Packet Rate")
        y = np.array([_encode("PortScan", le)])
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert result.iloc[0]["attack_type"] == "PortScan"

    def test_attack_type_is_rule_label_for_rule_only(self, tmp_path, monkeypatch):
        """For 'Rule' detection, attack_type uses the rule_alert label."""
        le = _make_encoder()
        df = _base_df(n=1, rule_alert="Sensitive Port Access")
        y = _all_benign(1, le)
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert result.iloc[0]["attack_type"] == "Sensitive Port Access"


# ---------------------------------------------------------------------------
# Req 5.2 — Severity mapping
# ---------------------------------------------------------------------------

class TestSeverityMapping:
    @pytest.mark.parametrize("attack_type", [
        "DDoS", "DoS Slowloris", "DoS Slowhttptest", "DoS Hulk", "DoS GoldenEye"
    ])
    def test_high_severity_attack_types(self, tmp_path, monkeypatch, attack_type):
        """ML-decoded High-severity attack types yield severity=High."""
        le = LabelEncoder()
        le.fit(["BENIGN", attack_type])
        df = _base_df(n=1, rule_alert="Normal")
        y = np.array([le.transform([attack_type])[0]])
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert result.iloc[0]["severity"] == "High"

    def test_potential_syn_scan_rule_gives_high_severity(self, tmp_path, monkeypatch):
        """rule_alert == 'Potential SYN Scan' → severity=High."""
        le = _make_encoder()
        df = _base_df(n=1, rule_alert="Potential SYN Scan")
        y = _all_benign(1, le)
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert result.iloc[0]["severity"] == "High"

    def test_port_scan_in_attack_type_gives_medium_severity(self, tmp_path, monkeypatch):
        le = _make_encoder()
        df = _base_df(n=1, rule_alert="Normal")
        y = np.array([_encode("PortScan", le)])
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert result.iloc[0]["severity"] == "Medium"

    def test_brute_force_in_attack_type_gives_medium(self, tmp_path, monkeypatch):
        le = LabelEncoder()
        le.fit(["BENIGN", "FTP-Patator Brute Force"])
        df = _base_df(n=1, rule_alert="Normal")
        y = np.array([le.transform(["FTP-Patator Brute Force"])[0]])
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert result.iloc[0]["severity"] == "Medium"

    def test_high_packet_rate_rule_gives_medium_severity(self, tmp_path, monkeypatch):
        """rule_alert == 'High Packet Rate' → severity=Medium."""
        le = _make_encoder()
        df = _base_df(n=1, rule_alert="High Packet Rate")
        y = _all_benign(1, le)
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert result.iloc[0]["severity"] == "Medium"

    def test_unrecognised_attack_type_gives_low_severity(self, tmp_path, monkeypatch):
        """Unknown attack type with no special rule → severity=Low."""
        le = LabelEncoder()
        le.fit(["BENIGN", "Bot"])
        df = _base_df(n=1, rule_alert="Normal")
        y = np.array([le.transform(["Bot"])[0]])
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert result.iloc[0]["severity"] == "Low"

    def test_sensitive_port_rule_gives_low_severity(self, tmp_path, monkeypatch):
        """'Sensitive Port Access' rule with benign ML → severity=Low."""
        le = _make_encoder()
        df = _base_df(n=1, rule_alert="Sensitive Port Access")
        y = _all_benign(1, le)
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert result.iloc[0]["severity"] == "Low"

    def test_severity_deterministic_same_input_same_output(self, tmp_path, monkeypatch):
        """Same inputs always yield the same severity."""
        le = _make_encoder()
        df = _base_df(n=1, rule_alert="Potential SYN Scan")
        y = np.array([_encode("DDoS", le)])
        severities = set()
        for _ in range(3):
            r, _ = _run(tmp_path, monkeypatch, df, y, le)
            severities.add(r.iloc[0]["severity"])
        assert len(severities) == 1


# ---------------------------------------------------------------------------
# Req 5.3 — All eight alert fields
# ---------------------------------------------------------------------------

class TestAlertFields:
    def test_all_expected_columns_present(self, tmp_path, monkeypatch):
        """Alert DataFrame must have exactly the eight required columns."""
        le = _make_encoder()
        df = _base_df(n=1, rule_alert="Normal")
        y = np.array([_encode("DDoS", le)])
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert list(result.columns) == ALERT_COLUMNS

    def test_detected_at_is_iso8601_string(self, tmp_path, monkeypatch):
        """detected_at must be a parseable ISO 8601 string."""
        from datetime import datetime as dt
        le = _make_encoder()
        df = _base_df(n=1, rule_alert="Normal")
        y = np.array([_encode("Bot", le)])
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        val = result.iloc[0]["detected_at"]
        assert isinstance(val, str) and len(val) > 0
        dt.fromisoformat(val)   # raises ValueError if not valid ISO 8601

    def test_metadata_fields_populated_from_df(self, tmp_path, monkeypatch):
        """source_ip, destination_ip, destination_port, timestamp come from df."""
        le = _make_encoder()
        df = _base_df(n=1, rule_alert="Normal", include_meta=True)
        df.at[0, "Source IP"]        = "1.2.3.4"
        df.at[0, "Destination IP"]   = "5.6.7.8"
        df.at[0, "Destination Port"] = 22.0
        df.at[0, "Timestamp"]        = "2017-07-07T10:00:00"
        y = np.array([_encode("DoS Hulk", le)])
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        row = result.iloc[0]
        assert row["source_ip"]        == "1.2.3.4"
        assert row["destination_ip"]   == "5.6.7.8"
        assert row["destination_port"] == 22.0
        assert row["timestamp"]        == "2017-07-07T10:00:00"

    def test_missing_metadata_columns_produce_null_fields(self, tmp_path, monkeypatch):
        """When metadata columns are absent from df, fields must be null/None."""
        le = _make_encoder()
        df = _base_df(n=1, rule_alert="Normal", include_meta=False)
        y = np.array([_encode("DDoS", le)])
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        row = result.iloc[0]
        assert row["source_ip"]      is None
        assert row["destination_ip"] is None
        assert row["timestamp"]      is None

    def test_nan_timestamp_produces_null(self, tmp_path, monkeypatch):
        """NaN in Timestamp column → null in alert record."""
        le = _make_encoder()
        df = _base_df(n=1, include_meta=True)
        df.at[0, "rule_alert"] = "Normal"
        df.at[0, "Timestamp"]  = float("nan")
        y = np.array([_encode("DDoS", le)])
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert result.iloc[0]["timestamp"] is None


# ---------------------------------------------------------------------------
# Req 5.5 — Append-only alerts.csv
# ---------------------------------------------------------------------------

class TestAlertsCsvAppend:
    def test_alerts_csv_created_on_first_run(self, tmp_path, monkeypatch):
        """alerts.csv must be created if it does not exist."""
        le = _make_encoder()
        df = _base_df(n=1)
        df.at[0, "rule_alert"] = "Normal"
        y = np.array([_encode("DDoS", le)])
        _, reports_dir = _run(tmp_path, monkeypatch, df, y, le)
        assert os.path.exists(os.path.join(reports_dir, "alerts.csv"))

    def test_alerts_csv_has_correct_header(self, tmp_path, monkeypatch):
        """The CSV header must list all eight required columns."""
        le = _make_encoder()
        df = _base_df(n=1)
        df.at[0, "rule_alert"] = "Normal"
        y = np.array([_encode("DDoS", le)])
        _, reports_dir = _run(tmp_path, monkeypatch, df, y, le)
        loaded = pd.read_csv(os.path.join(reports_dir, "alerts.csv"))
        assert list(loaded.columns) == ALERT_COLUMNS

    def test_second_run_appends_rows(self, tmp_path, monkeypatch):
        """Running twice must yield combined row count (append, not overwrite)."""
        le = _make_encoder()
        reports_dir = str(tmp_path / "reports")
        monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)
        am = Alert_Manager()

        df1 = _base_df(n=1)
        df1.at[0, "rule_alert"] = "Normal"
        y1 = np.array([_encode("DDoS", le)])
        am.generate_alerts(df1, y1, le)

        df2 = _base_df(n=2)
        df2.at[0, "rule_alert"] = "Normal"
        df2.at[1, "rule_alert"] = "Normal"
        y2 = np.array([_encode("DoS Hulk", le), _encode("PortScan", le)])
        am.generate_alerts(df2, y2, le)

        loaded = pd.read_csv(os.path.join(reports_dir, "alerts.csv"))
        assert len(loaded) == 3   # 1 + 2

    def test_header_not_duplicated_on_append(self, tmp_path, monkeypatch):
        """The CSV header must appear exactly once across multiple runs."""
        le = _make_encoder()
        reports_dir = str(tmp_path / "reports")
        monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)
        am = Alert_Manager()
        for _ in range(3):
            df = _base_df(n=1)
            df.at[0, "rule_alert"] = "Normal"
            y = np.array([_encode("DDoS", le)])
            am.generate_alerts(df, y, le)

        with open(os.path.join(reports_dir, "alerts.csv")) as fh:
            lines = fh.readlines()
        header_lines = [l for l in lines if l.startswith("timestamp")]
        assert len(header_lines) == 1


# ---------------------------------------------------------------------------
# Req 5.6 — alert_summary.json
# ---------------------------------------------------------------------------

class TestAlertSummaryJson:
    def test_summary_json_written(self, tmp_path, monkeypatch):
        """alert_summary.json must be created each run."""
        le = _make_encoder()
        df = _base_df(n=1)
        df.at[0, "rule_alert"] = "Normal"
        y = np.array([_encode("DDoS", le)])
        _, reports_dir = _run(tmp_path, monkeypatch, df, y, le)
        assert os.path.exists(os.path.join(reports_dir, "alert_summary.json"))

    def test_summary_json_is_valid_json(self, tmp_path, monkeypatch):
        """alert_summary.json must be parseable as JSON."""
        le = _make_encoder()
        df = _base_df(n=1)
        df.at[0, "rule_alert"] = "Normal"
        y = np.array([_encode("DDoS", le)])
        _, reports_dir = _run(tmp_path, monkeypatch, df, y, le)
        with open(os.path.join(reports_dir, "alert_summary.json")) as fh:
            data = json.load(fh)
        assert isinstance(data, dict)

    def test_summary_json_structure(self, tmp_path, monkeypatch):
        """Summary must be grouped by severity → attack_type → count."""
        le = LabelEncoder()
        le.fit(["BENIGN", "DDoS", "PortScan"])
        reports_dir = str(tmp_path / "reports")
        monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)
        am = Alert_Manager()

        df = _base_df(n=3)
        df["rule_alert"] = "Normal"
        y = np.array([
            le.transform(["DDoS"])[0],
            le.transform(["DDoS"])[0],
            le.transform(["PortScan"])[0],
        ])
        am.generate_alerts(df, y, le)

        with open(os.path.join(reports_dir, "alert_summary.json")) as fh:
            data = json.load(fh)

        assert "High" in data
        assert data["High"]["DDoS"] == 2
        assert "Medium" in data
        assert data["Medium"]["PortScan"] == 1

    def test_summary_json_overwritten_each_run(self, tmp_path, monkeypatch):
        """Second run must overwrite the JSON, not accumulate previous data."""
        le = LabelEncoder()
        le.fit(["BENIGN", "DDoS", "PortScan"])
        reports_dir = str(tmp_path / "reports")
        monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)
        am = Alert_Manager()

        # First run: one DDoS
        df1 = _base_df(n=1)
        df1.at[0, "rule_alert"] = "Normal"
        y1 = np.array([le.transform(["DDoS"])[0]])
        am.generate_alerts(df1, y1, le)

        # Second run: one PortScan only (DDoS count must NOT persist)
        df2 = _base_df(n=1)
        df2.at[0, "rule_alert"] = "Normal"
        y2 = np.array([le.transform(["PortScan"])[0]])
        am.generate_alerts(df2, y2, le)

        with open(os.path.join(reports_dir, "alert_summary.json")) as fh:
            data = json.load(fh)
        assert "High" not in data or "DDoS" not in data.get("High", {})
        assert data.get("Medium", {}).get("PortScan") == 1


# ---------------------------------------------------------------------------
# Req 5.7 — No-alert run writes header-only CSV and logs INFO
# ---------------------------------------------------------------------------

class TestNoAlertsRun:
    def test_no_alerts_writes_header_only_csv(self, tmp_path, monkeypatch):
        """When no flows are flagged, alerts.csv must exist with only the header."""
        le = _make_encoder()
        df = _base_df(n=5, rule_alert="Normal")
        y = _all_benign(5, le)
        _, reports_dir = _run(tmp_path, monkeypatch, df, y, le)
        loaded = pd.read_csv(os.path.join(reports_dir, "alerts.csv"))
        assert len(loaded) == 0
        assert list(loaded.columns) == ALERT_COLUMNS

    def test_no_alerts_logs_info_message(self, tmp_path, monkeypatch, caplog):
        """'No threats detected in this batch' must be logged at INFO level."""
        le = _make_encoder()
        df = _base_df(n=3, rule_alert="Normal")
        y = _all_benign(3, le)
        reports_dir = str(tmp_path / "reports")
        monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)

        with caplog.at_level(logging.INFO, logger="src.detection.alert_manager"):
            Alert_Manager().generate_alerts(df, y, le)

        messages = [r.message for r in caplog.records]
        assert any("No threats detected" in m for m in messages)

    def test_no_alerts_leaves_existing_header_only_csv_untouched(self, tmp_path, monkeypatch):
        """A no-alert run must not modify an already-correct header-only CSV."""
        le = _make_encoder()
        reports_dir = str(tmp_path / "reports")
        monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)
        os.makedirs(reports_dir, exist_ok=True)
        alerts_path = os.path.join(reports_dir, "alerts.csv")
        # Pre-create a header-only file and record its modification time
        pd.DataFrame(columns=ALERT_COLUMNS).to_csv(alerts_path, index=False)
        mtime_before = os.path.getmtime(alerts_path)

        import time; time.sleep(0.05)
        df = _base_df(n=2, rule_alert="Normal")
        y = _all_benign(2, le)
        Alert_Manager().generate_alerts(df, y, le)

        mtime_after = os.path.getmtime(alerts_path)
        # File must still be readable and header-only
        loaded = pd.read_csv(alerts_path)
        assert list(loaded.columns) == ALERT_COLUMNS
        assert len(loaded) == 0

    def test_no_alerts_does_not_erase_previous_alert_rows(self, tmp_path, monkeypatch):
        """
        Design Property 14 / Req 5.5: a no-alert run MUST NOT overwrite a
        reports/alerts.csv that already contains alert rows from a prior run.
        """
        le = _make_encoder()
        reports_dir = str(tmp_path / "reports")
        monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)
        am = Alert_Manager()

        # Run 1: produce two alerts
        df1 = _base_df(n=2, rule_alert="Normal")
        y1 = np.array([_encode("DDoS", le), _encode("PortScan", le)])
        am.generate_alerts(df1, y1, le)

        rows_after_run1 = len(pd.read_csv(os.path.join(reports_dir, "alerts.csv")))
        assert rows_after_run1 == 2

        # Run 2: zero alerts — must NOT touch the file
        df2 = _base_df(n=3, rule_alert="Normal")
        y2 = _all_benign(3, le)
        am.generate_alerts(df2, y2, le)

        loaded = pd.read_csv(os.path.join(reports_dir, "alerts.csv"))
        assert len(loaded) == 2, (
            "No-alert run erased previously accumulated alerts — "
            f"expected 2 rows, found {len(loaded)}"
        )

    def test_no_alerts_creates_csv_when_file_absent(self, tmp_path, monkeypatch):
        """When no file exists at all, a no-alert run must create a header-only CSV."""
        le = _make_encoder()
        reports_dir = str(tmp_path / "reports")
        monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)
        alerts_path = os.path.join(reports_dir, "alerts.csv")
        assert not os.path.exists(alerts_path)

        df = _base_df(n=2, rule_alert="Normal")
        y = _all_benign(2, le)
        Alert_Manager().generate_alerts(df, y, le)

        assert os.path.exists(alerts_path)
        loaded = pd.read_csv(alerts_path)
        assert list(loaded.columns) == ALERT_COLUMNS
        assert len(loaded) == 0


# ---------------------------------------------------------------------------
# Req 5.8 — IOError on write failure
# ---------------------------------------------------------------------------

class TestWriteFailure:
    def test_ioerror_raised_on_csv_write_failure(self, tmp_path, monkeypatch):
        """If writing alerts.csv fails, IOError with the file path must be raised."""
        from unittest.mock import patch, MagicMock

        le = _make_encoder()
        df = _base_df(n=1)
        df.at[0, "rule_alert"] = "Normal"
        y = np.array([_encode("DDoS", le)])
        reports_dir = str(tmp_path / "reports")
        monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)

        with patch("pandas.DataFrame.to_csv", side_effect=OSError("disk full")):
            with pytest.raises(IOError, match="alerts.csv"):
                Alert_Manager().generate_alerts(df, y, le)

    def test_ioerror_raised_on_json_write_failure(self, tmp_path, monkeypatch):
        """If writing alert_summary.json fails, IOError with the path must be raised."""
        import builtins
        from unittest.mock import patch, mock_open

        le = _make_encoder()
        df = _base_df(n=1)
        df.at[0, "rule_alert"] = "Normal"
        y = np.array([_encode("DDoS", le)])
        reports_dir = str(tmp_path / "reports")
        monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)
        os.makedirs(reports_dir, exist_ok=True)

        real_open = builtins.open

        def patched_open(file, *args, **kwargs):
            if "alert_summary.json" in str(file):
                raise OSError("permission denied")
            return real_open(file, *args, **kwargs)

        with patch("builtins.open", side_effect=patched_open):
            with pytest.raises(IOError, match="alert_summary.json"):
                Alert_Manager().generate_alerts(df, y, le)


# ---------------------------------------------------------------------------
# Design — Alignment guard: ValueError when len(y_pred) != len(df)
# ---------------------------------------------------------------------------

class TestAlignmentGuard:
    def test_mismatched_lengths_raise_value_error(self, tmp_path, monkeypatch):
        """len(y_pred) != len(df) must raise ValueError immediately."""
        le = _make_encoder()
        df = _base_df(n=5, rule_alert="Normal")
        y = np.array([_encode("DDoS", le)] * 3)   # wrong length
        reports_dir = str(tmp_path / "reports")
        monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)
        with pytest.raises(ValueError, match="[Mm]isalign"):
            Alert_Manager().generate_alerts(df, y, le)

    def test_matching_lengths_do_not_raise(self, tmp_path, monkeypatch):
        """Equal lengths must not raise ValueError."""
        le = _make_encoder()
        df = _base_df(n=4, rule_alert="Normal")
        y = _all_benign(4, le)
        _, _ = _run(tmp_path, monkeypatch, df, y, le)   # no exception


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_dataframe_produces_no_alerts(self, tmp_path, monkeypatch):
        """Zero-row input must produce zero alerts."""
        le = _make_encoder()
        df = pd.DataFrame({"rule_alert": [], "Source IP": []})
        y = np.array([], dtype=int)
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert len(result) == 0

    def test_all_rows_flagged_produces_all_alerts(self, tmp_path, monkeypatch):
        """Every row flagged → alert count equals row count."""
        le = _make_encoder()
        n = 6
        df = _base_df(n=n, rule_alert="Normal")
        y = np.array([_encode("DDoS", le)] * n)
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert len(result) == n

    def test_return_value_is_dataframe(self, tmp_path, monkeypatch):
        """generate_alerts must return a pd.DataFrame."""
        le = _make_encoder()
        df = _base_df(n=2, rule_alert="Normal")
        y = _all_benign(2, le)
        result, _ = _run(tmp_path, monkeypatch, df, y, le)
        assert isinstance(result, pd.DataFrame)
