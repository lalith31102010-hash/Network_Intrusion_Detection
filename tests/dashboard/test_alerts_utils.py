"""
Unit tests for src/dashboard/utils/alerts_utils.py (Task 12.1).

All tests target pure-Python functions -- no Streamlit server required.

Covers:
  Req 8.1  -- load_alerts returns a DataFrame with the eight required columns
  Req 8.2  -- get_distinct_values returns sorted unique values
  Req 8.3  -- build_severity_pie: title, non-empty figure
  Req 8.4  -- build_attack_type_bar: title, axis label, non-empty figure
  Req 8.5  -- apply_filters: correct rows, AND semantics
  Req 8.6  -- apply_filters returns empty DataFrame when no match
  Req 8.7  -- missing file / header-only file returns MSG_NO_ALERTS
  Design   -- message string constants match spec exactly
"""

import os

import pandas as pd
import pytest

import src.config as config
from src.detection.alert_manager import ALERT_COLUMNS
from src.dashboard.utils.alerts_utils import (
    MSG_NO_ALERTS,
    MSG_NO_MATCH,
    apply_filters,
    build_attack_type_bar,
    build_severity_pie,
    get_distinct_values,
    load_alerts,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_alerts_df(n: int = 6) -> pd.DataFrame:
    """Return a minimal alerts DataFrame with the eight required columns."""
    severities   = (["High", "Medium", "Low"] * 3)[:n]
    attack_types = (["DDoS", "PortScan", "Bot"] * 3)[:n]
    rows = {
        "timestamp":        [f"2017-07-07T10:00:0{i}" for i in range(n)],
        "detected_at":      [f"2024-01-01T00:00:0{i}" for i in range(n)],
        "source_ip":        [f"192.168.1.{i}" for i in range(n)],
        "destination_ip":   [f"10.0.0.{i}" for i in range(n)],
        "destination_port": [443] * n,
        "attack_type":      attack_types,
        "severity":         severities,
        "detection_method": ["ML"] * n,
    }
    return pd.DataFrame(rows)


def _write_alerts_csv(tmp_path, df: pd.DataFrame) -> str:
    """Write df to a temporary reports/alerts.csv and return reports_dir."""
    reports_dir = str(tmp_path / "reports")
    os.makedirs(reports_dir, exist_ok=True)
    df.to_csv(os.path.join(reports_dir, "alerts.csv"), index=False)
    return reports_dir


# ---------------------------------------------------------------------------
# Req 8.7 -- load_alerts: missing file and header-only file
# ---------------------------------------------------------------------------

class TestLoadAlerts:
    def test_missing_file_returns_no_alerts_message(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "REPORTS_DIR", str(tmp_path / "reports"))
        df, err = load_alerts()
        assert df is None
        assert err == MSG_NO_ALERTS

    def test_header_only_csv_returns_no_alerts_message(self, tmp_path, monkeypatch):
        reports_dir = _write_alerts_csv(tmp_path, pd.DataFrame(columns=ALERT_COLUMNS))
        monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)
        df, err = load_alerts()
        assert df is None
        assert err == MSG_NO_ALERTS

    def test_valid_csv_returns_dataframe_no_error(self, tmp_path, monkeypatch):
        reports_dir = _write_alerts_csv(tmp_path, _make_alerts_df())
        monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)
        df, err = load_alerts()
        assert err is None
        assert df is not None
        assert len(df) == 6

    def test_loaded_df_has_all_eight_columns(self, tmp_path, monkeypatch):
        reports_dir = _write_alerts_csv(tmp_path, _make_alerts_df())
        monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)
        df, _ = load_alerts()
        for col in ALERT_COLUMNS:
            assert col in df.columns, f"Column {col!r} missing from loaded DataFrame"

    def test_single_row_csv_is_not_treated_as_header_only(self, tmp_path, monkeypatch):
        reports_dir = _write_alerts_csv(tmp_path, _make_alerts_df(n=1))
        monkeypatch.setattr(config, "REPORTS_DIR", reports_dir)
        df, err = load_alerts()
        assert err is None
        assert len(df) == 1


# ---------------------------------------------------------------------------
# Req 8.2 -- get_distinct_values
# ---------------------------------------------------------------------------

class TestGetDistinctValues:
    def test_returns_sorted_unique_values(self):
        df = _make_alerts_df(n=6)
        result = get_distinct_values(df, "severity")
        assert result == sorted(result)
        assert set(result) == {"High", "Medium", "Low"}

    def test_absent_column_returns_empty_list(self):
        df = _make_alerts_df()
        assert get_distinct_values(df, "nonexistent") == []

    def test_no_duplicates_in_result(self):
        df = _make_alerts_df(n=6)   # 2 rows per class
        result = get_distinct_values(df, "attack_type")
        assert len(result) == len(set(result))


# ---------------------------------------------------------------------------
# Req 8.5, 8.6 -- apply_filters
# ---------------------------------------------------------------------------

class TestApplyFilters:
    def test_all_values_selected_returns_all_rows(self):
        df = _make_alerts_df(n=6)
        result = apply_filters(df, ["High", "Medium", "Low"], ["DDoS", "PortScan", "Bot"])
        assert len(result) == 6

    def test_severity_filter_selects_matching_rows(self):
        df = _make_alerts_df(n=6)
        result = apply_filters(df, ["High"], ["DDoS", "PortScan", "Bot"])
        assert (result["severity"] == "High").all()

    def test_attack_type_filter_selects_matching_rows(self):
        df = _make_alerts_df(n=6)
        result = apply_filters(df, ["High", "Medium", "Low"], ["DDoS"])
        assert (result["attack_type"] == "DDoS").all()

    def test_and_semantics_both_conditions_must_match(self):
        """Only rows matching BOTH severity AND attack_type are returned."""
        df = _make_alerts_df(n=6)
        # High severity + DDoS attack type
        result = apply_filters(df, ["High"], ["DDoS"])
        assert (result["severity"] == "High").all()
        assert (result["attack_type"] == "DDoS").all()

    def test_no_matching_rows_returns_empty_dataframe(self):
        """Req 8.6 -- empty result when no rows match the filter combination."""
        df = _make_alerts_df(n=6)
        result = apply_filters(df, ["High"], ["PortScan"])  # no High+PortScan combo
        assert len(result) == 0
        assert isinstance(result, pd.DataFrame)

    def test_empty_severity_selection_returns_empty(self):
        df = _make_alerts_df()
        result = apply_filters(df, [], ["DDoS", "PortScan", "Bot"])
        assert len(result) == 0

    def test_empty_attack_type_selection_returns_empty(self):
        df = _make_alerts_df()
        result = apply_filters(df, ["High", "Medium", "Low"], [])
        assert len(result) == 0

    def test_filtered_df_preserves_all_columns(self):
        df = _make_alerts_df()
        result = apply_filters(df, ["High"], ["DDoS", "PortScan", "Bot"])
        for col in ALERT_COLUMNS:
            assert col in result.columns

    def test_filter_resets_index(self):
        df = _make_alerts_df(n=6)
        result = apply_filters(df, ["High"], ["DDoS", "PortScan", "Bot"])
        assert list(result.index) == list(range(len(result)))


# ---------------------------------------------------------------------------
# Req 8.3 -- build_severity_pie
# ---------------------------------------------------------------------------

class TestBuildSeverityPie:
    def test_chart_title_exact(self):
        fig = build_severity_pie(_make_alerts_df())
        assert fig.layout.title.text == "Alert Distribution by Severity"

    def test_chart_has_data(self):
        fig = build_severity_pie(_make_alerts_df())
        assert len(fig.data) > 0

    def test_chart_values_match_severity_counts(self):
        df = _make_alerts_df(n=6)
        fig = build_severity_pie(df)
        # The pie chart should represent all three severity levels
        labels = list(fig.data[0].labels)
        assert "High" in labels
        assert "Medium" in labels
        assert "Low" in labels

    def test_single_severity_produces_valid_chart(self):
        df = _make_alerts_df(n=3)
        df["severity"] = "High"
        fig = build_severity_pie(df)
        assert fig.layout.title.text == "Alert Distribution by Severity"


# ---------------------------------------------------------------------------
# Req 8.4 -- build_attack_type_bar
# ---------------------------------------------------------------------------

class TestBuildAttackTypeBar:
    def test_chart_title_exact(self):
        fig = build_attack_type_bar(_make_alerts_df())
        assert fig.layout.title.text == "Alert Count by Attack Type"

    def test_chart_has_data(self):
        fig = build_attack_type_bar(_make_alerts_df())
        assert len(fig.data) > 0

    def test_x_axis_label(self):
        fig = build_attack_type_bar(_make_alerts_df())
        assert fig.layout.xaxis.title.text == "Attack Type"

    def test_y_axis_label(self):
        fig = build_attack_type_bar(_make_alerts_df())
        assert fig.layout.yaxis.title.text == "Count"

    def test_all_attack_types_represented(self):
        df = _make_alerts_df(n=6)
        fig = build_attack_type_bar(df)
        x_vals = list(fig.data[0].x)
        for at in ["DDoS", "PortScan", "Bot"]:
            assert at in x_vals

    def test_counts_correct(self):
        df = pd.DataFrame({
            "attack_type": ["DDoS"] * 3 + ["PortScan"] * 2,
            "severity": ["High"] * 5,
            "timestamp": [None] * 5,
            "detected_at": ["2024-01-01"] * 5,
            "source_ip": [None] * 5,
            "destination_ip": [None] * 5,
            "destination_port": [443] * 5,
            "detection_method": ["ML"] * 5,
        })
        fig = build_attack_type_bar(df)
        x_vals = list(fig.data[0].x)
        y_vals = list(fig.data[0].y)
        ddos_idx = x_vals.index("DDoS")
        assert y_vals[ddos_idx] == 3


# ---------------------------------------------------------------------------
# Design -- message string constants match spec exactly
# ---------------------------------------------------------------------------

class TestMessageConstants:
    def test_no_alerts_message(self):
        assert MSG_NO_ALERTS == "No alerts found. Run the detection pipeline first."

    def test_no_match_message(self):
        assert MSG_NO_MATCH == "No alerts match the selected filters."
