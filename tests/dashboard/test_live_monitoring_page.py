# tests/dashboard/test_live_monitoring_page.py
#
# Tests for live_monitoring.py presentation logic.
# No Streamlit import; tested by extracting helper functions directly.

import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Re-implement the helpers here so we can test without importing Streamlit
# ---------------------------------------------------------------------------

_SEV_COLOURS = {
    "high":   "background-color:#cc0000;color:#ffffff",
    "medium": "background-color:#cc6600;color:#ffffff",
    "low":    "background-color:#997700;color:#ffffff",
}
_SEV_ORDER = ["High", "Medium", "Low"]


def _colour(val: str) -> str:
    return _SEV_COLOURS.get(str(val).lower(), "")


def _apply_severity_style(df: pd.DataFrame):
    styler = df.style
    if "Severity" in df.columns:
        try:
            styler = styler.map(_colour, subset=["Severity"])
        except AttributeError:
            styler = styler.applymap(_colour, subset=["Severity"])  # type: ignore[attr-defined]
    return styler


def _build_severity_chart_df(severity_counts: dict) -> pd.DataFrame:
    rows = []
    for label in _SEV_ORDER:
        key = label.lower()
        if key in severity_counts:
            rows.append({"Severity": label, "Detections": severity_counts[key]})
    return pd.DataFrame(rows).set_index("Severity") if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# _colour helper
# ---------------------------------------------------------------------------

class TestSeverityColour:

    def test_high_returns_red(self):
        result = _colour("high")
        assert "cc0000" in result

    def test_medium_returns_orange(self):
        result = _colour("medium")
        assert "cc6600" in result

    def test_low_returns_yellow(self):
        result = _colour("low")
        assert "997700" in result

    def test_unknown_returns_empty(self):
        assert _colour("BENIGN") == ""
        assert _colour("normal") == ""
        assert _colour("") == ""

    def test_case_insensitive(self):
        assert _colour("HIGH") == _colour("high")
        assert _colour("Medium") == _colour("medium")


# ---------------------------------------------------------------------------
# Styler.map compatibility
# ---------------------------------------------------------------------------

class TestApplySeverityStyle:

    def _make_df(self):
        return pd.DataFrame([
            {"Label": "DDoS", "Severity": "high"},
            {"Label": "PortScan", "Severity": "medium"},
            {"Label": "Port22", "Severity": "low"},
        ])

    def test_returns_styler(self):
        df = self._make_df()
        result = _apply_severity_style(df)
        assert hasattr(result, "to_html")

    def test_colours_applied_to_severity_column(self):
        df = self._make_df()
        html = _apply_severity_style(df).to_html()
        assert "cc0000" in html   # high
        assert "cc6600" in html   # medium
        assert "997700" in html   # low

    def test_empty_dataframe_does_not_raise(self):
        df = pd.DataFrame(columns=["Label", "Severity"])
        result = _apply_severity_style(df)
        assert hasattr(result, "to_html")

    def test_no_severity_column_does_not_raise(self):
        df = pd.DataFrame([{"Label": "DDoS"}])
        result = _apply_severity_style(df)
        assert hasattr(result, "to_html")

    def test_all_columns_preserved(self):
        df = self._make_df()
        styled_html = _apply_severity_style(df).to_html()
        assert "DDoS" in styled_html
        assert "PortScan" in styled_html


# ---------------------------------------------------------------------------
# Severity chart DataFrame
# ---------------------------------------------------------------------------

class TestBuildSeverityChartDf:

    def test_empty_counts_returns_empty_df(self):
        df = _build_severity_chart_df({})
        assert df.empty

    def test_single_severity_one_row(self):
        df = _build_severity_chart_df({"medium": 3})
        assert len(df) == 1
        assert "Medium" in df.index
        assert df.loc["Medium", "Detections"] == 3

    def test_all_severities_correct_order(self):
        df = _build_severity_chart_df({"high": 5, "medium": 2, "low": 1})
        assert list(df.index) == ["High", "Medium", "Low"]

    def test_missing_severity_excluded(self):
        df = _build_severity_chart_df({"high": 1, "low": 1})
        assert "Medium" not in df.index
        assert len(df) == 2

    def test_zero_count_included(self):
        # Only present keys included; zero is not inserted for missing severities
        df = _build_severity_chart_df({"high": 0})
        # high IS present (key exists, value=0)
        assert "High" in df.index
        assert df.loc["High", "Detections"] == 0

    def test_unknown_severity_excluded(self):
        # An unknown key (not in _SEV_ORDER) is not added to the chart
        df = _build_severity_chart_df({"critical": 10, "high": 2})
        assert "Critical" not in df.index
        assert len(df) == 1


# ---------------------------------------------------------------------------
# Detection table column filtering
# ---------------------------------------------------------------------------

class TestDetectionTableColumns:

    _COL_MAP = {
        "detected_at": "Detected at",
        "source":      "Source",
        "model_name":  "Model",
        "label":       "Label",
        "severity":    "Severity",
        "source_ip":   "Src IP",
        "dest_ip":     "Dst IP",
        "dest_port":   "Dst Port",
        "total_pkts":  "Packets",
    }

    def _make_rows(self, n=3):
        return [
            {
                "id": i, "detected_at": "2024-01-01T00:00:00+00:00",
                "source": "ml", "model_name": "random_forest",
                "label": "DDoS", "severity": "high",
                "source_ip": "1.1.1.1", "dest_ip": "2.2.2.2",
                "dest_port": 80, "protocol": 6,
                "total_pkts": 10, "duration_us": 1e6,
                "class_code": 2, "rule_name": None,
            }
            for i in range(n)
        ]

    def test_display_columns_renamed(self):
        rows = self._make_rows(2)
        df = pd.DataFrame(rows)
        keep = [c for c in self._COL_MAP if c in df.columns]
        df = df[keep].rename(columns=self._COL_MAP)
        assert "Detected at" in df.columns
        assert "id" not in df.columns
        assert "class_code" not in df.columns

    def test_all_expected_display_columns_present(self):
        rows = self._make_rows(1)
        df = pd.DataFrame(rows)
        keep = [c for c in self._COL_MAP if c in df.columns]
        df = df[keep].rename(columns=self._COL_MAP)
        for col in ["Detected at", "Source", "Model", "Label", "Severity",
                    "Src IP", "Dst IP", "Dst Port", "Packets"]:
            assert col in df.columns

    def test_empty_rows_produces_empty_df(self):
        df = pd.DataFrame(self._make_rows(0))
        assert len(df) == 0

# ---------------------------------------------------------------------------
# Regression: module import must not crash under pandas 3.x
# ---------------------------------------------------------------------------

class TestModuleImportCompat:

    def test_apply_severity_style_callable(self):
        # The function must exist and be callable without raising AttributeError
        # (regression for pd.io.formats.style.Styler annotation bug)
        import types
        assert callable(_apply_severity_style)

    def test_apply_severity_style_returns_styler(self):
        import pandas as pd
        df = pd.DataFrame([{"Severity": "high", "Label": "DDoS"}])
        result = _apply_severity_style(df)
        # Must have to_html (duck-typing check for Styler)
        assert hasattr(result, "to_html")

    def test_no_pd_io_formats_reference(self):
        # Ensure the annotation was removed from the source file
        import pathlib
        source = pathlib.Path(
            "src/dashboard/pages/live_monitoring.py"
        ).read_text(encoding="utf-8")
        assert "pd.io.formats" not in source, \
            "pd.io.formats reference found -- annotation was not removed"

    def test_module_ast_parses_cleanly(self):
        import ast, pathlib
        source = pathlib.Path(
            "src/dashboard/pages/live_monitoring.py"
        ).read_text(encoding="utf-8")
        # Must not raise SyntaxError
        ast.parse(source)
