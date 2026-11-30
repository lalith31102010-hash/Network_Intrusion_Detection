# tests/live/test_live_rule_engine.py

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

from src.live.live_rule_engine import Live_Rule_Engine
from src.live.flow_tracker import SNAPSHOT_COLUMNS
import src.config as config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_snapshot(**overrides):
    """
    Build a minimal one-row snapshot DataFrame with all SNAPSHOT_COLUMNS.
    Keyword overrides set specific column values.
    """
    base = {col: 0.0 for col in SNAPSHOT_COLUMNS}
    base["Source IP"] = "1.1.1.1"
    base["Destination IP"] = "2.2.2.2"
    base["Destination Port"] = 80
    base["Source Port"] = 1234
    base["Protocol"] = 6
    base.update(overrides)
    return pd.DataFrame([base])


# ---------------------------------------------------------------------------
# Basic behavior
# ---------------------------------------------------------------------------

class TestLiveRuleEngineBasic:

    def test_returns_dataframe(self):
        engine = Live_Rule_Engine()
        df = _make_snapshot()
        result = engine.analyze(df)
        assert isinstance(result, pd.DataFrame)

    def test_rule_alert_column_added(self):
        engine = Live_Rule_Engine()
        df = _make_snapshot()
        result = engine.analyze(df)
        assert "rule_alert" in result.columns

    def test_normal_flow_labeled_normal(self):
        engine = Live_Rule_Engine()
        df = _make_snapshot(
            **{"Flow Duration": 1_000_000, "Flow Bytes/s": 100.0,
               "Fwd Packets/s": 10.0, "Bwd Packets/s": 10.0,
               "SYN Flag Count": 0.0, "Destination Port": 8080}
        )
        result = engine.analyze(df)
        assert result.iloc[0]["rule_alert"] == "Normal"

    def test_original_dataframe_not_mutated(self):
        engine = Live_Rule_Engine()
        df = _make_snapshot()
        cols_before = list(df.columns)
        engine.analyze(df)
        assert list(df.columns) == cols_before
        assert "rule_alert" not in df.columns

    def test_all_input_rows_preserved(self):
        engine = Live_Rule_Engine()
        rows = [_make_snapshot().iloc[0].to_dict() for _ in range(5)]
        df = pd.DataFrame(rows)
        result = engine.analyze(df)
        assert len(result) == 5

    def test_index_preserved(self):
        engine = Live_Rule_Engine()
        df = _make_snapshot()
        df.index = [42]
        result = engine.analyze(df)
        assert list(result.index) == [42]


# ---------------------------------------------------------------------------
# Empty input
# ---------------------------------------------------------------------------

class TestEmptyInput:

    def test_empty_snapshot_returns_empty_with_rule_alert(self):
        engine = Live_Rule_Engine()
        empty = pd.DataFrame(columns=SNAPSHOT_COLUMNS)
        result = engine.analyze(empty)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0
        assert "rule_alert" in result.columns

    def test_empty_snapshot_does_not_raise(self):
        engine = Live_Rule_Engine()
        empty = pd.DataFrame(columns=SNAPSHOT_COLUMNS)
        engine.analyze(empty)  # must not raise


# ---------------------------------------------------------------------------
# Missing columns -> zero substitution
# ---------------------------------------------------------------------------

class TestMissingColumns:

    def test_missing_rule_engine_col_zero_padded(self, caplog):
        import logging
        engine = Live_Rule_Engine()
        # Build snapshot without SYN Flag Count
        cols_without_syn = [c for c in SNAPSHOT_COLUMNS if c != "SYN Flag Count"]
        df = pd.DataFrame([{col: 0.0 for col in cols_without_syn}])
        df["Source IP"] = "1.1.1.1"
        df["Destination IP"] = "2.2.2.2"

        with caplog.at_level(logging.WARNING, logger="src.live.live_rule_engine"):
            result = engine.analyze(df)

        assert "rule_alert" in result.columns
        assert "SYN Flag Count" in caplog.text

    def test_original_snapshot_missing_col_not_added(self):
        engine = Live_Rule_Engine()
        cols_without_syn = [c for c in SNAPSHOT_COLUMNS if c != "SYN Flag Count"]
        df = pd.DataFrame([{col: 0.0 for col in cols_without_syn}])
        df["Source IP"] = "1.1.1.1"
        df["Destination IP"] = "2.2.2.2"
        engine.analyze(df)
        assert "SYN Flag Count" not in df.columns  # original untouched

    def test_all_rule_engine_cols_missing_still_returns_result(self):
        engine = Live_Rule_Engine()
        # Minimal dataframe with none of the Rule_Engine columns
        df = pd.DataFrame([{"Source IP": "1.1.1.1", "Destination IP": "2.2.2.2"}])
        result = engine.analyze(df)
        assert "rule_alert" in result.columns

    def test_pre_existing_rule_alert_overwritten(self):
        engine = Live_Rule_Engine()
        df = _make_snapshot()
        df["rule_alert"] = "OldLabel"
        result = engine.analyze(df)
        # apply_rules overwrites with freshly computed label
        assert result.iloc[0]["rule_alert"] != "OldLabel" or result.iloc[0]["rule_alert"] == "Normal"


# ---------------------------------------------------------------------------
# Rule triggering (uses real Rule_Engine thresholds from config)
# ---------------------------------------------------------------------------

class TestRuleTriggering:

    def test_high_traffic_volume_detected(self):
        engine = Live_Rule_Engine()
        # Flow Bytes/s > config.HIGH_TRAFFIC_BYTES_PER_SEC (1_000_000)
        df = _make_snapshot(**{"Flow Bytes/s": float(config.HIGH_TRAFFIC_BYTES_PER_SEC + 1)})
        result = engine.analyze(df)
        assert result.iloc[0]["rule_alert"] == "High Traffic Volume"

    def test_syn_scan_detected(self):
        engine = Live_Rule_Engine()
        df = _make_snapshot(**{
            "SYN Flag Count": float(config.SYN_FLAG_THRESHOLD + 1),
            "Flow Duration": float(config.SHORT_DURATION_THRESHOLD - 1),
        })
        result = engine.analyze(df)
        assert result.iloc[0]["rule_alert"] == "Potential SYN Scan"

    def test_sensitive_port_detected(self):
        engine = Live_Rule_Engine()
        df = _make_snapshot(**{"Destination Port": 22})
        result = engine.analyze(df)
        assert result.iloc[0]["rule_alert"] == "Sensitive Port Access"

    def test_high_packet_rate_fwd(self):
        engine = Live_Rule_Engine()
        df = _make_snapshot(**{"Fwd Packets/s": float(config.HIGH_PACKET_RATE + 1)})
        result = engine.analyze(df)
        assert result.iloc[0]["rule_alert"] == "High Packet Rate"

    def test_anomalous_negative_duration(self):
        engine = Live_Rule_Engine()
        df = _make_snapshot(**{"Flow Duration": -1.0})
        result = engine.analyze(df)
        assert result.iloc[0]["rule_alert"] == "Anomalous Duration"

    def test_multiple_rows_independent(self):
        engine = Live_Rule_Engine()
        df1 = _make_snapshot(**{"Flow Bytes/s": float(config.HIGH_TRAFFIC_BYTES_PER_SEC + 1)}).iloc[0].to_dict()
        df2 = _make_snapshot(**{"Flow Bytes/s": 10.0}).iloc[0].to_dict()
        df = pd.DataFrame([df1, df2])
        result = engine.analyze(df)
        assert result.iloc[0]["rule_alert"] == "High Traffic Volume"
        assert result.iloc[1]["rule_alert"] == "Normal"
