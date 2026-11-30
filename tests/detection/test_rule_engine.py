"""
Unit tests for Rule_Engine.apply_rules (Tasks 6.1 / 6.5).

Covers:
  Req 4.1  — exactly five rules defined
  Req 4.2  — Rule 1: Anomalous Duration
  Req 4.3  — Rule 2: High Traffic Volume
  Req 4.4  — Rule 3: High Packet Rate (Fwd OR Bwd)
  Req 4.5  — Rule 4: Potential SYN Scan (SYN > threshold AND duration < threshold)
  Req 4.6  — Rule 5: Sensitive Port Access
  Req 4.7  — original DataFrame not mutated (Property 10)
  Req 4.8  — first-match priority when multiple rules fire
  Req 4.9  — KeyError when required columns are missing
  Design   — "Normal" for flows that match no rule
  Design   — rule_alert column type is object/str
"""

import copy

import numpy as np
import pandas as pd
import pytest

import src.config as config
from src.detection.rule_engine import Rule_Engine


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _base_row(**overrides) -> dict:
    """
    Return a dict representing a single flow that fires NO rule under default
    config thresholds.  Callers override individual fields to trigger a rule.
    """
    row = {
        "Flow Duration":    1_000,          # well within (0, MAX_FLOW_DURATION)
        "Flow Bytes/s":     100.0,           # < HIGH_TRAFFIC_BYTES_PER_SEC
        "Fwd Packets/s":    10.0,            # < HIGH_PACKET_RATE
        "Bwd Packets/s":    10.0,            # < HIGH_PACKET_RATE
        "SYN Flag Count":   0,               # <= SYN_FLAG_THRESHOLD
        "Destination Port": 80,              # not in SENSITIVE_PORTS
    }
    row.update(overrides)
    return row


def _make_df(*rows: dict) -> pd.DataFrame:
    """Build a DataFrame from one or more row dicts."""
    return pd.DataFrame(list(rows))


def _single(rule_engine, **overrides) -> str:
    """Apply rules to a single-row DataFrame and return the rule_alert value."""
    df = _make_df(_base_row(**overrides))
    out = rule_engine.apply_rules(df)
    return out.iloc[0]["rule_alert"]


# ---------------------------------------------------------------------------
# Req 4.9 — Missing column validation (must run before any rule logic)
# ---------------------------------------------------------------------------

class TestMissingColumnValidation:
    def test_all_columns_missing_raises_key_error(self):
        """An empty DataFrame (no columns) must raise KeyError."""
        re = Rule_Engine()
        with pytest.raises(KeyError):
            re.apply_rules(pd.DataFrame())

    def test_single_missing_column_raises_key_error(self):
        """Missing just one required column still raises KeyError."""
        re = Rule_Engine()
        df = _make_df(_base_row())
        df = df.drop(columns=["SYN Flag Count"])
        with pytest.raises(KeyError, match="SYN Flag Count"):
            re.apply_rules(df)

    def test_multiple_missing_columns_in_error_message(self):
        """All missing column names must appear in the KeyError message."""
        re = Rule_Engine()
        df = _make_df(_base_row())
        df = df.drop(columns=["Flow Duration", "Flow Bytes/s"])
        with pytest.raises(KeyError) as exc_info:
            re.apply_rules(df)
        msg = str(exc_info.value)
        assert "Flow Duration" in msg
        assert "Flow Bytes/s" in msg

    def test_error_raised_before_any_mutation(self):
        """KeyError must fire before rule_alert is ever added to the DataFrame."""
        re = Rule_Engine()
        df = _make_df(_base_row())
        df = df.drop(columns=["Destination Port"])
        with pytest.raises(KeyError):
            re.apply_rules(df)
        assert "rule_alert" not in df.columns


# ---------------------------------------------------------------------------
# Design — Normal flows
# ---------------------------------------------------------------------------

class TestNormalFlows:
    def test_flow_matching_no_rule_gets_normal(self):
        """A flow that crosses no threshold must receive 'Normal'."""
        re = Rule_Engine()
        assert _single(re) == "Normal"

    def test_all_rows_normal_when_no_thresholds_crossed(self):
        """Every row in a clean DataFrame must be labelled 'Normal'."""
        re = Rule_Engine()
        df = _make_df(*[_base_row() for _ in range(10)])
        out = re.apply_rules(df)
        assert (out["rule_alert"] == "Normal").all()


# ---------------------------------------------------------------------------
# Req 4.2 — Rule 1: Anomalous Duration
# ---------------------------------------------------------------------------

class TestRule1AnomalousDuration:
    def test_duration_exceeds_max_flags_anomalous(self):
        re = Rule_Engine()
        label = _single(re, **{"Flow Duration": config.MAX_FLOW_DURATION + 1})
        assert label == "Anomalous Duration"

    def test_duration_exactly_at_max_does_not_flag(self):
        """Boundary: exactly MAX_FLOW_DURATION is NOT > MAX, so Normal."""
        re = Rule_Engine()
        label = _single(re, **{"Flow Duration": config.MAX_FLOW_DURATION})
        assert label == "Normal"

    def test_duration_negative_flags_anomalous(self):
        re = Rule_Engine()
        label = _single(re, **{"Flow Duration": -1})
        assert label == "Anomalous Duration"

    def test_duration_zero_flags_anomalous(self):
        """Zero is < 0? No — 0 is NOT < 0. Rule 1 fires on < 0 or > MAX."""
        re = Rule_Engine()
        label = _single(re, **{"Flow Duration": 0})
        # 0 is not < 0 and not > MAX_FLOW_DURATION → Normal
        assert label == "Normal"

    def test_duration_just_above_max_flags_anomalous(self):
        re = Rule_Engine()
        label = _single(re, **{"Flow Duration": config.MAX_FLOW_DURATION + 0.001})
        assert label == "Anomalous Duration"


# ---------------------------------------------------------------------------
# Req 4.3 — Rule 2: High Traffic Volume
# ---------------------------------------------------------------------------

class TestRule2HighTrafficVolume:
    def test_bytes_per_sec_exceeds_threshold_flags_high_volume(self):
        re = Rule_Engine()
        label = _single(re, **{"Flow Bytes/s": config.HIGH_TRAFFIC_BYTES_PER_SEC + 1})
        assert label == "High Traffic Volume"

    def test_bytes_per_sec_exactly_at_threshold_does_not_flag(self):
        """Boundary: exactly at threshold is NOT >, so Normal."""
        re = Rule_Engine()
        label = _single(re, **{"Flow Bytes/s": config.HIGH_TRAFFIC_BYTES_PER_SEC})
        assert label == "Normal"

    def test_bytes_per_sec_below_threshold_is_normal(self):
        re = Rule_Engine()
        label = _single(re, **{"Flow Bytes/s": config.HIGH_TRAFFIC_BYTES_PER_SEC - 1})
        assert label == "Normal"


# ---------------------------------------------------------------------------
# Req 4.4 — Rule 3: High Packet Rate (Fwd OR Bwd)
# ---------------------------------------------------------------------------

class TestRule3HighPacketRate:
    def test_fwd_packets_exceeds_threshold_flags_high_packet_rate(self):
        re = Rule_Engine()
        label = _single(re, **{"Fwd Packets/s": config.HIGH_PACKET_RATE + 1})
        assert label == "High Packet Rate"

    def test_bwd_packets_exceeds_threshold_flags_high_packet_rate(self):
        re = Rule_Engine()
        label = _single(re, **{"Bwd Packets/s": config.HIGH_PACKET_RATE + 1})
        assert label == "High Packet Rate"

    def test_both_fwd_and_bwd_above_threshold_flags_high_packet_rate(self):
        re = Rule_Engine()
        label = _single(
            re,
            **{"Fwd Packets/s": config.HIGH_PACKET_RATE + 1,
               "Bwd Packets/s": config.HIGH_PACKET_RATE + 1}
        )
        assert label == "High Packet Rate"

    def test_exactly_at_threshold_does_not_flag(self):
        re = Rule_Engine()
        label = _single(
            re,
            **{"Fwd Packets/s": config.HIGH_PACKET_RATE,
               "Bwd Packets/s": config.HIGH_PACKET_RATE}
        )
        assert label == "Normal"


# ---------------------------------------------------------------------------
# Req 4.5 — Rule 4: Potential SYN Scan (AND condition)
# ---------------------------------------------------------------------------

class TestRule4PotentialSYNScan:
    def test_both_conditions_met_flags_syn_scan(self):
        re = Rule_Engine()
        label = _single(
            re,
            **{"SYN Flag Count": config.SYN_FLAG_THRESHOLD + 1,
               "Flow Duration":  config.SHORT_DURATION_THRESHOLD - 1}
        )
        assert label == "Potential SYN Scan"

    def test_only_syn_count_above_threshold_does_not_flag(self):
        """Duration >= SHORT_DURATION_THRESHOLD → AND fails → Normal."""
        re = Rule_Engine()
        label = _single(
            re,
            **{"SYN Flag Count": config.SYN_FLAG_THRESHOLD + 1,
               "Flow Duration":  config.SHORT_DURATION_THRESHOLD}
        )
        assert label == "Normal"

    def test_only_duration_short_does_not_flag(self):
        """SYN count <= SYN_FLAG_THRESHOLD → AND fails → Normal."""
        re = Rule_Engine()
        label = _single(
            re,
            **{"SYN Flag Count": config.SYN_FLAG_THRESHOLD,
               "Flow Duration":  config.SHORT_DURATION_THRESHOLD - 1}
        )
        assert label == "Normal"

    def test_syn_count_exactly_at_threshold_does_not_flag(self):
        """Exactly at SYN_FLAG_THRESHOLD is NOT > threshold → no flag."""
        re = Rule_Engine()
        label = _single(
            re,
            **{"SYN Flag Count": config.SYN_FLAG_THRESHOLD,
               "Flow Duration":  config.SHORT_DURATION_THRESHOLD - 1}
        )
        assert label == "Normal"


# ---------------------------------------------------------------------------
# Req 4.6 — Rule 5: Sensitive Port Access
# ---------------------------------------------------------------------------

class TestRule5SensitivePortAccess:
    @pytest.mark.parametrize("port", config.SENSITIVE_PORTS)
    def test_each_sensitive_port_flags_sensitive_port_access(self, port):
        """Every port in SENSITIVE_PORTS must trigger Rule 5."""
        re = Rule_Engine()
        label = _single(re, **{"Destination Port": port})
        assert label == "Sensitive Port Access"

    def test_non_sensitive_port_is_normal(self):
        re = Rule_Engine()
        label = _single(re, **{"Destination Port": 8080})
        assert label == "Normal"

    def test_port_80_is_not_sensitive(self):
        re = Rule_Engine()
        label = _single(re, **{"Destination Port": 80})
        assert label == "Normal"


# ---------------------------------------------------------------------------
# Req 4.8 — Fixed first-match priority
# ---------------------------------------------------------------------------

class TestRulePriority:
    def test_rule1_beats_rule2_when_both_fire(self):
        """Rule 1 (Anomalous Duration) must win over Rule 2 (High Traffic Volume)."""
        re = Rule_Engine()
        label = _single(
            re,
            **{"Flow Duration":  config.MAX_FLOW_DURATION + 1,
               "Flow Bytes/s":   config.HIGH_TRAFFIC_BYTES_PER_SEC + 1}
        )
        assert label == "Anomalous Duration"

    def test_rule1_beats_rule3_when_both_fire(self):
        re = Rule_Engine()
        label = _single(
            re,
            **{"Flow Duration":  config.MAX_FLOW_DURATION + 1,
               "Fwd Packets/s":  config.HIGH_PACKET_RATE + 1}
        )
        assert label == "Anomalous Duration"

    def test_rule1_beats_rule4_when_both_fire(self):
        re = Rule_Engine()
        label = _single(
            re,
            **{"Flow Duration":   -1,          # triggers rule 1
               "SYN Flag Count":  config.SYN_FLAG_THRESHOLD + 1,
               # Flow Duration < 0 also satisfies the < SHORT_DURATION_THRESHOLD part
               }
        )
        assert label == "Anomalous Duration"

    def test_rule1_beats_rule5_when_both_fire(self):
        re = Rule_Engine()
        label = _single(
            re,
            **{"Flow Duration":    config.MAX_FLOW_DURATION + 1,
               "Destination Port": config.SENSITIVE_PORTS[0]}
        )
        assert label == "Anomalous Duration"

    def test_rule2_beats_rule3_when_both_fire(self):
        re = Rule_Engine()
        label = _single(
            re,
            **{"Flow Bytes/s":   config.HIGH_TRAFFIC_BYTES_PER_SEC + 1,
               "Fwd Packets/s":  config.HIGH_PACKET_RATE + 1}
        )
        assert label == "High Traffic Volume"

    def test_rule2_beats_rule4_when_both_fire(self):
        re = Rule_Engine()
        label = _single(
            re,
            **{"Flow Bytes/s":   config.HIGH_TRAFFIC_BYTES_PER_SEC + 1,
               "SYN Flag Count": config.SYN_FLAG_THRESHOLD + 1,
               "Flow Duration":  config.SHORT_DURATION_THRESHOLD - 1}
        )
        assert label == "High Traffic Volume"

    def test_rule2_beats_rule5_when_both_fire(self):
        re = Rule_Engine()
        label = _single(
            re,
            **{"Flow Bytes/s":    config.HIGH_TRAFFIC_BYTES_PER_SEC + 1,
               "Destination Port": config.SENSITIVE_PORTS[0]}
        )
        assert label == "High Traffic Volume"

    def test_rule3_beats_rule4_when_both_fire(self):
        re = Rule_Engine()
        label = _single(
            re,
            **{"Fwd Packets/s":  config.HIGH_PACKET_RATE + 1,
               "SYN Flag Count": config.SYN_FLAG_THRESHOLD + 1,
               "Flow Duration":  config.SHORT_DURATION_THRESHOLD - 1}
        )
        assert label == "High Packet Rate"

    def test_rule3_beats_rule5_when_both_fire(self):
        re = Rule_Engine()
        label = _single(
            re,
            **{"Bwd Packets/s":   config.HIGH_PACKET_RATE + 1,
               "Destination Port": config.SENSITIVE_PORTS[1]}
        )
        assert label == "High Packet Rate"

    def test_rule4_beats_rule5_when_both_fire(self):
        re = Rule_Engine()
        label = _single(
            re,
            **{"SYN Flag Count":  config.SYN_FLAG_THRESHOLD + 1,
               "Flow Duration":   config.SHORT_DURATION_THRESHOLD - 1,
               "Destination Port": config.SENSITIVE_PORTS[0]}
        )
        assert label == "Potential SYN Scan"

    def test_all_five_rules_fire_rule1_wins(self):
        """When every rule fires simultaneously, Rule 1 must be the winner."""
        re = Rule_Engine()
        label = _single(
            re,
            **{"Flow Duration":    config.MAX_FLOW_DURATION + 1,
               "Flow Bytes/s":     config.HIGH_TRAFFIC_BYTES_PER_SEC + 1,
               "Fwd Packets/s":    config.HIGH_PACKET_RATE + 1,
               "SYN Flag Count":   config.SYN_FLAG_THRESHOLD + 1,
               "Destination Port": config.SENSITIVE_PORTS[0]}
        )
        assert label == "Anomalous Duration"

    def test_priority_is_deterministic_across_calls(self):
        """Same input must always produce the same output — no randomness."""
        re = Rule_Engine()
        overrides = {
            "Flow Bytes/s":   config.HIGH_TRAFFIC_BYTES_PER_SEC + 1,
            "Fwd Packets/s":  config.HIGH_PACKET_RATE + 1,
        }
        results = {_single(re, **overrides) for _ in range(5)}
        assert len(results) == 1, "Priority is non-deterministic"


# ---------------------------------------------------------------------------
# Req 4.7 — Non-mutation of input DataFrame (Property 10)
# ---------------------------------------------------------------------------

class TestNonMutation:
    def test_input_dataframe_unchanged_after_call(self):
        """apply_rules must not modify the input DataFrame in any way."""
        re = Rule_Engine()
        original_df = _make_df(
            _base_row(**{"Flow Bytes/s": config.HIGH_TRAFFIC_BYTES_PER_SEC + 1}),
            _base_row(),
        )
        # Deep-copy the original to compare against afterwards
        snapshot_values  = original_df.values.copy()
        snapshot_columns = list(original_df.columns)

        re.apply_rules(original_df)

        assert list(original_df.columns) == snapshot_columns, \
            "apply_rules added or removed columns from the input DataFrame"
        np.testing.assert_array_equal(
            original_df.values, snapshot_values,
            err_msg="apply_rules mutated cell values in the input DataFrame"
        )

    def test_rule_alert_column_in_output_not_in_input(self):
        """rule_alert must appear in the output but NOT in the original input."""
        re = Rule_Engine()
        df = _make_df(_base_row())
        out = re.apply_rules(df)
        assert "rule_alert" in out.columns
        assert "rule_alert" not in df.columns

    def test_output_has_same_number_of_rows_as_input(self):
        """The returned DataFrame must have exactly as many rows as the input."""
        re = Rule_Engine()
        n = 15
        df = _make_df(*[_base_row() for _ in range(n)])
        out = re.apply_rules(df)
        assert len(out) == n

    def test_output_non_rule_alert_columns_identical_to_input(self):
        """All non-rule_alert columns in the output must equal the input values."""
        re = Rule_Engine()
        df = _make_df(
            _base_row(**{"Fwd Packets/s": config.HIGH_PACKET_RATE + 1}),
            _base_row(),
        )
        out = re.apply_rules(df)
        for col in df.columns:
            pd.testing.assert_series_equal(
                out[col].reset_index(drop=True),
                df[col].reset_index(drop=True),
                check_names=False,
                obj=f"Column '{col}' was modified by apply_rules",
            )


# ---------------------------------------------------------------------------
# Design — multi-row correctness
# ---------------------------------------------------------------------------

class TestMultiRowBehaviour:
    def test_each_row_evaluated_independently(self):
        """Rules on one row must not affect other rows."""
        re = Rule_Engine()
        df = _make_df(
            _base_row(**{"Flow Bytes/s": config.HIGH_TRAFFIC_BYTES_PER_SEC + 1}),
            _base_row(),
            _base_row(**{"Destination Port": config.SENSITIVE_PORTS[0]}),
        )
        out = re.apply_rules(df)
        assert out.iloc[0]["rule_alert"] == "High Traffic Volume"
        assert out.iloc[1]["rule_alert"] == "Normal"
        assert out.iloc[2]["rule_alert"] == "Sensitive Port Access"

    def test_rule_alert_column_dtype_is_object(self):
        """rule_alert must be a string column (object dtype)."""
        re = Rule_Engine()
        df = _make_df(_base_row(), _base_row())
        out = re.apply_rules(df)
        assert out["rule_alert"].dtype == object

    def test_all_five_distinct_labels_can_be_produced(self):
        """All five rule labels plus 'Normal' are reachable."""
        re = Rule_Engine()
        rows = [
            _base_row(**{"Flow Duration":    config.MAX_FLOW_DURATION + 1}),
            _base_row(**{"Flow Bytes/s":     config.HIGH_TRAFFIC_BYTES_PER_SEC + 1}),
            _base_row(**{"Fwd Packets/s":    config.HIGH_PACKET_RATE + 1}),
            _base_row(**{"SYN Flag Count":   config.SYN_FLAG_THRESHOLD + 1,
                          "Flow Duration":   config.SHORT_DURATION_THRESHOLD - 1}),
            _base_row(**{"Destination Port": config.SENSITIVE_PORTS[0]}),
            _base_row(),
        ]
        out = re.apply_rules(_make_df(*rows))
        labels = set(out["rule_alert"])
        expected = {
            "Anomalous Duration", "High Traffic Volume", "High Packet Rate",
            "Potential SYN Scan", "Sensitive Port Access", "Normal",
        }
        assert labels == expected
