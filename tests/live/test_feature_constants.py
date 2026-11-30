# tests/live/test_feature_constants.py

import pytest
from src.live.feature_constants import (
    ALL_69_FEATURES,
    DEFERRED_FEATURES,
    LIVE_COMPUTABLE_FEATURES,
)


class TestAll69Features:
    def test_count(self):
        assert len(ALL_69_FEATURES) == 69

    def test_no_duplicates(self):
        assert len(ALL_69_FEATURES) == len(set(ALL_69_FEATURES))

    def test_first_feature(self):
        assert ALL_69_FEATURES[0] == "Source Port"

    def test_last_feature(self):
        assert ALL_69_FEATURES[-1] == "Idle Min"

    def test_known_features_present(self):
        for feat in ["Flow Duration", "SYN Flag Count", "Flow Bytes/s", "Fwd Packets/s"]:
            assert feat in ALL_69_FEATURES

    def test_destination_port_not_in_features(self):
        assert "Destination Port" not in ALL_69_FEATURES


class TestPartition:
    def test_union_equals_all(self):
        assert set(LIVE_COMPUTABLE_FEATURES) | set(DEFERRED_FEATURES) == set(ALL_69_FEATURES)

    def test_no_overlap(self):
        assert set(LIVE_COMPUTABLE_FEATURES) & set(DEFERRED_FEATURES) == set()

    def test_counts_sum_to_69(self):
        assert len(LIVE_COMPUTABLE_FEATURES) + len(DEFERRED_FEATURES) == 69

    def test_no_duplicates_computable(self):
        assert len(LIVE_COMPUTABLE_FEATURES) == len(set(LIVE_COMPUTABLE_FEATURES))

    def test_no_duplicates_deferred(self):
        assert len(DEFERRED_FEATURES) == len(set(DEFERRED_FEATURES))


class TestLiveComputable:
    def test_rule_engine_columns_computable(self):
        computable = set(LIVE_COMPUTABLE_FEATURES)
        rule_cols = ["Flow Duration", "Flow Bytes/s", "Fwd Packets/s", "Bwd Packets/s", "SYN Flag Count"]
        for col in rule_cols:
            assert col in computable, f"{col} must be live-computable for Rule_Engine"

    def test_source_port_computable(self):
        assert "Source Port" in LIVE_COMPUTABLE_FEATURES

    def test_protocol_computable(self):
        assert "Protocol" in LIVE_COMPUTABLE_FEATURES


class TestDeferred:
    def test_subflow_now_computable(self):
        # Audit: Subflow aliases promoted to live-computable (equals Total counts)
        for feat in ["Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes"]:
            assert feat in LIVE_COMPUTABLE_FEATURES
            assert feat not in DEFERRED_FEATURES

    def test_init_win_now_computable(self):
        # Audit: Init_Win readable from tcp.window header field
        assert "Init_Win_bytes_forward" in LIVE_COMPUTABLE_FEATURES
        assert "Init_Win_bytes_backward" in LIVE_COMPUTABLE_FEATURES
        assert "Init_Win_bytes_forward" not in DEFERRED_FEATURES

    def test_act_data_and_min_seg_computable(self):
        # Audit: act_data_pkt_fwd and min_seg_size_forward promoted
        assert "act_data_pkt_fwd" in LIVE_COMPUTABLE_FEATURES
        assert "min_seg_size_forward" in LIVE_COMPUTABLE_FEATURES

    def test_active_idle_now_computable(self):
        # Active/Idle implemented with 5s threshold - promoted from deferred
        for feat in ["Active Mean", "Active Std", "Active Max", "Active Min",
                     "Idle Mean", "Idle Std", "Idle Max", "Idle Min"]:
            assert feat in LIVE_COMPUTABLE_FEATURES
            assert feat not in DEFERRED_FEATURES
