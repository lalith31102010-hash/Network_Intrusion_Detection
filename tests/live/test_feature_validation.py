# tests/live/test_feature_validation.py
#
# Validation tests for live feature calculations against CIC-IDS2017 training data.
#
# These tests use direct arithmetic on training data to confirm:
# - Exact features: verified against pandas derivations from other columns
# - Structural features: verified against known constraints and distributions
# - Approximate features: documented with measured error bounds
# - Training-data anomalies: documented and distinguished from live-impl behavior
#
# Tests that require the processed CSV are skipped if not present.

import math
import os
import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone

PROCESSED_CSV = "data/processed_friday/X_processed.csv"

@pytest.fixture(scope="module")
def df():
    if not os.path.exists(PROCESSED_CSV):
        pytest.skip("Processed Friday data not available")
    return pd.read_csv(PROCESSED_CSV, nrows=50_000)


# ---------------------------------------------------------------------------
# Subflow aliases (exact)
# ---------------------------------------------------------------------------

class TestSubflowAliases:

    def test_subflow_fwd_packets_equals_total_fwd(self, df):
        assert (df["Subflow Fwd Packets"] == df["Total Fwd Packets"]).all()

    def test_subflow_fwd_bytes_equals_total_fwd_len(self, df):
        assert (df["Subflow Fwd Bytes"] == df["Total Length of Fwd Packets"]).all()

    def test_subflow_bwd_packets_equals_total_bwd(self, df):
        assert (df["Subflow Bwd Packets"] == df["Total Backward Packets"]).all()

    def test_subflow_bwd_bytes_equals_total_bwd_len(self, df):
        assert (df["Subflow Bwd Bytes"] == df["Total Length of Bwd Packets"]).all()


# ---------------------------------------------------------------------------
# Down/Up Ratio (integer division confirmed)
# ---------------------------------------------------------------------------

class TestDownUpRatio:

    def test_integer_floor_division(self, df):
        bwd = df["Total Backward Packets"]
        fwd = df["Total Fwd Packets"]
        expected = (bwd // fwd.replace(0, np.nan)).fillna(0)
        assert (abs(expected - df["Down/Up Ratio"]) < 0.01).all()

    def test_live_implementation_uses_floor(self):
        from src.live.flow_record import FlowRecord
        rec = FlowRecord("1.1.1.1", 1000, "2.2.2.2", 80, 6,
                         datetime.fromtimestamp(1_700_000_000.0, tz=timezone.utc))
        # 2 fwd, 1 bwd: int(1//2) = 0
        for i in range(2):
            rec.update(100, 40, 0, True, 1_700_000_000.0 + i * 0.1)
        rec.update(100, 40, 0, False, 1_700_000_000.2)
        d = rec.to_dict()
        assert d["Down/Up Ratio"] == 0.0  # int(1//2) = 0

    def test_live_exact_ratio(self):
        from src.live.flow_record import FlowRecord
        rec = FlowRecord("1.1.1.1", 1000, "2.2.2.2", 80, 6,
                         datetime.fromtimestamp(1_700_000_000.0, tz=timezone.utc))
        # 3 fwd, 6 bwd: int(6//3) = 2
        for i in range(3):
            rec.update(100, 40, 0, True, 1_700_000_000.0 + i * 0.1)
        for i in range(6):
            rec.update(100, 40, 0, False, 1_700_000_000.3 + i * 0.1)
        d = rec.to_dict()
        assert d["Down/Up Ratio"] == 2.0


# ---------------------------------------------------------------------------
# Avg Fwd/Bwd Segment Size (exact)
# ---------------------------------------------------------------------------

class TestSegmentSizes:

    def test_avg_fwd_segment_exact(self, df):
        fwd_len = df["Total Length of Fwd Packets"]
        fwd_pkts = df["Total Fwd Packets"]
        expected = fwd_len / fwd_pkts.replace(0, np.nan)
        match = (abs(expected.fillna(0) - df["Avg Fwd Segment Size"].fillna(0)) < 0.01).sum()
        assert match == len(df)

    def test_avg_bwd_segment_exact(self, df):
        bwd_len = df["Total Length of Bwd Packets"]
        bwd_pkts = df["Total Backward Packets"]
        expected = bwd_len / bwd_pkts.replace(0, np.nan)
        match = (abs(expected.fillna(0) - df["Avg Bwd Segment Size"].fillna(0)) < 0.01).sum()
        assert match == len(df)


# ---------------------------------------------------------------------------
# Average Packet Size (approximate -- document error bounds)
# ---------------------------------------------------------------------------

class TestAveragePacketSize:

    def test_aps_always_geq_packet_length_mean(self, df):
        # APS is always >= PKT_MEAN in training data (APS may include per-packet overhead)
        assert (df["Average Packet Size"] >= df["Packet Length Mean"] - 0.001).all()

    def test_aps_vs_pkt_mean_max_relative_error(self, df):
        non_zero = df[df["Average Packet Size"] > 0]
        rel_err = abs(non_zero["Average Packet Size"] - non_zero["Packet Length Mean"]) \
                  / non_zero["Average Packet Size"]
        # Max relative error must not exceed 34% (measured: 33.3%)
        assert rel_err.max() < 0.34

    def test_aps_vs_pkt_mean_correlation(self, df):
        corr = df[["Average Packet Size", "Packet Length Mean"]].corr().iloc[0, 1]
        assert corr > 0.999

    def test_live_uses_payload_mean(self):
        # Live implementation uses payload mean (documented approximation)
        from src.live.flow_record import FlowRecord
        rec = FlowRecord("1.1.1.1", 1000, "2.2.2.2", 80, 6,
                         datetime.fromtimestamp(1_700_000_000.0, tz=timezone.utc))
        rec.update(100, 40, 0, True, 1_700_000_000.0)
        rec.update(200, 40, 0, False, 1_700_000_000.1)
        d = rec.to_dict()
        expected_payload_mean = (100 + 200) / 2.0
        assert d["Average Packet Size"] == expected_payload_mean  # 150.0
        assert d["Packet Length Mean"] == expected_payload_mean


# ---------------------------------------------------------------------------
# PSH Flag Count training-data anomaly
# ---------------------------------------------------------------------------

class TestPSHFlagAnomaly:

    def test_training_data_has_psh_count_bug(self, df):
        # 3.1% of training rows: PSH_count < Fwd_PSH_count (CICFlowMeter bug)
        anomalous = (df["PSH Flag Count"] < df["Fwd PSH Flags"]).sum()
        total = len(df)
        # Assert the anomaly exists (documents known training-data issue)
        assert anomalous > 0
        assert anomalous / total < 0.05  # less than 5%

    def test_live_psh_count_always_geq_fwd_psh(self):
        # Our live implementation is CORRECT: PSH_total >= Fwd_PSH always
        from src.live.flow_record import FlowRecord
        rec = FlowRecord("1.1.1.1", 1000, "2.2.2.2", 80, 6,
                         datetime.fromtimestamp(1_700_000_000.0, tz=timezone.utc))
        # PSH flag (0x08) on fwd packet
        rec.update(100, 40, 0x08, True, 1_700_000_000.0)
        # PSH flag on bwd packet
        rec.update(100, 40, 0x08, False, 1_700_000_000.1)
        d = rec.to_dict()
        assert d["PSH Flag Count"] >= d["Fwd PSH Flags"]
        assert d["PSH Flag Count"] == 2  # both fwd and bwd
        assert d["Fwd PSH Flags"] == 1   # only fwd


# ---------------------------------------------------------------------------
# Packet Length Variance vs Std^2
# ---------------------------------------------------------------------------

class TestVarianceConsistency:

    def test_training_variance_mostly_std_squared(self, df):
        err = abs(df["Packet Length Std"] ** 2 - df["Packet Length Variance"])
        # 93.6% match within floating-point (CICFlowMeter rounds Std)
        assert (err < 10).sum() / len(df) > 0.93

    def test_live_variance_exactly_std_squared(self):
        # Our Welford implementation stores exact M2; Variance = M2/n, Std = sqrt(M2/n)
        # So Variance == Std^2 by construction (no rounding)
        from src.live.flow_record import FlowRecord
        rec = FlowRecord("1.1.1.1", 1000, "2.2.2.2", 80, 6,
                         datetime.fromtimestamp(1_700_000_000.0, tz=timezone.utc))
        for size in [50, 100, 150, 200, 250]:
            rec.update(size, 40, 0, True, 1_700_000_000.0)
        d = rec.to_dict()
        assert abs(d["Packet Length Variance"] - d["Packet Length Std"] ** 2) < 1e-9


# ---------------------------------------------------------------------------
# Active/Idle threshold confirmed from data
# ---------------------------------------------------------------------------

class TestActiveIdleThreshold:

    def test_idle_min_always_geq_5s_threshold(self, df):
        from src.live.flow_record import ACTIVE_IDLE_THRESHOLD_US
        assert ACTIVE_IDLE_THRESHOLD_US == 5_000_000.0
        idle_nonzero = df[df["Idle Min"] > 0]
        assert (idle_nonzero["Idle Min"] >= 5_000_000).all()

    def test_active_max_geq_mean_geq_min(self, df):
        active_nonzero = df[df["Active Mean"] > 0]
        assert (active_nonzero["Active Max"] >= active_nonzero["Active Mean"] - 1).all()
        assert (active_nonzero["Active Mean"] >= active_nonzero["Active Min"] - 1).all()

    def test_majority_zero_active_idle(self, df):
        # 71%+ of Friday flows are single-burst (zero Active/Idle)
        # (varies by sample; 83.8% across full dataset, ~71.6% in first 50k rows)
        zero_fraction = (df["Active Mean"] == 0).sum() / len(df)
        assert zero_fraction > 0.60  # at least 60% are zero (conservative bound)

    def test_live_threshold_triggers_at_5s(self):
        from src.live.flow_record import FlowRecord, ACTIVE_IDLE_THRESHOLD_US
        rec = FlowRecord("1.1.1.1", 1000, "2.2.2.2", 80, 6,
                         datetime.fromtimestamp(1_700_000_000.0, tz=timezone.utc))
        rec.update(100, 40, 0, True, 1_700_000_000.0)
        # Gap < threshold: no idle
        rec.update(100, 40, 0, True, 1_700_000_000.0 + (ACTIVE_IDLE_THRESHOLD_US - 1) / 1e6)
        d = rec.to_dict()
        assert d["Idle Mean"] == 0.0

        rec2 = FlowRecord("1.1.1.1", 1000, "2.2.2.2", 80, 6,
                          datetime.fromtimestamp(1_700_000_000.0, tz=timezone.utc))
        rec2.update(100, 40, 0, True, 1_700_000_000.0)
        # Gap >= threshold: idle recorded
        rec2.update(100, 40, 0, True, 1_700_000_000.0 + ACTIVE_IDLE_THRESHOLD_US / 1e6)
        d2 = rec2.to_dict()
        assert d2["Idle Mean"] == ACTIVE_IDLE_THRESHOLD_US


# ---------------------------------------------------------------------------
# Fwd Header Length.1 is exact duplicate of Fwd Header Length
# ---------------------------------------------------------------------------

class TestFwdHeaderLengthDuplicate:

    def test_exact_duplicate_in_training_data(self, df):
        assert (df["Fwd Header Length.1"] == df["Fwd Header Length"]).all()

    def test_live_produces_same_value(self):
        from src.live.flow_record import FlowRecord
        rec = FlowRecord("1.1.1.1", 1000, "2.2.2.2", 80, 6,
                         datetime.fromtimestamp(1_700_000_000.0, tz=timezone.utc))
        rec.update(100, 40, 0, True, 1_700_000_000.0)
        rec.update(100, 40, 0, True, 1_700_000_000.1)
        d = rec.to_dict()
        assert d["Fwd Header Length.1"] == d["Fwd Header Length"]


# ---------------------------------------------------------------------------
# Flow rates
# ---------------------------------------------------------------------------

class TestFlowRates:

    def test_flow_packets_per_sec_exact(self, df):
        total_pkts = df["Total Fwd Packets"] + df["Total Backward Packets"]
        duration_s = df["Flow Duration"] / 1_000_000
        expected = total_pkts / duration_s.replace(0, np.nan)
        match = (abs(expected.fillna(0) - df["Flow Packets/s"].fillna(0)) < 1.0).sum()
        assert match == len(df)

    def test_fwd_bwd_pps_exact(self, df):
        duration_s = df["Flow Duration"] / 1_000_000
        for col_pkts, col_pps in [("Total Fwd Packets", "Fwd Packets/s"),
                                   ("Total Backward Packets", "Bwd Packets/s")]:
            expected = df[col_pkts] / duration_s.replace(0, np.nan)
            match = (abs(expected.fillna(0) - df[col_pps].fillna(0)) < 1.0).sum()
            assert match == len(df), f"{col_pps} mismatch"
