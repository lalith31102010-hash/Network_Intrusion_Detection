# tests/live/test_active_idle.py
#
# Tests for CICFlowMeter-compatible Active/Idle feature extraction.
#
# Verified specification (from training data analysis):
#   Threshold    : 5,000,000 microseconds (5 seconds)
#   Active dur   : last_pkt_ts - first_pkt_ts within a burst (<threshold gap)
#   Idle gap     : inter-packet gap >= threshold
#   Std formula  : population std (n denominator) -- matches Welford
#   Units        : microseconds
#   Single burst : Active Mean = 0 when all bursts are single-packet (dur=0)

import math
import pytest
from datetime import datetime, timezone
from src.live.flow_record import FlowRecord, ACTIVE_IDLE_THRESHOLD_US

BASE_TS = 1_700_000_000.0  # arbitrary fixed origin (seconds)
THRESH_S = ACTIVE_IDLE_THRESHOLD_US / 1_000_000  # 5.0 seconds


def _make_rec():
    return FlowRecord('1.1.1.1', 1234, '2.2.2.2', 80, 6,
                      datetime.fromtimestamp(BASE_TS, tz=timezone.utc))


def _upd(rec, offset_s, is_forward=True):
    """Helper: update with a 100-byte packet at BASE_TS + offset_s."""
    rec.update(100, 40, 0, is_forward, BASE_TS + offset_s)


def _d(rec):
    return rec.to_dict()


# ---------------------------------------------------------------------------
# Threshold constant
# ---------------------------------------------------------------------------

class TestThreshold:

    def test_threshold_is_5_seconds(self):
        assert ACTIVE_IDLE_THRESHOLD_US == 5_000_000.0

    def test_threshold_in_feature_constants(self):
        from src.live.feature_constants import LIVE_COMPUTABLE_FEATURES
        for feat in ['Active Mean', 'Active Std', 'Active Max', 'Active Min',
                     'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min']:
            assert feat in LIVE_COMPUTABLE_FEATURES

    def test_deferred_features_empty(self):
        from src.live.feature_constants import DEFERRED_FEATURES
        assert len(DEFERRED_FEATURES) == 0


# ---------------------------------------------------------------------------
# No idle gaps (single burst)
# ---------------------------------------------------------------------------

class TestSingleBurst:

    def test_single_packet_active_mean_zero(self):
        rec = _make_rec()
        _upd(rec, 0.0)
        d = _d(rec)
        # 1-packet burst: duration = 0
        assert d['Active Mean'] == 0.0
        assert d['Active Std'] == 0.0
        assert d['Active Max'] == 0.0
        assert d['Active Min'] == 0.0

    def test_single_packet_idle_all_zero(self):
        rec = _make_rec()
        _upd(rec, 0.0)
        d = _d(rec)
        assert d['Idle Mean'] == 0.0
        assert d['Idle Std'] == 0.0
        assert d['Idle Max'] == 0.0
        assert d['Idle Min'] == 0.0

    def test_two_packet_burst_active_duration(self):
        # Two packets 1 second apart -- 1 burst spanning 1,000,000 us
        rec = _make_rec()
        _upd(rec, 0.0)
        _upd(rec, 1.0)
        d = _d(rec)
        assert d['Active Mean'] == 1_000_000.0
        assert d['Active Std'] == 0.0
        assert d['Active Max'] == 1_000_000.0
        assert d['Active Min'] == 1_000_000.0

    def test_multi_packet_burst_active_duration(self):
        # 5 packets: 0s, 0.5s, 1.0s, 1.5s, 2.0s -- 1 burst spanning 2,000,000 us
        rec = _make_rec()
        for t in [0.0, 0.5, 1.0, 1.5, 2.0]:
            _upd(rec, t)
        d = _d(rec)
        assert d['Active Mean'] == 2_000_000.0
        assert d['Idle Mean'] == 0.0

    def test_gap_just_below_threshold_stays_one_burst(self):
        # Gap of 4.999999s < 5s threshold: still one burst
        rec = _make_rec()
        _upd(rec, 0.0)
        _upd(rec, 4.999999)   # gap = 4_999_999 us < 5_000_000
        d = _d(rec)
        assert d['Idle Mean'] == 0.0
        assert abs(d['Active Mean'] - 4_999_999.0) < 1.0


# ---------------------------------------------------------------------------
# Idle gap boundary
# ---------------------------------------------------------------------------

class TestIdleBoundary:

    def test_gap_exactly_at_threshold_triggers_idle(self):
        # Gap = exactly 5,000,000 us: should trigger idle
        rec = _make_rec()
        _upd(rec, 0.0)
        _upd(rec, THRESH_S)   # gap = 5_000_000 us
        d = _d(rec)
        assert d['Idle Mean'] == 5_000_000.0
        assert d['Idle Min'] == 5_000_000.0

    def test_gap_one_us_above_threshold(self):
        # Gap = 5,000,001 us: triggers idle
        rec = _make_rec()
        _upd(rec, 0.0)
        _upd(rec, THRESH_S + 0.000001)
        d = _d(rec)
        assert d['Idle Mean'] > 0.0
        assert abs(d['Idle Mean'] - 5_000_001.0) < 2.0

    def test_gap_just_below_threshold_no_idle(self):
        # Gap = 4,999,999 us: no idle
        rec = _make_rec()
        _upd(rec, 0.0)
        _upd(rec, (ACTIVE_IDLE_THRESHOLD_US - 1) / 1_000_000)
        d = _d(rec)
        assert d['Idle Mean'] == 0.0


# ---------------------------------------------------------------------------
# Two active periods (single idle gap)
# ---------------------------------------------------------------------------

class TestTwoActivePeriods:

    def _build(self, burst1_end_s, gap_s, burst2_end_s):
        """
        burst1: packets at 0 and burst1_end_s
        idle gap: gap_s seconds
        burst2: packet at (burst1_end_s + gap_s) and burst2_end_s seconds later
        """
        rec = _make_rec()
        _upd(rec, 0.0)
        _upd(rec, burst1_end_s)
        # idle gap
        burst2_start = burst1_end_s + gap_s
        _upd(rec, burst2_start)
        _upd(rec, burst2_start + burst2_end_s)
        return rec

    def test_active_mean_two_equal_bursts(self):
        # burst1: 1s duration, gap: 7s, burst2: 1s duration
        rec = self._build(1.0, 7.0, 1.0)
        d = _d(rec)
        assert d['Active Mean'] == 1_000_000.0
        assert d['Active Std'] == 0.0
        assert d['Active Min'] == 1_000_000.0
        assert d['Active Max'] == 1_000_000.0

    def test_active_mean_two_different_bursts(self):
        # burst1: 1s, gap: 7s, burst2: 3s
        rec = self._build(1.0, 7.0, 3.0)
        d = _d(rec)
        expected_mean = (1_000_000.0 + 3_000_000.0) / 2
        assert d['Active Mean'] == expected_mean
        assert d['Active Min'] == 1_000_000.0
        assert d['Active Max'] == 3_000_000.0

    def test_active_std_two_different_bursts(self):
        # burst1: 1s, burst2: 3s -> population std = (3-1)/2 = 1_000_000
        rec = self._build(1.0, 7.0, 3.0)
        d = _d(rec)
        # pop std: sqrt(((1e6-2e6)^2 + (3e6-2e6)^2) / 2) = sqrt(2e12/2) = 1e6
        assert abs(d['Active Std'] - 1_000_000.0) < 1.0

    def test_idle_mean_single_gap(self):
        # gap = 7s = 7_000_000 us
        rec = self._build(1.0, 7.0, 1.0)
        d = _d(rec)
        assert d['Idle Mean'] == 7_000_000.0
        assert d['Idle Std'] == 0.0
        assert d['Idle Min'] == 7_000_000.0
        assert d['Idle Max'] == 7_000_000.0

    def test_single_packet_bursts_active_zero(self):
        # Each burst has 1 packet (duration=0)
        rec = _make_rec()
        _upd(rec, 0.0)                     # burst1: 1 packet
        _upd(rec, 0.0 + THRESH_S + 1.0)   # idle gap, then burst2: 1 packet
        d = _d(rec)
        assert d['Active Mean'] == 0.0  # both durations = 0
        assert d['Idle Mean'] == (THRESH_S + 1.0) * 1_000_000


# ---------------------------------------------------------------------------
# Multiple idle gaps
# ---------------------------------------------------------------------------

class TestMultipleIdleGaps:

    def test_three_bursts_two_idle_gaps(self):
        # burst1: 0-1s, idle: 6s, burst2: 7-9s, idle: 8s, burst3: 17-20s
        rec = _make_rec()
        _upd(rec, 0.0); _upd(rec, 1.0)          # burst1: 1_000_000
        _upd(rec, 7.0); _upd(rec, 9.0)          # burst2: 2_000_000; idle1: 6_000_000
        _upd(rec, 17.0); _upd(rec, 20.0)        # burst3: 3_000_000; idle2: 8_000_000
        d = _d(rec)
        # Active: 3 periods: 1e6, 2e6, 3e6 -> mean=2e6
        assert d['Active Mean'] == 2_000_000.0
        assert d['Active Min'] == 1_000_000.0
        assert d['Active Max'] == 3_000_000.0
        # Active Std: pop_std of [1e6, 2e6, 3e6] = sqrt(2/3) * 1e6
        expected_std = math.sqrt(((1e6-2e6)**2 + (2e6-2e6)**2 + (3e6-2e6)**2) / 3)
        assert abs(d['Active Std'] - expected_std) < 1.0

    def test_three_bursts_idle_stats(self):
        rec = _make_rec()
        _upd(rec, 0.0); _upd(rec, 1.0)
        _upd(rec, 7.0); _upd(rec, 9.0)          # idle1 = 6_000_000
        _upd(rec, 17.0); _upd(rec, 20.0)        # idle2 = 8_000_000
        d = _d(rec)
        # Idle: [6_000_000, 8_000_000] -> mean=7e6, min=6e6, max=8e6
        assert d['Idle Mean'] == 7_000_000.0
        assert d['Idle Min'] == 6_000_000.0
        assert d['Idle Max'] == 8_000_000.0
        # pop_std: sqrt(((6e6-7e6)^2 + (8e6-7e6)^2) / 2) = 1_000_000
        assert abs(d['Idle Std'] - 1_000_000.0) < 1.0


# ---------------------------------------------------------------------------
# Bidirectional traffic
# ---------------------------------------------------------------------------

class TestBidirectionalTraffic:

    def test_idle_detection_across_directions(self):
        # Active/Idle tracks all packets regardless of direction
        rec = _make_rec()
        _upd(rec, 0.0, is_forward=True)
        _upd(rec, 1.0, is_forward=False)   # still same burst (gap=1s)
        _upd(rec, 8.0, is_forward=True)    # idle gap = 7s >= 5s threshold
        _upd(rec, 9.0, is_forward=False)
        d = _d(rec)
        # burst1: 0-1s = 1_000_000; burst2 (open): 8-9s = 1_000_000
        assert d['Active Mean'] == 1_000_000.0
        assert d['Idle Mean'] == 7_000_000.0

    def test_mixed_direction_single_burst(self):
        rec = _make_rec()
        for t in [0.0, 0.3, 0.6, 0.9]:
            _upd(rec, t, is_forward=(t < 0.5))
        d = _d(rec)
        # All 4 packets in one burst: active = 0.9s = 900_000 us
        assert abs(d['Active Mean'] - 900_000.0) < 1.0
        assert d['Idle Mean'] == 0.0


# ---------------------------------------------------------------------------
# Flow expiry and snapshot immutability
# ---------------------------------------------------------------------------

class TestFlowExpiry:

    def test_snapshot_is_consistent(self):
        from src.live.flow_tracker import Flow_Tracker
        ft = Flow_Tracker()
        ft.update('1.1.1.1', '2.2.2.2', 1000, 80, 6, 100, 40, 0, BASE_TS)
        ft.update('1.1.1.1', '2.2.2.2', 1000, 80, 6, 100, 40, 0, BASE_TS + 1.0)
        df = ft.snapshot()
        assert 'Active Mean' in df.columns
        assert 'Idle Mean' in df.columns
        assert df['Active Mean'].iloc[0] == 1_000_000.0

    def test_multiple_snapshots_do_not_accumulate_last_burst(self):
        # Calling to_dict twice should return same Active Mean
        rec = _make_rec()
        _upd(rec, 0.0)
        _upd(rec, 1.0)
        d1 = _d(rec)
        d2 = _d(rec)
        assert d1['Active Mean'] == d2['Active Mean']
        assert d1['Active Std'] == d2['Active Std']

    def test_adding_packet_after_snapshot_updates_correctly(self):
        rec = _make_rec()
        _upd(rec, 0.0); _upd(rec, 1.0)   # burst1 ends, snapshot
        d1 = _d(rec)
        assert d1['Active Mean'] == 1_000_000.0

        # Now idle gap then new packet
        _upd(rec, 1.0 + THRESH_S + 2.0)  # burst2: single packet
        d2 = _d(rec)
        # burst1: 1_000_000, burst2: 0 -> mean=500_000
        assert d2['Active Mean'] == 500_000.0
        assert d2['Idle Mean'] > 0.0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:

    def test_zero_length_active_periods_do_not_raise(self):
        rec = _make_rec()
        _upd(rec, 0.0)
        _upd(rec, THRESH_S + 1.0)   # idle gap
        _upd(rec, THRESH_S + 1.0 + THRESH_S + 2.0)  # second idle gap
        d = _d(rec)
        # Both bursts are single-packet: active durations = 0
        assert d['Active Mean'] == 0.0
        assert d['Idle Mean'] > 0.0

    def test_all_69_features_present_in_snapshot(self):
        from src.live.feature_constants import ALL_69_FEATURES
        from src.live.flow_tracker import Flow_Tracker
        ft = Flow_Tracker()
        ft.update('1.1.1.1', '2.2.2.2', 1000, 80, 6, 100, 40, 0, BASE_TS)
        ft.update('1.1.1.1', '2.2.2.2', 1000, 80, 6, 100, 40, 0, BASE_TS + 1.0)
        df = ft.snapshot()
        for feat in ALL_69_FEATURES:
            assert feat in df.columns, f"Missing: {feat}"

    def test_active_idle_zero_when_no_idle_gap(self):
        rec = _make_rec()
        for t in [0.0, 0.5, 1.0, 1.5, 2.0]:
            _upd(rec, t)
        d = _d(rec)
        assert d['Idle Mean'] == 0.0
        assert d['Idle Std'] == 0.0
        assert d['Idle Max'] == 0.0
        assert d['Idle Min'] == 0.0

    def test_population_std_matches_welford(self):
        # Verify our std formula: sqrt(sum((xi-mean)^2) / n)
        import numpy as np
        values = [1_000_000.0, 2_000_000.0, 3_000_000.0]
        expected_std = np.std(values)   # numpy uses population std by default
        rec = _make_rec()
        _upd(rec, 0.0); _upd(rec, 1.0)             # burst1: 1_000_000
        _upd(rec, 1.0 + THRESH_S + 1.0)
        _upd(rec, 1.0 + THRESH_S + 1.0 + 2.0)      # burst2: 2_000_000; idle: THRESH+1s
        _upd(rec, 1.0 + THRESH_S + 1.0 + 2.0 + THRESH_S + 1.0)
        _upd(rec, 1.0 + THRESH_S + 1.0 + 2.0 + THRESH_S + 1.0 + 3.0)  # burst3: 3_000_000
        d = _d(rec)
        assert abs(d['Active Std'] - expected_std) < 1.0
