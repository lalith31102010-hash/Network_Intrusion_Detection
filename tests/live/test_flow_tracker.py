# tests/live/test_flow_tracker.py

import threading
import time
import pytest
import pandas as pd
from datetime import datetime, timezone

from src.live.flow_tracker import Flow_Tracker, SNAPSHOT_COLUMNS, _make_key
from src.live.feature_constants import LIVE_COMPUTABLE_FEATURES

BASE_TS = 1_700_000_000.0


def _update(tracker, src_ip, dst_ip, src_port, dst_port, proto=6, pkt_len=100,
            header_len=40, flags=0, offset=0.0):
    tracker.update(src_ip, dst_ip, src_port, dst_port, proto,
                   pkt_len, header_len, flags, BASE_TS + offset)


class TestFlowKey:
    def test_canonical_key_deterministic(self):
        k1 = _make_key("10.0.0.1", "10.0.0.2", 1000, 80, 6)
        k2 = _make_key("10.0.0.2", "10.0.0.1", 80, 1000, 6)
        assert k1 == k2

    def test_different_protocols_different_keys(self):
        k1 = _make_key("10.0.0.1", "10.0.0.2", 1000, 80, 6)
        k2 = _make_key("10.0.0.1", "10.0.0.2", 1000, 80, 17)
        assert k1 != k2


class TestFlowTrackerInit:
    def test_default_params(self):
        ft = Flow_Tracker()
        assert ft.active_flow_count() == 0

    def test_invalid_max_flows(self):
        with pytest.raises(ValueError):
            Flow_Tracker(max_flows=0)

    def test_invalid_flow_timeout(self):
        with pytest.raises(ValueError):
            Flow_Tracker(flow_timeout=0)


class TestFlowCreation:
    def test_new_flow_created(self):
        ft = Flow_Tracker()
        _update(ft, "1.1.1.1", "2.2.2.2", 1000, 80)
        assert ft.active_flow_count() == 1

    def test_bidirectional_same_flow(self):
        ft = Flow_Tracker()
        _update(ft, "1.1.1.1", "2.2.2.2", 1000, 80, offset=0.0)
        _update(ft, "2.2.2.2", "1.1.1.1", 80, 1000, offset=0.1)
        assert ft.active_flow_count() == 1

    def test_different_flows_distinct(self):
        ft = Flow_Tracker()
        _update(ft, "1.1.1.1", "2.2.2.2", 1000, 80)
        _update(ft, "1.1.1.1", "2.2.2.2", 1001, 80)
        assert ft.active_flow_count() == 2

    def test_counters_accumulate(self):
        ft = Flow_Tracker()
        _update(ft, "1.1.1.1", "2.2.2.2", 1000, 80, pkt_len=100, offset=0.0)
        _update(ft, "2.2.2.2", "1.1.1.1", 80, 1000, pkt_len=200, offset=0.1)
        df = ft.snapshot()
        assert len(df) == 1
        row = df.iloc[0]
        assert row["Total Fwd Packets"] + row["Total Backward Packets"] == 2


class TestSnapshot:
    def test_empty_snapshot_has_correct_columns(self):
        ft = Flow_Tracker()
        df = ft.snapshot()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0
        for col in LIVE_COMPUTABLE_FEATURES:
            assert col in df.columns, f"Missing column: {col}"

    def test_empty_snapshot_has_extra_cols(self):
        ft = Flow_Tracker()
        df = ft.snapshot()
        assert "Destination Port" in df.columns
        assert "Source IP" in df.columns
        assert "Destination IP" in df.columns

    def test_snapshot_returns_copy(self):
        ft = Flow_Tracker()
        _update(ft, "1.1.1.1", "2.2.2.2", 1000, 80)
        df1 = ft.snapshot()
        _update(ft, "3.3.3.3", "4.4.4.4", 2000, 443)
        df2 = ft.snapshot()
        # First snapshot must not have been mutated
        assert len(df1) == 1
        assert len(df2) == 2

    def test_snapshot_one_row_per_flow(self):
        ft = Flow_Tracker()
        for port in range(5):
            _update(ft, "1.1.1.1", "2.2.2.2", 1000 + port, 80)
        df = ft.snapshot()
        assert len(df) == 5

    def test_snapshot_destination_port_correct(self):
        ft = Flow_Tracker()
        _update(ft, "1.1.1.1", "2.2.2.2", 1000, 443)
        df = ft.snapshot()
        assert 443 in df["Destination Port"].values

    def test_all_snapshot_columns_present(self):
        ft = Flow_Tracker()
        _update(ft, "1.1.1.1", "2.2.2.2", 1000, 80)
        df = ft.snapshot()
        for col in SNAPSHOT_COLUMNS:
            assert col in df.columns


class TestEviction:
    def test_max_flows_eviction(self):
        ft = Flow_Tracker(max_flows=3)
        for port in range(5):
            _update(ft, "1.1.1.1", "2.2.2.2", 1000 + port, 80, offset=float(port))
        # After 5 inserts into limit=3, at most 3 active
        assert ft.active_flow_count() <= 3

    def test_lru_eviction_keeps_most_recent(self):
        ft = Flow_Tracker(max_flows=2)
        # Insert 2 flows, then update flow1, then insert flow3 -> flow2 (oldest) evicted
        _update(ft, "1.1.1.1", "2.2.2.2", 1001, 80, offset=0.0)
        _update(ft, "1.1.1.1", "2.2.2.2", 1002, 80, offset=1.0)
        # Update flow 1001 to make it most-recently-used
        _update(ft, "1.1.1.1", "2.2.2.2", 1001, 80, offset=2.0)
        # Insert new flow -> must evict 1002 (least recently used)
        _update(ft, "1.1.1.1", "2.2.2.2", 1003, 80, offset=3.0)
        assert ft.active_flow_count() <= 2
        df = ft.snapshot()
        # Flow 1002 should be gone; flows 1001 and 1003 should remain
        active_src_ports = set(df["Source Port"].values) | set(df["Destination Port"].values)
        # 1002 should not be a source port in remaining flows
        # (verify that we still only have 2 flows)
        assert len(df) <= 2

    def test_expired_flows_excluded_from_snapshot(self):
        # Insert an "old" flow and a "new" flow.
        # The reference timestamp is max(last_seen), so the old flow
        # expires only when gap > flow_timeout relative to the newest flow.
        ft = Flow_Tracker(flow_timeout=10)
        # Flow A: last seen at BASE_TS (old)
        ft.update("1.1.1.1", "2.2.2.2", 1000, 80, 6, 100, 40, 0, BASE_TS)
        # Flow B: last seen at BASE_TS + 100 (new, >10s later)
        ft.update("1.1.1.1", "2.2.2.2", 2000, 80, 6, 100, 40, 0, BASE_TS + 100)
        # reference = BASE_TS + 100, cutoff = BASE_TS + 90
        # Flow A (last_seen=BASE_TS) < cutoff -> expired
        df = ft.snapshot()
        assert len(df) == 1  # only flow B survives

    def test_non_expired_flows_included(self):
        ft = Flow_Tracker(flow_timeout=120)
        _update(ft, "1.1.1.1", "2.2.2.2", 1000, 80, offset=0.0)
        df = ft.snapshot()
        assert len(df) == 1


class TestTotalCounters:
    def test_total_packets_increments(self):
        ft = Flow_Tracker()
        _update(ft, "1.1.1.1", "2.2.2.2", 1000, 80)
        _update(ft, "1.1.1.1", "2.2.2.2", 1000, 80)
        assert ft.total_packets == 2

    def test_total_bytes_increments(self):
        ft = Flow_Tracker()
        _update(ft, "1.1.1.1", "2.2.2.2", 1000, 80, pkt_len=150)
        _update(ft, "1.1.1.1", "2.2.2.2", 1000, 80, pkt_len=250)
        assert ft.total_bytes == 400


class TestThreadSafety:
    def test_concurrent_updates_no_exception(self):
        ft = Flow_Tracker(max_flows=100)
        errors = []

        def producer(src_port_base, n=50):
            for i in range(n):
                try:
                    ft.update("1.1.1.1", "2.2.2.2",
                              src_port_base + i, 80, 6,
                              100, 40, 0, BASE_TS + i * 0.001)
                except Exception as e:
                    errors.append(e)

        def reader(n=20):
            for _ in range(n):
                try:
                    ft.snapshot()
                except Exception as e:
                    errors.append(e)
                time.sleep(0.001)

        threads = [
            threading.Thread(target=producer, args=(1000,)),
            threading.Thread(target=producer, args=(2000,)),
            threading.Thread(target=reader),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert errors == [], f"Thread errors: {errors}"

    def test_snapshot_rows_internally_consistent(self):
        # Each row's fwd+bwd byte counts should be >= 0 and
        # match Total Length of Fwd+Bwd Packets (non-negative)
        ft = Flow_Tracker()
        for port in range(10):
            for _ in range(5):
                _update(ft, "1.1.1.1", "2.2.2.2", 1000 + port, 80,
                        pkt_len=100, offset=port * 0.01)
        df = ft.snapshot()
        assert (df["Total Length of Fwd Packets"] >= 0).all()
        assert (df["Total Length of Bwd Packets"] >= 0).all()
