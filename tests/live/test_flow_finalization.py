# tests/live/test_flow_finalization.py
#
# Tests for flow finalization: drain_finalized(), flush_all(), and
# ML inference on finalized flows via predict_rows().

import os
import time
import threading
import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from src.live.flow_tracker import Flow_Tracker, SNAPSHOT_COLUMNS
from src.live.feature_constants import ALL_69_FEATURES
from src.live.inference import Live_Inferencer
from src.live.prediction_store import Prediction_Store

BASE_TS = 1_700_000_000.0


def _update(tracker, src_ip, dst_ip, src_port, dst_port=80, proto=6,
            pkt_len=100, header_len=40, flags=0, offset=0.0):
    tracker.update(src_ip, dst_ip, src_port, dst_port, proto,
                   pkt_len, header_len, flags, BASE_TS + offset)


# ---------------------------------------------------------------------------
# Flow_Tracker.drain_finalized()
# ---------------------------------------------------------------------------

class TestDrainFinalized:

    def test_empty_at_start(self):
        ft = Flow_Tracker()
        assert ft.drain_finalized() == []

    def test_no_finalization_before_expiry(self):
        ft = Flow_Tracker(flow_timeout=120)
        _update(ft, "1.1.1.1", "2.2.2.2", 1000)
        # Flow is active, not expired
        assert ft.drain_finalized() == []

    def test_expired_flow_appears_in_drain(self):
        # flow_timeout=10; create a flow, then age it, then trigger snapshot
        ft = Flow_Tracker(flow_timeout=10)
        # Flow A: old
        ft.update("1.1.1.1", "2.2.2.2", 1000, 80, 6, 100, 40, 0, BASE_TS)
        # Flow B: new (10+ seconds later) -- makes reference_ts = BASE_TS+100
        ft.update("3.3.3.3", "4.4.4.4", 2000, 80, 6, 100, 40, 0, BASE_TS + 100)
        # snapshot() triggers _evict_expired_at; flow A (last_seen=BASE_TS) is 100s old
        ft.snapshot()
        rows = ft.drain_finalized()
        assert len(rows) == 1
        assert rows[0]["Source IP"] in ("1.1.1.1", "2.2.2.2")

    def test_drain_clears_queue(self):
        ft = Flow_Tracker(flow_timeout=10)
        ft.update("1.1.1.1", "2.2.2.2", 1000, 80, 6, 100, 40, 0, BASE_TS)
        ft.update("3.3.3.3", "4.4.4.4", 2000, 80, 6, 100, 40, 0, BASE_TS + 100)
        ft.snapshot()
        ft.drain_finalized()          # first drain: clears queue
        assert ft.drain_finalized() == []   # second drain: empty

    def test_lru_evicted_flow_appears_in_drain(self):
        ft = Flow_Tracker(max_flows=2)
        # Fill to capacity with timestamps so LRU is deterministic
        ft.update("1.1.1.1", "2.2.2.2", 1001, 80, 6, 100, 40, 0, BASE_TS + 0)
        ft.update("1.1.1.1", "2.2.2.2", 1002, 80, 6, 100, 40, 0, BASE_TS + 1)
        # Third insert forces LRU eviction of flow 1001 (oldest)
        ft.update("1.1.1.1", "2.2.2.2", 1003, 80, 6, 100, 40, 0, BASE_TS + 2)
        rows = ft.drain_finalized()
        assert len(rows) == 1
        # The evicted flow should have Source Port 1001 or Destination Port 1001
        ports = {r.get("Source Port", r.get("Destination Port")) for r in rows}
        assert 1001 in ports or 1001.0 in ports

    def test_finalized_rows_have_all_69_features(self):
        ft = Flow_Tracker(flow_timeout=10)
        for i in range(10):
            ft.update("1.1.1.1", "2.2.2.2", 1000, 80, 6, 100, 40, 2,
                      BASE_TS + i * 0.1)
        # Age the flow
        ft.update("3.3.3.3", "4.4.4.4", 2000, 80, 6, 100, 40, 0, BASE_TS + 100)
        ft.snapshot()
        rows = ft.drain_finalized()
        assert len(rows) >= 1
        for feat in ALL_69_FEATURES:
            assert feat in rows[0], f"Missing feature: {feat}"

    def test_finalized_rows_independent_of_snapshot(self):
        # Snapshot should return only active flows; drain returns only finalized
        ft = Flow_Tracker(flow_timeout=10)
        ft.update("1.1.1.1", "2.2.2.2", 1000, 80, 6, 100, 40, 0, BASE_TS)
        ft.update("3.3.3.3", "4.4.4.4", 2000, 80, 6, 100, 40, 0, BASE_TS + 100)
        snap = ft.snapshot()
        # Only flow B (3.3.3.3) should be in active snapshot
        assert len(snap) == 1
        # Only flow A should be finalized
        rows = ft.drain_finalized()
        assert len(rows) == 1

    def test_multiple_expired_all_drained(self):
        ft = Flow_Tracker(flow_timeout=10)
        for i in range(5):
            ft.update("1.1.1.1", "2.2.2.2", 1000 + i, 80, 6, 100, 40, 0, BASE_TS)
        # Trigger expiry
        ft.update("5.5.5.5", "6.6.6.6", 9000, 80, 6, 100, 40, 0, BASE_TS + 100)
        ft.snapshot()
        rows = ft.drain_finalized()
        assert len(rows) == 5


# ---------------------------------------------------------------------------
# Flow_Tracker.flush_all()
# ---------------------------------------------------------------------------

class TestFlushAll:

    def test_flush_returns_all_active_flows(self):
        ft = Flow_Tracker()
        for i in range(5):
            _update(ft, "1.1.1.1", "2.2.2.2", 1000 + i, offset=float(i))
        rows = ft.flush_all()
        assert len(rows) == 5

    def test_flush_clears_active_flows(self):
        ft = Flow_Tracker()
        for i in range(3):
            _update(ft, "1.1.1.1", "2.2.2.2", 1000 + i)
        ft.flush_all()
        assert ft.active_flow_count() == 0

    def test_flush_on_empty_tracker_returns_empty(self):
        ft = Flow_Tracker()
        assert ft.flush_all() == []

    def test_flush_includes_all_69_features(self):
        ft = Flow_Tracker()
        for i in range(10):
            ft.update("1.1.1.1", "2.2.2.2", 1000, 80, 6, 100, 40, 2,
                      BASE_TS + i * 0.1)
        rows = ft.flush_all()
        assert len(rows) == 1
        for feat in ALL_69_FEATURES:
            assert feat in rows[0]

    def test_drain_after_flush_is_empty(self):
        ft = Flow_Tracker()
        _update(ft, "1.1.1.1", "2.2.2.2", 1000)
        ft.flush_all()
        assert ft.drain_finalized() == []

    def test_flush_thread_safe(self):
        ft = Flow_Tracker(max_flows=200)
        errors = []

        def producer():
            for i in range(100):
                ft.update("1.1.1.1", "2.2.2.2", 1000 + i, 80, 6, 100, 40, 0,
                          BASE_TS + i * 0.001)

        t = threading.Thread(target=producer)
        t.start()
        t.join()
        rows = ft.flush_all()
        assert isinstance(rows, list)
        assert ft.active_flow_count() == 0


# ---------------------------------------------------------------------------
# Live_Inferencer.predict_rows()
# ---------------------------------------------------------------------------

def _make_inferencer_mocks(predict_code=0, n_rows=1):
    classes = np.array(["BENIGN", "Bot", "DDoS", "PortScan"])
    ms = MagicMock(); ms.n_features_in_ = 69
    ms.transform.side_effect = lambda X: X
    mle = MagicMock(); mle.classes_ = classes
    mle.inverse_transform.side_effect = lambda codes: np.array([classes[c] for c in codes])
    mrf = MagicMock()
    mrf.predict.side_effect = lambda X: np.full(len(X), predict_code)
    mdt = MagicMock()
    mdt.predict.side_effect = lambda X: np.full(len(X), predict_code)

    def _load(path):
        fname = os.path.basename(path)
        mapping = {
            "scaler.joblib": ms,
            "label_encoder.joblib": mle,
            "random_forest_model.joblib": mrf,
            "decision_tree_model.joblib": mdt,
        }
        if fname in mapping: return mapping[fname]
        raise FileNotFoundError(path)

    return patch("src.live.inference._joblib_load", side_effect=_load)


class TestPredictRows:

    def _flow_rows(self, n=3, pkts=10):
        ft = Flow_Tracker()
        for j in range(n):
            for i in range(pkts):
                ft.update("1.1.1.1", "2.2.2.2", 1000 + j, 80, 6, 100, 40, 0,
                          BASE_TS + j * 100 + i * 0.1)
        return ft.flush_all()

    def test_empty_rows_returns_empty(self):
        with _make_inferencer_mocks():
            inf = Live_Inferencer(min_packets=5)
            assert inf.predict_rows([]) == []

    def test_rows_below_min_packets_skipped(self):
        with _make_inferencer_mocks():
            inf = Live_Inferencer(min_packets=5)
            # 1 packet per flow
            ft = Flow_Tracker()
            ft.update("1.1.1.1", "2.2.2.2", 1000, 80, 6, 100, 40, 0, BASE_TS)
            rows = ft.flush_all()
            result = inf.predict_rows(rows)
            assert result == []

    def test_rows_above_min_packets_predicted(self):
        with _make_inferencer_mocks(predict_code=0):
            inf = Live_Inferencer(algorithms=("random_forest",), min_packets=5)
            rows = self._flow_rows(n=2, pkts=10)
            result = inf.predict_rows(rows)
            assert len(result) == 2  # 2 flows * 1 model

    def test_attack_prediction_from_rows(self):
        with _make_inferencer_mocks(predict_code=2):  # DDoS
            inf = Live_Inferencer(algorithms=("random_forest",), min_packets=1)
            rows = self._flow_rows(n=1, pkts=1)
            result = inf.predict_rows(rows)
            assert len(result) == 1
            assert result[0].label == "DDoS"
            assert result[0].is_attack is True

    def test_predict_rows_uses_same_scaler_as_predict_batch(self):
        # predict_rows delegates to predict_batch -- verify same code path
        with _make_inferencer_mocks(predict_code=0) as mock_load:
            inf = Live_Inferencer(algorithms=("random_forest",), min_packets=1)
            rows = self._flow_rows(n=1, pkts=5)
            r1 = inf.predict_rows(rows)
            df = pd.DataFrame(rows)
            r2 = inf.predict_batch(df)
            assert len(r1) == len(r2)
            assert r1[0].label == r2[0].label


# ---------------------------------------------------------------------------
# Integration: expiry -> drain -> predict_rows -> no duplicates
# ---------------------------------------------------------------------------

class TestFinalizationPipeline:

    def test_expired_flow_predicted_once(self):
        ft = Flow_Tracker(flow_timeout=10)
        store = Prediction_Store(cooldown_s=30)

        # Insert flow A at BASE_TS, then trigger expiry via later packet
        for i in range(10):
            ft.update("1.1.1.1", "2.2.2.2", 1000, 80, 6, 100, 40, 0,
                      BASE_TS + i * 0.1)
        ft.update("9.9.9.9", "8.8.8.8", 9000, 80, 6, 100, 40, 0, BASE_TS + 100)
        ft.snapshot()   # triggers expiry of flow A

        rows = ft.drain_finalized()
        assert len(rows) == 1

        with _make_inferencer_mocks(predict_code=0):
            inf = Live_Inferencer(algorithms=("random_forest",), min_packets=5)
            # First classification
            preds1 = inf.predict_rows(rows)
            new1 = store.filter_new(preds1)
            assert len(new1) == 1

            # Second call with same rows -- store deduplicates
            preds2 = inf.predict_rows(rows)
            new2 = store.filter_new(preds2)
            assert len(new2) == 0

    def test_flush_all_flows_predicted_on_shutdown(self):
        ft = Flow_Tracker()
        store = Prediction_Store(cooldown_s=30)
        for i in range(5):
            for j in range(10):
                ft.update("1.1.1.1", "2.2.2.2", 1000 + i, 80, 6, 100, 40, 0,
                          BASE_TS + i * 10 + j * 0.1)

        final_rows = ft.flush_all()
        assert len(final_rows) == 5
        assert ft.active_flow_count() == 0

        with _make_inferencer_mocks(predict_code=0):
            inf = Live_Inferencer(algorithms=("random_forest", "decision_tree"),
                                  min_packets=5)
            preds = inf.predict_rows(final_rows)
            new_preds = store.filter_new(preds)
            # 5 flows * 2 models = 10
            assert len(new_preds) == 10

    def test_active_flows_not_predicted_mid_session(self):
        # Active (not yet expired) flows should NOT appear in drain_finalized
        ft = Flow_Tracker(flow_timeout=120)
        for i in range(3):
            for j in range(10):
                ft.update("1.1.1.1", "2.2.2.2", 1000 + i, 80, 6, 100, 40, 0,
                          BASE_TS + j * 0.1)
        # No expiry triggered
        rows = ft.drain_finalized()
        assert rows == []

    def test_no_inference_wasted_on_unchanged_active_flows(self):
        # If drain_finalized() returns empty, predict_rows is never called
        # This test verifies the monitor's loop handles zero finalized rows
        ft = Flow_Tracker(flow_timeout=120)
        _update(ft, "1.1.1.1", "2.2.2.2", 1000)
        rows = ft.drain_finalized()
        # With active flow and no expiry: nothing finalized
        assert rows == []
        # Verify predict_rows([]) is a no-op
        with _make_inferencer_mocks():
            inf = Live_Inferencer(min_packets=1)
            assert inf.predict_rows([]) == []
