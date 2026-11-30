# tests/live/test_prediction_store.py
#
# Tests for Prediction_Store deduplication and _SessionStats cumulative counters.

import time
import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from unittest.mock import patch, MagicMock
import os

from src.live.inference import Prediction, Live_Inferencer
from src.live.prediction_store import Prediction_Store
from src.live.feature_constants import ALL_69_FEATURES
from src.live.monitor import _SessionStats


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pred(flow_key=None, model="random_forest", label="BENIGN", is_attack=False):
    if flow_key is None:
        flow_key = ("1.1.1.1", "2.2.2.2", 1000, 80, 6)
    return Prediction(
        flow_key=flow_key,
        model_name=model,
        label=label,
        class_code=0 if label == "BENIGN" else 2,
        is_attack=is_attack,
        predicted_at=datetime.now(timezone.utc),
    )


def _attack(flow_key=None, model="random_forest"):
    return _pred(flow_key=flow_key, model=model, label="DDoS", is_attack=True)


def _make_snapshot(n=5):
    rows = []
    for i in range(n):
        row = {feat: float(i + 1) for feat in ALL_69_FEATURES}
        row["Source IP"] = f"10.0.0.{i+1}"
        row["Destination IP"] = "1.1.1.1"
        row["Source Port"] = 1000 + i
        row["Destination Port"] = 80
        row["Protocol"] = 6
        row["Total Fwd Packets"] = 10.0
        row["Total Backward Packets"] = 8.0
        rows.append(row)
    return pd.DataFrame(rows)


def _make_inferencer_mocks(predict_code=0):
    classes = np.array(["BENIGN", "Bot", "DDoS", "PortScan"])
    ms = MagicMock()
    ms.n_features_in_ = 69
    # transform returns same shape as input
    ms.transform.side_effect = lambda X: X
    mle = MagicMock()
    mle.classes_ = classes
    mle.inverse_transform.side_effect = lambda codes: np.array([classes[c] for c in codes])
    mrf = MagicMock()
    # predict returns one code per row in input
    mrf.predict.side_effect = lambda X: np.full(len(X), predict_code)
    mdt = MagicMock()
    mdt.predict.side_effect = lambda X: np.full(len(X), predict_code)

    def _load(path):
        fname = os.path.basename(path)
        if fname == "scaler.joblib":          return ms
        if fname == "label_encoder.joblib":   return mle
        if fname == "random_forest_model.joblib": return mrf
        if fname == "decision_tree_model.joblib": return mdt
        raise FileNotFoundError(path)

    return patch("src.live.inference._joblib_load", side_effect=_load)


# ---------------------------------------------------------------------------
# Prediction_Store: first vs repeated predictions
# ---------------------------------------------------------------------------

class TestPredictionStoreSemantics:

    def test_first_prediction_accepted(self):
        store = Prediction_Store(cooldown_s=30)
        p = _pred()
        result = store.filter_new([p])
        assert len(result) == 1

    def test_repeated_prediction_suppressed_within_cooldown(self):
        store = Prediction_Store(cooldown_s=30)
        p = _pred()
        store.filter_new([p])         # first: accepted
        result = store.filter_new([p])  # repeat within 30s: suppressed
        assert result == []

    def test_suppressed_count_correct(self):
        store = Prediction_Store(cooldown_s=30)
        p = _pred()
        store.filter_new([p])  # accepted
        store.filter_new([p])  # suppressed
        store.filter_new([p])  # suppressed
        # 2 suppressions, still only 1 accepted
        # (store doesn't expose suppressed count directly; test via filter_new return)
        assert store.total_tracked() == 1

    def test_different_models_same_flow_both_accepted(self):
        # RF and DT for the same flow must NOT be treated as duplicates
        store = Prediction_Store(cooldown_s=30)
        rf_pred = _pred(model="random_forest")
        dt_pred = _pred(model="decision_tree")
        result = store.filter_new([rf_pred, dt_pred])
        assert len(result) == 2

    def test_different_models_repeated_both_suppressed(self):
        store = Prediction_Store(cooldown_s=30)
        rf_pred = _pred(model="random_forest")
        dt_pred = _pred(model="decision_tree")
        store.filter_new([rf_pred, dt_pred])
        result = store.filter_new([rf_pred, dt_pred])
        assert result == []

    def test_different_flow_keys_both_accepted(self):
        store = Prediction_Store(cooldown_s=30)
        p1 = _pred(flow_key=("1.1.1.1", "2.2.2.2", 1000, 80, 6))
        p2 = _pred(flow_key=("3.3.3.3", "4.4.4.4", 2000, 443, 6))
        result = store.filter_new([p1, p2])
        assert len(result) == 2

    def test_expired_cooldown_allows_re_prediction(self):
        store = Prediction_Store(cooldown_s=0.01)
        p = _pred()
        store.filter_new([p])
        time.sleep(0.02)
        result = store.filter_new([p])
        assert len(result) == 1

    def test_attack_and_benign_same_flow_different_model(self):
        # RF says attack, DT says benign -- both are distinct predictions
        store = Prediction_Store(cooldown_s=30)
        rf_attack = _attack(model="random_forest")
        dt_benign = _pred(model="decision_tree")
        result = store.filter_new([rf_attack, dt_benign])
        assert len(result) == 2


# ---------------------------------------------------------------------------
# Prediction_Store: first cycle generates predictions, second cycle suppresses
# ---------------------------------------------------------------------------

class TestFirstVsSecondCycle:

    def test_first_cycle_produces_predictions(self):
        store = Prediction_Store(cooldown_s=30)
        preds = [_pred(flow_key=("1.1.1.1", "2.2.2.2", 1000 + i, 80, 6)) for i in range(5)]
        result = store.filter_new(preds)
        assert len(result) == 5

    def test_second_cycle_same_flows_all_suppressed(self):
        store = Prediction_Store(cooldown_s=30)
        preds = [_pred(flow_key=("1.1.1.1", "2.2.2.2", 1000 + i, 80, 6)) for i in range(5)]
        store.filter_new(preds)         # cycle 1
        result = store.filter_new(preds)  # cycle 2
        assert result == []             # all suppressed

    def test_new_flow_on_second_cycle_accepted(self):
        store = Prediction_Store(cooldown_s=30)
        p_old = _pred(flow_key=("1.1.1.1", "2.2.2.2", 1000, 80, 6))
        p_new = _pred(flow_key=("5.5.5.5", "6.6.6.6", 9000, 443, 6))
        store.filter_new([p_old])
        result = store.filter_new([p_old, p_new])
        assert len(result) == 1
        assert result[0].flow_key == p_new.flow_key

    def test_86_flows_cycle_1_accepted_cycle_2_suppressed(self):
        # Reproduces the exact scenario from the bug report
        store = Prediction_Store(cooldown_s=30)
        # 43 flows * RF + DT = 86 predictions
        preds = []
        for i in range(43):
            key = ("10.0.0.1", "8.8.8.8", 50000 + i, 443, 6)
            preds.append(_pred(flow_key=key, model="random_forest"))
            preds.append(_pred(flow_key=key, model="decision_tree"))
        # Cycle 1
        cycle1 = store.filter_new(preds)
        assert len(cycle1) == 86   # all 86 accepted
        # Cycle 2 (same flows)
        cycle2 = store.filter_new(preds)
        assert len(cycle2) == 0    # all 86 suppressed


# ---------------------------------------------------------------------------
# _SessionStats cumulative counters
# ---------------------------------------------------------------------------

class TestSessionStats:

    def _make_preds(self, n=3, is_attack=False):
        return [_pred(
            flow_key=("1.1.1.1", "2.2.2.2", 1000 + i, 80, 6),
            is_attack=is_attack,
        ) for i in range(n)]

    def test_initial_state_all_zero(self):
        s = _SessionStats()
        assert s.total_inference_calls == 0
        assert s.total_predictions == 0
        assert s.new_accepted == 0
        assert s.benign_total == 0
        assert s.attack_total == 0
        assert s.suppressed_total == 0
        assert s.error_total == 0
        assert s.recent_predictions == []

    def test_first_cycle_counters(self):
        s = _SessionStats()
        all_preds = self._make_preds(5)
        s.update_cycle(snapshot_flows=10, eligible_flows=5,
                       all_preds=all_preds, new_preds=all_preds, errors=0)
        assert s.total_inference_calls == 1
        assert s.total_predictions == 5
        assert s.new_accepted == 5
        assert s.benign_total == 5
        assert s.attack_total == 0
        assert s.suppressed_total == 0
        assert s.cycle_snapshot_flows == 10
        assert s.cycle_eligible_flows == 5
        assert s.cycle_new == 5

    def test_second_cycle_suppressed_adds_to_suppressed_total(self):
        s = _SessionStats()
        all_preds = self._make_preds(5)
        # Cycle 1: 5 generated, 5 accepted
        s.update_cycle(snapshot_flows=10, eligible_flows=5,
                       all_preds=all_preds, new_preds=all_preds)
        # Cycle 2: 5 generated, 0 accepted (all suppressed)
        s.update_cycle(snapshot_flows=10, eligible_flows=5,
                       all_preds=all_preds, new_preds=[])
        assert s.total_inference_calls == 2
        assert s.total_predictions == 10   # 5 + 5 generated
        assert s.new_accepted == 5         # only cycle 1
        assert s.suppressed_total == 5     # all of cycle 2
        assert s.benign_total == 5         # unchanged after cycle 2

    def test_attack_predictions_counted_separately(self):
        s = _SessionStats()
        benign_preds = self._make_preds(3, is_attack=False)
        attack_preds = self._make_preds(2, is_attack=True)
        all_preds = benign_preds + attack_preds
        s.update_cycle(snapshot_flows=10, eligible_flows=5,
                       all_preds=all_preds, new_preds=all_preds)
        assert s.benign_total == 3
        assert s.attack_total == 2

    def test_errors_accumulate(self):
        s = _SessionStats()
        s.update_cycle(10, 5, [], [], errors=1)
        s.update_cycle(10, 5, [], [], errors=1)
        assert s.error_total == 2

    def test_cycle_counters_overwritten_each_cycle(self):
        s = _SessionStats()
        # Cycle 1: big
        all_preds = self._make_preds(5)
        s.update_cycle(50, 40, all_preds, all_preds)
        # Cycle 2: small
        small_preds = self._make_preds(2)
        s.update_cycle(10, 5, small_preds, small_preds)
        assert s.cycle_snapshot_flows == 10   # cycle 2
        assert s.cycle_new == 2               # cycle 2
        # But session totals accumulated
        assert s.new_accepted == 7            # 5 + 2

    def test_recent_predictions_capped_at_20(self):
        s = _SessionStats()
        # Add 25 predictions across 5 cycles
        for i in range(5):
            preds = [_pred(flow_key=("1.1.1.1", "2.2.2.2", 1000 + i * 10 + j, 80, 6))
                     for j in range(5)]
            s.update_cycle(10, 5, preds, preds)
        assert len(s.recent_predictions) == 20

    def test_recent_predictions_contain_newest(self):
        s = _SessionStats()
        preds_old = [_pred(flow_key=("old", "2.2.2.2", i, 80, 6)) for i in range(15)]
        preds_new = [_pred(flow_key=("new", "2.2.2.2", i, 80, 6)) for i in range(10)]
        s.update_cycle(15, 15, preds_old, preds_old)
        s.update_cycle(10, 10, preds_new, preds_new)
        # Recent should be the last 20 (5 old + 10 new = 15 total, all fit)
        # Actually old fills 15, then new adds 10 = 25 total -> capped to 20
        assert len(s.recent_predictions) == 20
        # Last 10 entries should be from new batch
        assert all(p.flow_key[0] == "new" for p in s.recent_predictions[-10:])


# ---------------------------------------------------------------------------
# Integration: Live_Inferencer -> Prediction_Store -> _SessionStats
# ---------------------------------------------------------------------------

class TestFullCycleIntegration:

    def test_cycle1_all_new_cycle2_all_suppressed(self):
        store = Prediction_Store(cooldown_s=30)
        s = _SessionStats()
        snap = _make_snapshot(n=5)

        with _make_inferencer_mocks(predict_code=0):
            inf = Live_Inferencer(algorithms=("random_forest", "decision_tree"),
                                  min_packets=1)
            # Cycle 1
            all_preds = inf.predict_batch(snap)
            new_preds = store.filter_new(all_preds)
            s.update_cycle(5, 5, all_preds, new_preds)

            assert s.total_predictions == 10   # 5 flows * 2 models
            assert s.new_accepted == 10
            assert s.suppressed_total == 0

            # Cycle 2 same snapshot
            all_preds2 = inf.predict_batch(snap)
            new_preds2 = store.filter_new(all_preds2)
            s.update_cycle(5, 5, all_preds2, new_preds2)

            assert s.total_predictions == 20
            assert s.new_accepted == 10        # unchanged
            assert s.suppressed_total == 10    # all of cycle 2

    def test_rf_and_dt_counted_as_separate_predictions(self):
        store = Prediction_Store(cooldown_s=30)
        s = _SessionStats()
        snap = _make_snapshot(n=3)

        with _make_inferencer_mocks(predict_code=0):
            inf = Live_Inferencer(algorithms=("random_forest", "decision_tree"),
                                  min_packets=1)
            all_preds = inf.predict_batch(snap)
            new_preds = store.filter_new(all_preds)
            s.update_cycle(3, 3, all_preds, new_preds)

        # 3 flows * 2 models = 6; store treats (flow_key, model) as distinct keys
        assert s.new_accepted == 6
        rf_preds = [p for p in new_preds if p.model_name == "random_forest"]
        dt_preds = [p for p in new_preds if p.model_name == "decision_tree"]
        assert len(rf_preds) == 3
        assert len(dt_preds) == 3

    def test_benign_predictions_visible_in_recent(self):
        store = Prediction_Store(cooldown_s=30)
        s = _SessionStats()
        snap = _make_snapshot(n=2)

        with _make_inferencer_mocks(predict_code=0):  # 0 = BENIGN
            inf = Live_Inferencer(algorithms=("random_forest",), min_packets=1)
            all_preds = inf.predict_batch(snap)
            new_preds = store.filter_new(all_preds)
            s.update_cycle(2, 2, all_preds, new_preds)

        assert s.benign_total == 2
        assert s.attack_total == 0
        assert len(s.recent_predictions) == 2
        assert all(not p.is_attack for p in s.recent_predictions)
