# tests/live/test_inference.py
#
# Tests for Live_Inferencer and Prediction_Store.
# All model artifacts are mocked; no real joblib files are loaded.

import os
import time
import threading
import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch, call
from dataclasses import dataclass

from src.live.feature_constants import ALL_69_FEATURES
from src.live.inference import (
    Live_Inferencer,
    Prediction,
    _build_feature_matrix,
    _extract_flow_keys,
    BENIGN_LABEL,
)
from src.live.prediction_store import Prediction_Store


# ---------------------------------------------------------------------------
# Shared fixtures / helpers
# ---------------------------------------------------------------------------

def _make_snapshot(n=3, label_code=0):
    """Build a minimal n-row snapshot with all 69 features and metadata."""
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


def _make_inferencer_mocks(classes=None, predict_codes=None):
    """Return (mock_scaler, mock_le, mock_rf, mock_dt) for patching."""
    if classes is None:
        classes = np.array(["BENIGN", "Bot", "DDoS", "PortScan"])
    if predict_codes is None:
        predict_codes = np.array([0])  # BENIGN by default

    mock_scaler = MagicMock()
    mock_scaler.n_features_in_ = 69
    mock_scaler.transform.side_effect = lambda X: X  # identity transform

    mock_le = MagicMock()
    mock_le.classes_ = classes
    mock_le.inverse_transform.side_effect = lambda codes: np.array([classes[c] for c in codes])

    mock_rf = MagicMock()
    mock_rf.predict.return_value = predict_codes

    mock_dt = MagicMock()
    mock_dt.predict.return_value = predict_codes

    return mock_scaler, mock_le, mock_rf, mock_dt


def _patch_joblib(mock_scaler, mock_le, mock_rf, mock_dt):
    """Patch _joblib_load to return mocks based on filename."""
    def _load(path):
        fname = os.path.basename(path)
        if fname == "scaler.joblib":          return mock_scaler
        if fname == "label_encoder.joblib":   return mock_le
        if fname == "random_forest_model.joblib": return mock_rf
        if fname == "decision_tree_model.joblib": return mock_dt
        raise FileNotFoundError(f"Mock: file not found: {path}")
    return patch("src.live.inference._joblib_load", side_effect=_load)


# ---------------------------------------------------------------------------
# _build_feature_matrix
# ---------------------------------------------------------------------------

class TestBuildFeatureMatrix:

    def test_correct_column_order(self):
        df = _make_snapshot(n=2)
        df["Source IP"] = "1.1.1.1"   # extra metadata column
        X = _build_feature_matrix(df)
        assert X.shape == (2, 69)

    def test_raises_on_missing_column(self):
        df = _make_snapshot(n=1)
        df = df.drop(columns=["Flow Duration"])
        with pytest.raises(ValueError, match="missing"):
            _build_feature_matrix(df)

    def test_raises_on_nan(self):
        df = _make_snapshot(n=1)
        df.loc[0, "Flow Duration"] = float("nan")
        with pytest.raises(ValueError, match="NaN"):
            _build_feature_matrix(df)

    def test_raises_on_inf(self):
        df = _make_snapshot(n=1)
        df.loc[0, "Flow Bytes/s"] = float("inf")
        with pytest.raises(ValueError, match="[Ii]nfinite"):
            _build_feature_matrix(df)

    def test_exact_feature_order(self):
        df = _make_snapshot(n=1)
        # Set each feature to its index in ALL_69_FEATURES
        for i, feat in enumerate(ALL_69_FEATURES):
            df.loc[0, feat] = float(i)
        X = _build_feature_matrix(df)
        for i in range(69):
            assert X[0, i] == float(i), f"Column {i} ({ALL_69_FEATURES[i]}) out of order"


# ---------------------------------------------------------------------------
# Live_Inferencer construction
# ---------------------------------------------------------------------------

class TestInferencerConstruction:

    def test_loads_scaler_and_models(self):
        ms, mle, mrf, mdt = _make_inferencer_mocks()
        with _patch_joblib(ms, mle, mrf, mdt):
            inf = Live_Inferencer(algorithms=("random_forest", "decision_tree"))
        assert "random_forest" in inf.loaded_algorithms
        assert "decision_tree" in inf.loaded_algorithms

    def test_classes_decoded(self):
        ms, mle, mrf, mdt = _make_inferencer_mocks()
        with _patch_joblib(ms, mle, mrf, mdt):
            inf = Live_Inferencer()
        assert "BENIGN" in inf.class_names

    def test_missing_scaler_raises(self):
        with patch("src.live.inference._joblib_load",
                   side_effect=FileNotFoundError("no scaler")):
            with pytest.raises(FileNotFoundError):
                Live_Inferencer()

    def test_scaler_wrong_features_raises(self):
        ms, mle, mrf, mdt = _make_inferencer_mocks()
        ms.n_features_in_ = 68   # wrong
        with _patch_joblib(ms, mle, mrf, mdt):
            with pytest.raises(RuntimeError, match="Scaler"):
                Live_Inferencer()

    def test_unknown_algorithm_raises(self):
        ms, mle, mrf, mdt = _make_inferencer_mocks()
        with _patch_joblib(ms, mle, mrf, mdt):
            with pytest.raises(ValueError, match="Unknown"):
                Live_Inferencer(algorithms=("xgboost",))


# ---------------------------------------------------------------------------
# predict_batch
# ---------------------------------------------------------------------------

class TestPredictBatch:

    def _build(self, predict_codes=None):
        ms, mle, mrf, mdt = _make_inferencer_mocks(predict_codes=predict_codes)
        with _patch_joblib(ms, mle, mrf, mdt):
            inf = Live_Inferencer(min_packets=5)
        return inf, ms

    def test_empty_snapshot_returns_empty(self):
        inf, _ = self._build()
        result = inf.predict_batch(pd.DataFrame(columns=ALL_69_FEATURES))
        assert result == []

    def test_none_snapshot_returns_empty(self):
        inf, _ = self._build()
        assert inf.predict_batch(None) == []

    def test_flows_below_min_packets_skipped(self):
        inf, _ = self._build()
        df = _make_snapshot(n=2)
        df["Total Fwd Packets"] = 1.0
        df["Total Backward Packets"] = 1.0
        result = inf.predict_batch(df)
        assert result == []

    def test_returns_prediction_per_model_per_flow(self):
        ms, mle, mrf, mdt = _make_inferencer_mocks(
            predict_codes=np.array([0, 0, 0])  # 3 flows
        )
        with _patch_joblib(ms, mle, mrf, mdt):
            inf = Live_Inferencer(algorithms=("random_forest", "decision_tree"), min_packets=1)
        df = _make_snapshot(n=3)
        result = inf.predict_batch(df)
        # 3 flows * 2 models = 6 predictions
        assert len(result) == 6

    def test_benign_prediction_not_attack(self):
        ms, mle, mrf, mdt = _make_inferencer_mocks(predict_codes=np.array([0]))
        with _patch_joblib(ms, mle, mrf, mdt):
            inf = Live_Inferencer(algorithms=("random_forest",), min_packets=1)
        df = _make_snapshot(n=1)
        result = inf.predict_batch(df)
        assert len(result) == 1
        assert result[0].label == "BENIGN"
        assert result[0].is_attack is False

    def test_ddos_prediction_is_attack(self):
        classes = np.array(["BENIGN", "Bot", "DDoS", "PortScan"])
        ms, mle, mrf, mdt = _make_inferencer_mocks(
            classes=classes,
            predict_codes=np.array([2])  # DDoS
        )
        mle.inverse_transform.side_effect = lambda codes: np.array([classes[c] for c in codes])
        with _patch_joblib(ms, mle, mrf, mdt):
            inf = Live_Inferencer(algorithms=("random_forest",), min_packets=1)
        df = _make_snapshot(n=1)
        result = inf.predict_batch(df)
        assert len(result) == 1
        assert result[0].label == "DDoS"
        assert result[0].is_attack is True

    def test_scaler_applied_before_model(self):
        # Build fresh mocks without any side_effect on transform
        from sklearn.preprocessing import StandardScaler
        ms = MagicMock()
        ms.n_features_in_ = 69
        scaled_sentinel = np.ones((1, 69)) * 999
        ms.transform.return_value = scaled_sentinel
        # No side_effect so return_value is used

        mle = MagicMock()
        mle.classes_ = np.array(["BENIGN", "Bot", "DDoS", "PortScan"])
        mle.inverse_transform.side_effect = lambda codes: np.array(
            [mle.classes_[c] for c in codes]
        )

        mrf = MagicMock()
        mrf.predict.return_value = np.array([0])
        mdt = MagicMock()

        with _patch_joblib(ms, mle, mrf, mdt):
            inf = Live_Inferencer(algorithms=("random_forest",), min_packets=1)
            df = _make_snapshot(n=1)
            inf.predict_batch(df)
            mrf.predict.assert_called_once()
            call_arg = mrf.predict.call_args[0][0]
            assert np.allclose(call_arg, scaled_sentinel)

    def test_model_exception_returns_empty_not_crash(self):
        ms, mle, mrf, mdt = _make_inferencer_mocks()
        mrf.predict.side_effect = RuntimeError("model broken")
        with _patch_joblib(ms, mle, mrf, mdt):
            inf = Live_Inferencer(algorithms=("random_forest",), min_packets=1)
        df = _make_snapshot(n=1)
        result = inf.predict_batch(df)
        # Exception swallowed; result for RF is empty but no crash
        assert isinstance(result, list)

    def test_prediction_has_correct_flow_key(self):
        ms, mle, mrf, mdt = _make_inferencer_mocks(predict_codes=np.array([0]))
        with _patch_joblib(ms, mle, mrf, mdt):
            inf = Live_Inferencer(algorithms=("random_forest",), min_packets=1)
        df = _make_snapshot(n=1)
        df.loc[0, "Source IP"] = "192.168.1.100"
        df.loc[0, "Destination IP"] = "10.0.0.1"
        df.loc[0, "Source Port"] = 54321.0
        df.loc[0, "Destination Port"] = 443.0
        result = inf.predict_batch(df)
        assert result[0].flow_key[0] == "192.168.1.100"
        assert result[0].flow_key[2] == 54321

    def test_prediction_timestamp_is_utc(self):
        ms, mle, mrf, mdt = _make_inferencer_mocks(predict_codes=np.array([0]))
        with _patch_joblib(ms, mle, mrf, mdt):
            inf = Live_Inferencer(algorithms=("random_forest",), min_packets=1)
        df = _make_snapshot(n=1)
        result = inf.predict_batch(df)
        assert result[0].predicted_at.tzinfo is not None


# ---------------------------------------------------------------------------
# Prediction_Store
# ---------------------------------------------------------------------------

class TestPredictionStore:

    def _make_pred(self, flow_key=None, model="random_forest", label="DDoS"):
        if flow_key is None:
            flow_key = ("1.1.1.1", "2.2.2.2", 1000, 80, 6)
        return Prediction(
            flow_key=flow_key,
            model_name=model,
            label=label,
            class_code=2,
            is_attack=(label != "BENIGN"),
            predicted_at=datetime.now(timezone.utc),
        )

    def test_first_prediction_is_new(self):
        store = Prediction_Store(cooldown_s=30)
        pred = self._make_pred()
        result = store.filter_new([pred])
        assert len(result) == 1

    def test_duplicate_within_cooldown_filtered(self):
        store = Prediction_Store(cooldown_s=3600)
        pred = self._make_pred()
        store.filter_new([pred])   # first: accepted
        result = store.filter_new([pred])   # second within cooldown: filtered
        assert len(result) == 0

    def test_different_flow_key_both_pass(self):
        store = Prediction_Store(cooldown_s=3600)
        p1 = self._make_pred(flow_key=("1.1.1.1", "2.2.2.2", 1000, 80, 6))
        p2 = self._make_pred(flow_key=("3.3.3.3", "4.4.4.4", 2000, 443, 6))
        result = store.filter_new([p1, p2])
        assert len(result) == 2

    def test_same_flow_different_model_both_pass(self):
        store = Prediction_Store(cooldown_s=3600)
        p1 = self._make_pred(model="random_forest")
        p2 = self._make_pred(model="decision_tree")
        result = store.filter_new([p1, p2])
        assert len(result) == 2

    def test_expired_cooldown_allows_re_prediction(self):
        store = Prediction_Store(cooldown_s=0.01)  # 10ms cooldown
        pred = self._make_pred()
        store.filter_new([pred])
        time.sleep(0.02)   # wait for cooldown
        result = store.filter_new([pred])
        assert len(result) == 1

    def test_prune_removes_absent_flows(self):
        store = Prediction_Store()
        pred = self._make_pred(flow_key=("old_ip", "2.2.2.2", 1000, 80, 6))
        store.filter_new([pred])
        # Prune with active_flow_keys that doesn't include "old_ip"
        store.prune(active_flow_keys={("other_ip", "2.2.2.2", 2000, 80, 6)})
        # Now old prediction should be gone
        result = store.filter_new([pred])
        assert len(result) == 1  # allowed again

    def test_total_tracked_increments(self):
        store = Prediction_Store()
        p1 = self._make_pred(flow_key=("1.1.1.1", "2.2.2.2", 1, 80, 6))
        p2 = self._make_pred(flow_key=("1.1.1.1", "2.2.2.2", 2, 80, 6))
        store.filter_new([p1, p2])
        assert store.total_tracked() == 2

    def test_max_entries_eviction(self):
        store = Prediction_Store(cooldown_s=3600, max_entries=10)
        for i in range(15):
            pred = self._make_pred(flow_key=("1.1.1.1", "2.2.2.2", i, 80, 6))
            store.filter_new([pred])
        # After eviction, total should be <= max_entries
        assert store.total_tracked() <= 10


# ---------------------------------------------------------------------------
# Integration: Flow_Tracker snapshot -> inference
# ---------------------------------------------------------------------------

class TestInferenceIntegration:

    def test_snapshot_drives_inference(self):
        from src.live.flow_tracker import Flow_Tracker
        BASE_TS = 1_700_000_000.0
        ft = Flow_Tracker()
        for i in range(10):
            ft.update("1.1.1.1", "2.2.2.2", 1000, 80, 6, 100, 40, 0,
                      BASE_TS + i * 0.1)

        snapshot = ft.snapshot()
        assert len(snapshot) == 1

        # Mock inference
        ms, mle, mrf, mdt = _make_inferencer_mocks(predict_codes=np.array([2]))  # DDoS
        with _patch_joblib(ms, mle, mrf, mdt):
            inf = Live_Inferencer(algorithms=("random_forest",), min_packets=5)

        preds = inf.predict_batch(snapshot)
        assert len(preds) == 1
        assert preds[0].is_attack is True

    def test_all_69_features_used_in_order(self):
        from src.live.flow_tracker import Flow_Tracker
        BASE_TS = 1_700_000_000.0
        ft = Flow_Tracker()
        for i in range(10):
            ft.update("1.1.1.1", "2.2.2.2", 1000, 80, 6, 100, 40, 2,
                      BASE_TS + i * 0.5)

        snapshot = ft.snapshot()

        # Verify all 69 features present
        for feat in ALL_69_FEATURES:
            assert feat in snapshot.columns, f"Missing: {feat}"

        # Verify _build_feature_matrix produces 69 columns in correct order
        X = _build_feature_matrix(snapshot)
        assert X.shape == (1, 69)
        assert X[0, 0] == snapshot.iloc[0]["Source Port"]  # first feature
