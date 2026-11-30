# tests/live/test_ml_simulator.py
import numpy as np, pytest, sqlite3, joblib
from sklearn.model_selection import train_test_split
import src.config as c
from src.live.feature_constants import ALL_69_FEATURES
from src.live.ml_simulator import simulate_ml_class, _last_written
from src.live.event_store import resolve_db_path

CLASSES = ["BENIGN", "DDoS", "PortScan", "Bot"]

def _clear():
    _last_written.clear()

# 1. Feature order
def test_all_69_features_order():
    X = __import__("pandas").read_csv("data/processed_friday/X_processed.csv", nrows=1)
    assert list(X.columns) == ALL_69_FEATURES

# 2. Models load correctly
def test_artifacts_load():
    le = joblib.load("models_friday/label_encoder.joblib")
    scaler = joblib.load("models_friday/scaler.joblib")
    rf = joblib.load("models_friday/random_forest_model.joblib")
    dt = joblib.load("models_friday/decision_tree_model.joblib")
    assert le.classes_.tolist() == ["BENIGN","Bot","DDoS","PortScan"]
    assert scaler.n_features_in_ == 69
    assert rf.n_features_in_ == 69
    assert dt.n_features_in_ == 69

# 3. All four classes in held-out set
def test_held_out_contains_all_classes():
    le = joblib.load("models_friday/label_encoder.joblib")
    X = __import__("pandas").read_csv("data/processed_friday/X_processed.csv")
    y = __import__("pandas").read_csv("data/processed_friday/y_processed.csv").squeeze().to_numpy(dtype=int)
    idx = np.arange(len(X))
    _, test_idx = train_test_split(idx, test_size=c.TEST_SIZE, random_state=c.RANDOM_STATE, stratify=y)
    y_test = le.inverse_transform(y[test_idx])
    for cls in CLASSES:
        assert (y_test == cls).any(), f"{cls} missing from held-out set"

# 4-7. Simulate each class
@pytest.mark.parametrize("cls", CLASSES)
def test_simulate_class_success(cls):
    _clear()
    r = simulate_ml_class(cls)
    assert r.success, r.error

@pytest.mark.parametrize("cls", CLASSES)
def test_true_label_matches(cls):
    _clear()
    r = simulate_ml_class(cls)
    assert r.true_label == cls

@pytest.mark.parametrize("cls", CLASSES)
def test_predictions_match_direct_inference(cls):
    _clear()
    from src.live.ml_simulator import _load_artifacts, _get_held_out_example
    le, scaler, rf, dt = _load_artifacts()
    vec, _ = _get_held_out_example(cls)
    s = scaler.transform(vec)
    expected_rf = str(le.inverse_transform(rf.predict(s))[0])
    expected_dt = str(le.inverse_transform(dt.predict(s))[0])
    _clear()
    r = simulate_ml_class(cls)
    assert r.rf_prediction == expected_rf
    assert r.dt_prediction == expected_dt

@pytest.mark.parametrize("cls", CLASSES)
def test_rf_probabilities_sum_to_one(cls):
    _clear()
    r = simulate_ml_class(cls)
    total = sum(r.rf_probabilities.values())
    assert abs(total - 1.0) < 1e-6

# 8. BENIGN never stored
def test_benign_not_persisted():
    _clear()
    r = simulate_ml_class("BENIGN")
    assert r.sqlite_id is None
    assert not r.persisted

# 9. Attack events stored with correct source tag
@pytest.mark.parametrize("cls", ["DDoS","PortScan","Bot"])
def test_attack_persisted_with_ml_sim_source(cls):
    _clear()
    r = simulate_ml_class(cls)
    if not r.persisted:
        pytest.skip(f"{cls} was not persisted (model may predict BENIGN)")
    con = sqlite3.connect(resolve_db_path())
    row = con.execute(
        "SELECT source,model_name,label FROM detections WHERE id=?",
        (r.sqlite_id,)
    ).fetchone()
    con.close()
    assert row is not None
    assert row[0] == "ml_sim"
    assert row[1] == "held_out_dataset"
    assert "[ML-SIM]" in row[2]

# 10. Dedup blocks repeated calls
def test_dedup_blocks_repeat():
    _clear()
    simulate_ml_class("DDoS")
    r2 = simulate_ml_class("DDoS")
    assert not r2.success
    assert "wait" in r2.error.lower() or "s" in r2.error

# 11. Rule-based simulation unaffected
def test_rule_simulations_unchanged():
    from src.live.attack_simulator import simulate_port_scan, _last_written as _rdedup
    _rdedup.clear()
    r = simulate_port_scan()
    assert r.success
    assert r.alert_label == "Potential SYN Scan"
# 12. sim_examples.npz is present and well-formed
def test_sim_examples_npz_exists():
    import os
    assert os.path.exists("models_friday/sim_examples.npz"), \
        "sim_examples.npz missing — run extraction step or restore from Git"


def test_sim_examples_npz_shape():
    import numpy as np
    from src.live.feature_constants import ALL_69_FEATURES
    data = np.load("models_friday/sim_examples.npz")
    for cls in CLASSES:
        arr = data[cls]
        assert arr.shape == (69,), \
            f"{cls} row has shape {arr.shape}, expected (69,)"
    assert len(ALL_69_FEATURES) == 69


def test_sim_examples_npz_indices_present():
    import numpy as np
    data = np.load("models_friday/sim_examples.npz")
    for cls in CLASSES:
        key = cls + "_idx"
        assert key in data, f"orig-index key '{key}' missing from npz"
        assert data[key].shape == (1,)


# 13. Offline fallback: _get_held_out_example uses npz when CSVs absent
def test_get_held_out_example_npz_fallback(tmp_path, monkeypatch):
    """Monkey-patch the CSV paths to non-existent files; npz must be used."""
    from src.live import ml_simulator as sim
    monkeypatch.setattr(sim, "_X_CSV_PATH", str(tmp_path / "X_missing.csv"))
    monkeypatch.setattr(sim, "_Y_CSV_PATH", str(tmp_path / "y_missing.csv"))
    for cls in CLASSES:
        vec, orig_idx = sim._get_held_out_example(cls)
        assert vec.shape == (1, 69), f"{cls}: bad shape {vec.shape}"
        assert orig_idx >= 0 or orig_idx == -1   # -1 is acceptable sentinel


def test_offline_simulate_class_succeeds(monkeypatch):
    """Full simulate_ml_class call with CSV paths patched away."""
    _clear()
    from src.live import ml_simulator as sim
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        monkeypatch.setattr(sim, "_X_CSV_PATH", os.path.join(td, "X.csv"))
        monkeypatch.setattr(sim, "_Y_CSV_PATH", os.path.join(td, "y.csv"))
        for cls in CLASSES:
            _clear()
            r = sim.simulate_ml_class(cls)
            assert r.success, f"Offline simulate failed for {cls}: {r.error}"
            assert r.true_label == cls
