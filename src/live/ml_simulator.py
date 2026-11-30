# ml_simulator.py
# Loads held-out test-set examples and runs them through the existing
# scaler + RF + DT inference pipeline. Writes attack predictions to SQLite
# with source="ml_sim" so they are distinguishable from live detections.
# BENIGN predictions are never stored. No live traffic is generated.

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import src.config as config
from src.live.event_store import Live_Event_Store, resolve_db_path
from src.live.feature_constants import ALL_69_FEATURES

# TEST-NET source IP so simulated events cannot be confused with real traffic
_SIM_SOURCE_IP = "192.0.2.200"
_SIM_DEST_IP   = "192.0.2.1"

# Per-class dedup: same class is only written once every 30 s
_last_written: dict[str, float] = {}
_DEDUP_SECONDS = 30.0


@dataclass(frozen=True)
class MLSimResult:
    success: bool
    true_label: str
    rf_prediction: str
    dt_prediction: str
    rf_probabilities: dict[str, float]
    dt_probabilities: dict[str, float]
    agree: bool
    orig_dataset_index: int
    sqlite_id: Optional[int]      # None for BENIGN or if not persisted
    persisted: bool
    error: str


def _load_artifacts():
    import joblib
    le     = joblib.load("models_friday/label_encoder.joblib")
    scaler = joblib.load("models_friday/scaler.joblib")
    rf     = joblib.load("models_friday/random_forest_model.joblib")
    dt     = joblib.load("models_friday/decision_tree_model.joblib")
    return le, scaler, rf, dt


_SIM_EXAMPLES_PATH = "models_friday/sim_examples.npz"
_X_CSV_PATH        = "data/processed_friday/X_processed.csv"
_Y_CSV_PATH        = "data/processed_friday/y_processed.csv"


def _get_held_out_example(target_class: str) -> tuple[np.ndarray, int]:
    """Return (feature_array shape (1,69), orig_dataset_index) for a test-set row.

    Primary path: load from the full held-out test split (requires
    data/processed_friday/ to be present).

    Offline fallback: when the processed CSVs are absent (e.g. fresh clone
    without large data files), load the pre-extracted example from
    models_friday/sim_examples.npz, which is tracked in Git and contains
    exactly one representative row per class.
    """
    import os
    if os.path.exists(_X_CSV_PATH) and os.path.exists(_Y_CSV_PATH):
        # Full dataset available — reproduce the exact same split used during
        # training so the returned index matches the original row number.
        le, _, _, _ = _load_artifacts()
        X     = pd.read_csv(_X_CSV_PATH)
        y_raw = pd.read_csv(_Y_CSV_PATH).squeeze().to_numpy(dtype=int)
        all_idx = np.arange(len(X))
        _, test_idx = train_test_split(
            all_idx, test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE, stratify=y_raw
        )
        X_test = X.iloc[test_idx]
        y_test = le.inverse_transform(y_raw[test_idx])

        mask = y_test == target_class
        if not mask.any():
            raise ValueError(f"No {target_class} examples in held-out test set.")

        local_idx = int(np.where(mask)[0][0])
        orig_idx  = int(test_idx[local_idx])
        vec = X_test.iloc[local_idx][ALL_69_FEATURES].to_numpy(dtype=float)
        return vec.reshape(1, -1), orig_idx

    # Offline fallback: sim_examples.npz must be present (tracked in Git).
    if not os.path.exists(_SIM_EXAMPLES_PATH):
        raise FileNotFoundError(
            f"Neither {_X_CSV_PATH} nor {_SIM_EXAMPLES_PATH} found. "
            "Run the pipeline (python run_friday.py) or restore sim_examples.npz."
        )
    data = np.load(_SIM_EXAMPLES_PATH)
    key     = target_class          # e.g. "BENIGN", "DDoS", "PortScan", "Bot"
    idx_key = target_class + "_idx"
    if key not in data:
        raise ValueError(
            f"Class '{target_class}' not found in {_SIM_EXAMPLES_PATH}. "
            f"Available: {list(data.files)}"
        )
    vec      = data[key].astype(float)
    orig_idx = int(data[idx_key][0]) if idx_key in data else -1
    return vec.reshape(1, -1), orig_idx


def _persist_attack(true_label: str, rf_pred: str, dt_pred: str,
                    orig_idx: int) -> Optional[int]:
    """
    Write to SQLite only when at least one model predicts an attack.
    Uses source='ml_sim' and model_name='held_out_dataset' to distinguish
    from live detections. Never stores BENIGN predictions.
    """
    # Only persist if either model predicts attack
    preds = {rf_pred, dt_pred}
    if preds == {"BENIGN"}:
        return None

    from src.live.detection_history import assign_severity, SEVERITY_NONE
    # Pick the attack label (prefer non-BENIGN)
    attack_label = rf_pred if rf_pred != "BENIGN" else dt_pred
    severity = assign_severity(attack_label)
    if severity == SEVERITY_NONE:
        return None

    store = Live_Event_Store()
    store.initialize()
    now = datetime.now(timezone.utc).isoformat()
    try:
        con = sqlite3.connect(resolve_db_path(), timeout=5)
        try:
            con.execute(
                "INSERT INTO detections "
                "(detected_at,source,model_name,label,severity,"
                " source_ip,dest_ip,dest_port,protocol,total_pkts,duration_us,"
                " class_code,rule_name) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (now, "ml_sim", "held_out_dataset",
                 f"[ML-SIM] {attack_label}", severity,
                 _SIM_SOURCE_IP, _SIM_DEST_IP, 0, 6, 0, 0.0, None, None)
            )
            con.commit()
            row_id = con.execute("SELECT last_insert_rowid()").fetchone()[0]
        finally:
            con.close()
        return int(row_id)
    except Exception:
        return None


def simulate_ml_class(target_class: str) -> MLSimResult:
    """Run a held-out test-set example through RF + DT and optionally persist."""
    now_mono = time.monotonic()
    last = _last_written.get(target_class, 0.0)
    if (now_mono - last) < _DEDUP_SECONDS:
        wait = int(_DEDUP_SECONDS - (now_mono - last))
        return MLSimResult(
            False, target_class, "", "", {}, {}, False, -1, None, False,
            f"Please wait {wait}s before simulating again."
        )

    try:
        le, scaler, rf, dt = _load_artifacts()
        vec, orig_idx = _get_held_out_example(target_class)

        X_scaled = scaler.transform(vec)

        rf_code  = int(rf.predict(X_scaled)[0])
        dt_code  = int(dt.predict(X_scaled)[0])
        rf_pred  = str(le.inverse_transform([rf_code])[0])
        dt_pred  = str(le.inverse_transform([dt_code])[0])

        rf_proba = {str(cls): float(p)
                    for cls, p in zip(le.classes_, rf.predict_proba(X_scaled)[0])}
        dt_proba = {str(cls): float(p)
                    for cls, p in zip(le.classes_, dt.predict_proba(X_scaled)[0])}

        # Persist only genuine attack predictions
        preds_are_attack = (rf_pred != "BENIGN" or dt_pred != "BENIGN")
        sql_id  = None
        stored  = False
        if preds_are_attack:
            sql_id = _persist_attack(target_class, rf_pred, dt_pred, orig_idx)
            stored = sql_id is not None

        _last_written[target_class] = time.monotonic()

        return MLSimResult(
            success=True,
            true_label=target_class,
            rf_prediction=rf_pred,
            dt_prediction=dt_pred,
            rf_probabilities=rf_proba,
            dt_probabilities=dt_proba,
            agree=(rf_pred == dt_pred),
            orig_dataset_index=orig_idx,
            sqlite_id=sql_id,
            persisted=stored,
            error=""
        )

    except Exception as exc:
        return MLSimResult(False, target_class, "", "", {}, {}, False, -1, None, False, str(exc))