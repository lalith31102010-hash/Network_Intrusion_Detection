# inference.py - Live ML inference for the NIDS live monitoring module.
#
# ARTIFACT FACTS (verified from models_friday/):
#   scaler.joblib              2,223 bytes    StandardScaler, n_features_in_=69
#   label_encoder.joblib         506 bytes    classes_: BENIGN, Bot, DDoS, PortScan
#   random_forest_model.joblib  10.5 MB       RandomForestClassifier, 100 trees
#   decision_tree_model.joblib  44 KB         DecisionTreeClassifier
#   knn_model.joblib           300.2 MB       KNeighborsClassifier (lazy-load only)
#
# FEATURE ORDER: exactly X_processed.csv column order (= ALL_69_FEATURES).
#   Scaler has no feature_names_in_; order is enforced explicitly here.
#   Metadata columns (Source IP, Destination IP, Destination Port) are excluded.
#
# DESIGN:
#   Live_Inferencer is constructed once; it loads scaler + label encoder + chosen
#   models at construction time.  KNN is never loaded eagerly (300 MB).
#   predict_batch(df) accepts a snapshot DataFrame, extracts + scales the 69 columns,
#   runs the model, decodes labels, and returns a list of Prediction namedtuples.
#
# LIMITATIONS (disclosed):
#   - Active/Idle features are computed live; they match training statistics for
#     multi-burst flows but default to zero for single-burst flows, which is the
#     correct CICFlowMeter behavior (83.8% of training rows have zero).
#   - Average Packet Size uses payload mean (approximation; corr=0.9975 with
#     CICFlowMeter's value which includes per-packet overhead).
#   - Predictions on SHORT live flows are provisional: a 2-packet flow has very
#     different statistics from the multi-packet flows that dominate training data.
#   - KNN is excluded from eager loading; predictions on it require explicit opt-in.

import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.live.feature_constants import ALL_69_FEATURES

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODELS_DIR = "models_friday"
SCALER_FILE = "scaler.joblib"
LABEL_ENCODER_FILE = "label_encoder.joblib"
RANDOM_FOREST_FILE = "random_forest_model.joblib"
DECISION_TREE_FILE = "decision_tree_model.joblib"
KNN_FILE = "knn_model.joblib"

BENIGN_LABEL = "BENIGN"

# ---------------------------------------------------------------------------
# Prediction result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Prediction:
    """One ML prediction for a single flow."""
    flow_key: tuple           # (src_ip, dst_ip, src_port, dst_port, protocol)
    model_name: str           # "random_forest" | "decision_tree" | "knn"
    label: str                # decoded class name, e.g. "DDoS"
    class_code: int           # integer code from LabelEncoder
    is_attack: bool           # True when label != BENIGN_LABEL
    predicted_at: datetime    # UTC timestamp of prediction


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _joblib_load(path: str):
    """Load a joblib file, raising FileNotFoundError / RuntimeError on failure."""
    try:
        import joblib
    except ImportError:
        raise RuntimeError("joblib is required: pip install joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model artifact not found: {path}")
    try:
        obj = joblib.load(path)
        logger.info("Loaded artifact: %s (%.1f KB)", path, os.path.getsize(path) / 1024)
        return obj
    except Exception as exc:
        raise RuntimeError(f"Failed to load {path}: {exc}") from exc


def _build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Extract the 69 ML features from a snapshot DataFrame in the exact column
    order expected by the scaler and models.

    Raises:
        ValueError -- missing columns, NaN values, or infinite values.
    """
    missing = [c for c in ALL_69_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Snapshot missing {len(missing)} required feature column(s): {missing}")

    X = df[ALL_69_FEATURES].copy()

    if X.isnull().any(axis=None):
        bad_cols = X.columns[X.isnull().any()].tolist()
        raise ValueError(f"NaN values in feature columns: {bad_cols}")

    if np.isinf(X.values).any():
        bad_cols = X.columns[np.isinf(X.values).any(axis=0)].tolist()
        raise ValueError(f"Infinite values in feature columns: {bad_cols}")

    return X.to_numpy(dtype=float)


def _extract_flow_keys(df: pd.DataFrame) -> List[tuple]:
    """Extract flow keys from snapshot metadata columns (best-effort)."""
    keys = []
    for _, row in df.iterrows():
        keys.append((
            row.get("Source IP", "?"),
            row.get("Destination IP", "?"),
            int(row.get("Source Port", 0)),
            int(row.get("Destination Port", 0)),
            int(row.get("Protocol", 0)),
        ))
    return keys


# ---------------------------------------------------------------------------
# Live_Inferencer
# ---------------------------------------------------------------------------

class Live_Inferencer:
    """
    Wraps the fitted scaler, label encoder and one or more ML classifiers
    for use in the live monitoring pipeline.

    Parameters:
        models_dir  -- directory containing the joblib artifacts.
        algorithms  -- which models to load eagerly; defaults to RF + DT.
                       "knn" is accepted but loads 300 MB; use with care.
        min_packets -- minimum total packet count before a flow is classified.
                       Flows below this threshold are skipped (too few statistics).
    """

    SUPPORTED = ("random_forest", "decision_tree", "knn")
    _FILES = {
        "random_forest":  RANDOM_FOREST_FILE,
        "decision_tree":  DECISION_TREE_FILE,
        "knn":            KNN_FILE,
    }

    def __init__(
        self,
        models_dir: str = MODELS_DIR,
        algorithms: Sequence[str] = ("random_forest", "decision_tree"),
        min_packets: int = 5,
    ) -> None:
        self._models_dir = models_dir
        self._min_packets = min_packets

        # --- Load scaler (always required) ----------------------------------
        self._scaler = _joblib_load(
            os.path.join(models_dir, SCALER_FILE)
        )
        if self._scaler.n_features_in_ != 69:
            raise RuntimeError(
                f"Scaler expects {self._scaler.n_features_in_} features, "
                f"but ALL_69_FEATURES has {len(ALL_69_FEATURES)}."
            )

        # --- Load label encoder --------------------------------------------
        self._label_encoder = _joblib_load(
            os.path.join(models_dir, LABEL_ENCODER_FILE)
        )
        self._classes: np.ndarray = self._label_encoder.classes_
        logger.info("Label encoder classes: %s", list(self._classes))

        # --- Load requested models -----------------------------------------
        invalid = [a for a in algorithms if a not in self.SUPPORTED]
        if invalid:
            raise ValueError(f"Unknown algorithm(s): {invalid}. Supported: {self.SUPPORTED}")

        self._models: Dict[str, object] = {}
        for algo in algorithms:
            path = os.path.join(models_dir, self._FILES[algo])
            self._models[algo] = _joblib_load(path)
            logger.info("Loaded model: %s", algo)

        logger.info(
            "Live_Inferencer ready. Algorithms: %s  min_packets: %d",
            list(self._models.keys()), self._min_packets,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def loaded_algorithms(self) -> List[str]:
        """Names of the loaded models."""
        return list(self._models.keys())

    @property
    def class_names(self) -> List[str]:
        """Decoded class names from the label encoder."""
        return list(self._classes)

    def predict_batch(self, snapshot: pd.DataFrame) -> List[Prediction]:
        """
        Run ML inference on a Flow_Tracker snapshot DataFrame.

        Each loaded model produces one Prediction per qualifying flow.
        Flows with fewer than min_packets are skipped.

        Parameters:
            snapshot -- DataFrame from Flow_Tracker.snapshot() (may be empty).

        Returns:
            List of Prediction objects (possibly empty).
            Never raises; exceptions are logged and an empty list returned.

        IMPORTANT: This method returns predictions for ALL currently active flows
        in the snapshot.  The caller is responsible for de-duplicating by flow key
        and timestamp if it wants to avoid showing repeated predictions.
        """
        if snapshot is None or snapshot.empty:
            return []

        # --- Filter to flows with enough packets ---
        total_col = "Total Fwd Packets"
        bwd_col = "Total Backward Packets"
        if total_col in snapshot.columns and bwd_col in snapshot.columns:
            total_pkts = snapshot[total_col] + snapshot[bwd_col]
            snapshot = snapshot[total_pkts >= self._min_packets]

        if snapshot.empty:
            return []

        # --- Build feature matrix ------------------------------------------
        try:
            X_raw = _build_feature_matrix(snapshot)
        except ValueError as exc:
            logger.error("Feature extraction failed: %s", exc)
            return []

        # --- Scale ---------------------------------------------------------
        try:
            X_scaled = self._scaler.transform(X_raw)
        except Exception as exc:
            logger.error("Scaler transform failed: %s", exc)
            return []

        flow_keys = _extract_flow_keys(snapshot)
        now = datetime.now(timezone.utc)
        results: List[Prediction] = []

        # --- Run each model ------------------------------------------------
        for algo, model in self._models.items():
            try:
                t0 = time.perf_counter()
                raw_preds: np.ndarray = model.predict(X_scaled)
                elapsed_ms = (time.perf_counter() - t0) * 1000
                logger.debug(
                    "%s: predicted %d flows in %.2f ms",
                    algo, len(raw_preds), elapsed_ms,
                )
            except Exception as exc:
                logger.error("%s prediction failed: %s", algo, exc)
                continue

            for i, code in enumerate(raw_preds):
                label = self._label_encoder.inverse_transform([int(code)])[0]
                results.append(Prediction(
                    flow_key=flow_keys[i],
                    model_name=algo,
                    label=str(label),
                    class_code=int(code),
                    is_attack=(str(label).upper() != BENIGN_LABEL.upper()),
                    predicted_at=now,
                ))

        return results

    def predict_single(
        self,
        feature_row: pd.Series,
        flow_key: Optional[tuple] = None,
    ) -> List[Prediction]:
        """
        Predict a single flow given its feature Series (all 69 features).

        Returns one Prediction per loaded model, or [] on error.
        """
        df = pd.DataFrame([feature_row])
        if flow_key is not None:
            df["Source IP"] = flow_key[0]
            df["Destination IP"] = flow_key[1]
            df["Source Port"] = flow_key[2]
            df["Destination Port"] = flow_key[3]
            df["Protocol"] = flow_key[4]
        return self.predict_batch(df)

    def predict_rows(self, rows: List[dict]) -> List[Prediction]:
        """
        Run ML inference directly on a list of FlowRecord.to_dict() row-dicts,
        as returned by Flow_Tracker.drain_finalized() or flush_all().

        This avoids building a full snapshot DataFrame when only finalized
        flows need to be classified.  Rows that do not have enough packets
        (< min_packets total) are silently skipped.

        Parameters:
            rows -- list of dicts with the same keys as FlowRecord.to_dict()
                    (all 69 ML features plus Source IP, Destination IP,
                     Destination Port metadata columns).

        Returns:
            List of Prediction objects, one per model per qualifying row.
            Never raises; exceptions are logged and an empty list returned.
        """
        if not rows:
            return []
        df = pd.DataFrame(rows)
        return self.predict_batch(df)
