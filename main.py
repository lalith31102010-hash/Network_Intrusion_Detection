"""
main.py -- NIDS pipeline entry-point.

Orchestrates the full pipeline in fixed order:
  1. Data ingestion          (Preprocessor.load_data)
  2. Feature engineering     (Feature_Engineer.engineer_features)
  3. ML training/evaluation  (Classifier.train_and_evaluate)
  4. Test-set row slice       (raw_df.iloc[test_indices].reset_index(drop=True))
  5. Rule-based detection    (Rule_Engine.apply_rules)
  6. Alert generation        (Alert_Manager.generate_alerts)

Usage:
  python main.py
  python main.py --algorithm decision_tree
  python main.py --algorithm knn --sample 50000

Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 10.3
"""

import argparse
import logging
import os
import sys
import time

import joblib

import src.config as config
from src.preprocessing.preprocessor import Preprocessor
from src.preprocessing.feature_engineer import Feature_Engineer
from src.detection.classifier import Classifier
from src.detection.rule_engine import Rule_Engine
from src.detection.alert_manager import Alert_Manager


# ---------------------------------------------------------------------------
# Logging configuration (Requirement 9.2)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)


def _run_step(step_name: str, fn, *args, **kwargs):
    """
    Execute a single pipeline step with [START] / [DONE] logging and uniform
    exception handling (Requirements 9.2, 9.3).

    Parameters:
        step_name (str):  Human-readable label shown in log messages.
        fn (callable):    The callable to invoke.
        *args, **kwargs:  Forwarded to *fn*.

    Returns:
        The return value of *fn*.

    Raises:
        SystemExit(1): If *fn* raises any exception.
    """
    logger.info("[START] %s", step_name)
    start = time.time()
    try:
        result = fn(*args, **kwargs)
    except Exception as exc:
        logger.error("%s: %s — %s", type(exc).__name__, step_name, exc)
        sys.exit(1)
    elapsed = time.time() - start
    logger.info("[DONE]  %s (%.2fs)", step_name, elapsed)
    return result


def _parse_args() -> argparse.Namespace:
    """
    Parse and validate command-line arguments (Requirements 9.4, 9.5).

    Returns:
        argparse.Namespace with attributes:
            algorithm (str)       -- one of random_forest, decision_tree, knn
            sample    (int | None) -- positive integer or None
    """
    parser = argparse.ArgumentParser(
        description="Run the NIDS end-to-end pipeline.",
    )
    parser.add_argument(
        "--algorithm",
        choices=["random_forest", "decision_tree", "knn"],
        default="random_forest",
        help="ML algorithm to train (default: random_forest).",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Limit ingestion to the first N rows (must be >= 1).",
    )
    args = parser.parse_args()

    # Requirement 9.5: reject --sample < 1 with exit code 2
    if args.sample is not None and args.sample < 1:
        parser.error("--sample must be a positive integer (>= 1).")

    return args


def main() -> None:
    """
    Run the full NIDS pipeline end-to-end.

    Pipeline steps (Requirement 9.1):
      1. Data ingestion
      2. Feature engineering and preprocessing
      3. ML model training and evaluation
      4. Slice raw_df to test-set rows (aligns predictions with metadata)
      5. Rule-based detection
      6. Alert generation
    """
    args = _parse_args()

    # ------------------------------------------------------------------
    # Step 1: Data ingestion
    # ------------------------------------------------------------------
    raw_df = _run_step(
        "Data ingestion",
        Preprocessor().load_data,
        sample=args.sample,
    )

    # ------------------------------------------------------------------
    # Step 2: Feature engineering and preprocessing
    # Feature_Engineer writes X_processed.csv, y_processed.csv,
    # metadata.csv, and label_encoder.joblib.
    # The returned (X, y, metadata) are not used directly by main.py;
    # downstream steps load from disk via config paths.
    # ------------------------------------------------------------------
    _run_step(
        "Feature engineering",
        Feature_Engineer().engineer_features,
        raw_df,
    )

    # ------------------------------------------------------------------
    # Step 3: ML training and evaluation
    # Returns (y_pred, test_indices, metrics).
    # test_indices are POSITIONAL row numbers into the processed DataFrame,
    # which correspond to the same rows in raw_df (Feature_Engineer
    # preserves positional alignment across its outputs).
    # ------------------------------------------------------------------
    y_pred, test_indices, metrics = _run_step(
        "ML training and evaluation",
        Classifier().train_and_evaluate,
        args.algorithm,
    )

    logger.info(
        "Metrics — accuracy=%.4f  precision=%.4f  recall=%.4f  f1=%.4f",
        metrics["accuracy"], metrics["precision"],
        metrics["recall"], metrics["f1"],
    )

    # ------------------------------------------------------------------
    # Step 4: Slice raw_df to the test-set rows.
    # This aligns the Rule_Engine input with y_pred so that
    # test_df.iloc[i] corresponds to y_pred[i] (design alignment contract).
    # ------------------------------------------------------------------
    test_df = raw_df.iloc[test_indices].reset_index(drop=True)
    logger.info("Test-set slice: %d rows", len(test_df))

    # ------------------------------------------------------------------
    # Step 5: Rule-based detection
    # ------------------------------------------------------------------
    test_df_with_alerts = _run_step(
        "Rule-based detection",
        Rule_Engine().apply_rules,
        test_df,
    )

    # ------------------------------------------------------------------
    # Step 6: Alert generation
    # Load the LabelEncoder written by Feature_Engineer so Alert_Manager
    # can decode integer y_pred codes to class-name strings.
    # ------------------------------------------------------------------
    encoder_path = os.path.join(
        os.path.abspath(config.MODELS_DIR), "label_encoder.joblib"
    )
    try:
        label_encoder = joblib.load(encoder_path)
    except Exception as exc:
        logger.error("FileNotFoundError: label_encoder.joblib — %s", exc)
        sys.exit(1)

    _run_step(
        "Alert generation",
        Alert_Manager().generate_alerts,
        test_df_with_alerts,
        y_pred,
        label_encoder,
    )

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
