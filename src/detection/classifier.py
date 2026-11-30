"""
Classifier module for the NIDS pipeline.

Loads processed feature and label CSVs, validates class sample counts,
performs a stratified 80/20 train/test split preserving original row
indices, fits and applies a StandardScaler exclusively on X_train,
trains the selected ML model, evaluates it on the test set, persists all
artefacts, and returns (y_pred, test_indices, metrics).

Supported algorithms: "random_forest", "decision_tree", "knn".

Scaling is performed HERE (not in Feature_Engineer) to prevent data
leakage (Requirements 3.4, design leakage-free ML goal).
"""

import logging
import math
import os
from typing import Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe on headless servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import src.config as config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Valid algorithm names and their constructor factories
# ---------------------------------------------------------------------------
_VALID_ALGORITHMS = ("random_forest", "decision_tree", "knn")


def _build_model(algorithm: str, use_class_weight: bool):
    """
    Instantiate and return the scikit-learn estimator for *algorithm*.

    Parameters:
        algorithm (str): One of "random_forest", "decision_tree", "knn".
        use_class_weight (bool): Whether to pass class_weight="balanced"
            (applies only to RandomForest and DecisionTree; KNN ignores it).

    Returns:
        A fitted-ready scikit-learn estimator.

    Raises:
        ValueError: If *algorithm* is not one of the three valid choices.
    """
    cw = "balanced" if use_class_weight else None

    if algorithm == "random_forest":
        return RandomForestClassifier(
            random_state=config.RANDOM_STATE,
            class_weight=cw,
        )
    if algorithm == "decision_tree":
        return DecisionTreeClassifier(
            random_state=config.RANDOM_STATE,
            class_weight=cw,
        )
    if algorithm == "knn":
        # KNN does not support class_weight; silently ignore it (Req 3.10)
        return KNeighborsClassifier()

    raise ValueError(
        f"Unsupported algorithm '{algorithm}'. "
        f"Valid choices are: {_VALID_ALGORITHMS}"
    )


class Classifier:
    """Train, evaluate, and persist an ML classifier for the NIDS pipeline."""

    def train_and_evaluate(
        self, algorithm: str
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """
        Loads processed CSVs, validates class sample counts, splits data
        (preserving original row indices), fits scaler on train set only,
        trains the selected model, evaluates on the test set, and persists
        all artifacts.

        The train/test split is performed using the integer positional index
        of X (0..N-1). test_indices contains the positional row numbers from
        the original processed DataFrame so that main.py can slice the raw
        DataFrame to the exact same rows for rule-based detection.

        Class-count validation (pre-split):
          - Every class must have at least max(2, ceil(1 / TEST_SIZE)) samples
            so that stratified splitting can place at least one sample in both
            the train and test partitions. For TEST_SIZE=0.2 this requires a
            minimum of 5 samples per class.
          - Classes with fewer samples are reported by label and count, and a
            ValueError is raised before any split or training occurs.

        Parameters:
            algorithm (str): One of "random_forest", "decision_tree", "knn".

        Returns:
            tuple[np.ndarray, np.ndarray, dict[str, float]]:
                - y_pred       : predictions on the test split as integer class codes.
                - test_indices : integer positional indices of the test rows in the
                                 original processed DataFrame (same length as y_pred,
                                 in the order produced by train_test_split).
                - metrics      : dict with keys accuracy, precision, recall, f1
                                 (all macro-averaged).

        Raises:
            FileNotFoundError: If processed CSVs are absent.
            ValueError: If algorithm is unsupported or any class has fewer
                        than ceil(1 / TEST_SIZE) samples.

        Note: This method is strictly for test-set evaluation. Full-dataset
        inference (e.g., scoring all flows for deployment) is a separate
        concern and must NOT be added to this method.
        """
        # ------------------------------------------------------------------
        # Step 1: Validate algorithm name (Requirement 3.1)
        # ------------------------------------------------------------------
        if algorithm not in _VALID_ALGORITHMS:
            raise ValueError(
                f"Unsupported algorithm '{algorithm}'. "
                f"Valid choices are: {_VALID_ALGORITHMS}"
            )

        # ------------------------------------------------------------------
        # Step 2: Load processed CSVs (Requirement 3.9)
        # ------------------------------------------------------------------
        processed_dir = os.path.abspath(config.PROCESSED_DIR)
        x_path = os.path.join(processed_dir, "X_processed.csv")
        y_path = os.path.join(processed_dir, "y_processed.csv")

        for path in (x_path, y_path):
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Required processed file not found: {path}"
                )

        X = pd.read_csv(x_path)
        y_series = pd.read_csv(y_path).squeeze()   # single-column → Series
        y = y_series.to_numpy(dtype=int)

        logger.info("Loaded X=%s (%d rows, %d cols), y=%s", x_path, len(X), len(X.columns), y_path)

        # ------------------------------------------------------------------
        # Step 3: Class-count validation — must come BEFORE split (Req 3.2 / design)
        # ------------------------------------------------------------------
        min_samples_required = max(2, math.ceil(1.0 / config.TEST_SIZE))
        counts = pd.Series(y).value_counts()
        offenders = {
            int(cls): int(cnt)
            for cls, cnt in counts.items()
            if cnt < min_samples_required
        }
        if offenders:
            raise ValueError(
                f"The following class(es) have fewer than {min_samples_required} "
                f"samples, making stratified splitting impossible: {offenders}"
            )

        # ------------------------------------------------------------------
        # Step 4: Stratified 80/20 split preserving original positional indices
        #         (Requirements 3.3 / design test_indices contract)
        # ------------------------------------------------------------------
        all_indices = np.arange(len(X))
        train_indices, test_indices = train_test_split(
            all_indices,
            test_size=config.TEST_SIZE,
            random_state=config.RANDOM_STATE,
            stratify=y,
        )

        X_train = X.iloc[train_indices].to_numpy(dtype=float)
        X_test  = X.iloc[test_indices].to_numpy(dtype=float)
        y_train = y[train_indices]
        y_test  = y[test_indices]

        logger.info(
            "Split: %d train rows, %d test rows (test_indices[0]=%d)",
            len(X_train), len(X_test), test_indices[0],
        )

        # ------------------------------------------------------------------
        # Step 5: Fit StandardScaler on X_train ONLY (Requirement 3.4)
        # ------------------------------------------------------------------
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)   # fit + transform on train
        X_test_scaled  = scaler.transform(X_test)        # transform only on test

        models_dir = os.path.abspath(config.MODELS_DIR)
        os.makedirs(models_dir, exist_ok=True)
        scaler_path = os.path.join(models_dir, "scaler.joblib")
        joblib.dump(scaler, scaler_path)
        logger.info("Scaler persisted to %s", scaler_path)

        # ------------------------------------------------------------------
        # Step 6: Class-imbalance check → class_weight (Requirement 3.10)
        # ------------------------------------------------------------------
        minority_fraction = float(counts.min()) / len(y)
        use_class_weight = minority_fraction < config.IMBALANCE_THRESHOLD
        if use_class_weight:
            logger.info(
                "Minority class fraction %.3f < %.3f — using class_weight='balanced'",
                minority_fraction, config.IMBALANCE_THRESHOLD,
            )

        # ------------------------------------------------------------------
        # Step 7: Build and train model (Requirements 3.1, 3.5)
        # ------------------------------------------------------------------
        model = _build_model(algorithm, use_class_weight)
        model.fit(X_train_scaled, y_train)

        model_path = os.path.join(models_dir, f"{algorithm}_model.joblib")
        joblib.dump(model, model_path)
        logger.info("Model persisted to %s", model_path)

        # ------------------------------------------------------------------
        # Step 8: Evaluate on test set (Requirement 3.6)
        # ------------------------------------------------------------------
        y_pred = model.predict(X_test_scaled)

        metrics: Dict[str, float] = {
            "accuracy":  float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
            "recall":    float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
            "f1":        float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        }
        logger.info(
            "Metrics — accuracy=%.4f  precision=%.4f  recall=%.4f  f1=%.4f",
            metrics["accuracy"], metrics["precision"],
            metrics["recall"], metrics["f1"],
        )

        # ------------------------------------------------------------------
        # Step 9: Save classification report (Requirement 3.7)
        # ------------------------------------------------------------------
        report_dir = os.path.join(os.path.abspath(config.REPORTS_DIR), algorithm)
        os.makedirs(report_dir, exist_ok=True)

        report_text = classification_report(y_test, y_pred, zero_division=0)
        report_path = os.path.join(report_dir, "classification_report.txt")
        with open(report_path, "w", encoding="utf-8") as fh:
            fh.write(report_text)
        logger.info("Classification report saved to %s", report_path)

        # ------------------------------------------------------------------
        # Step 10: Save confusion matrix PNG (Requirement 3.8)
        # ------------------------------------------------------------------
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(max(6, cm.shape[0]), max(5, cm.shape[0] - 1)))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(f"Confusion Matrix — {algorithm}")

        tick_marks = np.arange(cm.shape[0])
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)

        # Annotate each cell
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=8,
                )

        fig.tight_layout()
        cm_path = os.path.join(report_dir, "confusion_matrix.png")
        fig.savefig(cm_path, dpi=100)
        plt.close(fig)
        logger.info("Confusion matrix saved to %s", cm_path)

        # Also save the raw confusion matrix as a numpy array so the
        # dashboard can render an interactive Plotly heatmap without
        # reloading the model or the processed dataset.
        npy_path = os.path.join(report_dir, "confusion_matrix.npy")
        np.save(npy_path, cm)
        logger.info("Confusion matrix array saved to %s", npy_path)

        return y_pred, test_indices, metrics
