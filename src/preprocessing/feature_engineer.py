"""
Feature_Engineer module for the NIDS pipeline.

Separates label and metadata columns from the cleaned DataFrame, removes
non-numeric and zero-variance columns, encodes labels, and writes the
processed outputs to disk. Does NOT fit a StandardScaler — scaling is the
Classifier's responsibility after the train/test split (Requirement 2.6 /
design leakage-free ML goal).
"""

import logging
import os
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

import src.config as config

logger = logging.getLogger(__name__)


class Feature_Engineer:
    """Transforms a cleaned DataFrame into model-ready features and persists outputs."""

    def engineer_features(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        """
        Separates label and metadata, drops non-numeric and zero-variance
        columns, encodes labels, and writes processed CSVs plus the fitted
        label encoder to disk.

        Processing order (Requirements 2.1 – 2.8):
          1. Identify and separate the Label column (case-insensitive strip).
          2. Extract metadata columns into a separate DataFrame; fill any
             missing metadata columns with NaN and log a WARNING.
          3. Drop object/category columns from the remaining ML feature set.
          4. Drop zero-variance numeric columns from the ML feature set.
          5. Raise ValueError if no ML feature columns remain.
          6. Verify every cell in X is finite; raise ValueError listing
             offending columns if not.
          7. Encode labels with LabelEncoder; persist encoder to models/.
          8. Ensure data/processed/ exists; write X_processed.csv,
             y_processed.csv, and metadata.csv (all without index).

        No StandardScaler is applied here — scaling belongs in the Classifier
        after the train/test split to prevent data leakage.

        Parameters:
            df (pd.DataFrame): Cleaned DataFrame produced by Preprocessor.load_data.

        Returns:
            tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
                - X          : unscaled ML feature matrix (finite floats only).
                - y          : integer-encoded label array (pd.Series).
                - metadata   : DataFrame with source_ip, destination_ip,
                               destination_port, timestamp columns.

        Raises:
            ValueError: If no usable numeric feature columns remain after
                        dropping non-numeric and zero-variance columns, or if
                        any non-finite value is detected in the feature matrix.
        """
        df = df.copy()

        # ------------------------------------------------------------------
        # Step 1: Separate the Label column (Requirement 2.1)
        # ------------------------------------------------------------------
        label_col = self._find_label_column(df)
        raw_labels: pd.Series = df[label_col].copy()
        df = df.drop(columns=[label_col])

        # ------------------------------------------------------------------
        # Step 2: Extract metadata columns (Requirement 2.2 / 2.3)
        # ------------------------------------------------------------------
        metadata = self._extract_metadata(df)
        # Remove metadata columns from the feature candidate set
        meta_cols_present = [
            c for c in df.columns
            if c.strip().lower() in [m.lower() for m in config.METADATA_COLUMNS]
        ]
        df = df.drop(columns=meta_cols_present)

        # ------------------------------------------------------------------
        # Step 3: Drop object / category columns (Requirement 2.3)
        # ------------------------------------------------------------------
        object_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
        if object_cols:
            logger.debug("Dropping non-numeric columns: %s", object_cols)
            df = df.drop(columns=object_cols)

        # ------------------------------------------------------------------
        # Step 4: Drop zero-variance columns (Requirement 2.4)
        # ------------------------------------------------------------------
        zero_var_cols = [c for c in df.columns if df[c].var() == 0.0]
        if zero_var_cols:
            logger.debug("Dropping zero-variance columns: %s", zero_var_cols)
            df = df.drop(columns=zero_var_cols)

        # ------------------------------------------------------------------
        # Step 5: Guard — no usable feature columns remain (Requirement 2.8)
        # ------------------------------------------------------------------
        if df.empty or len(df.columns) == 0:
            raise ValueError(
                "No usable numeric feature columns were found after removing "
                "non-numeric and zero-variance columns. Cannot proceed."
            )

        X: pd.DataFrame = df.reset_index(drop=True)

        # ------------------------------------------------------------------
        # Step 6: Verify all values in X are finite (Requirement 2.7)
        # ------------------------------------------------------------------
        non_finite_mask = ~np.isfinite(X.values)
        if non_finite_mask.any():
            bad_cols = X.columns[non_finite_mask.any(axis=0)].tolist()
            raise ValueError(
                f"Non-finite values detected in feature matrix after preprocessing. "
                f"Offending column(s): {bad_cols}"
            )

        # ------------------------------------------------------------------
        # Step 7: Encode labels (Requirement 2.5)
        # ------------------------------------------------------------------
        le = LabelEncoder()
        y_encoded = le.fit_transform(raw_labels.reset_index(drop=True))
        y: pd.Series = pd.Series(y_encoded, name=config.LABEL_COLUMN)

        models_dir = os.path.abspath(config.MODELS_DIR)
        os.makedirs(models_dir, exist_ok=True)
        encoder_path = os.path.join(models_dir, "label_encoder.joblib")
        joblib.dump(le, encoder_path)
        logger.info("Label encoder persisted to %s", encoder_path)

        # ------------------------------------------------------------------
        # Step 8: Write processed outputs (Requirement 2.6)
        # ------------------------------------------------------------------
        processed_dir = os.path.abspath(config.PROCESSED_DIR)
        os.makedirs(processed_dir, exist_ok=True)

        x_path = os.path.join(processed_dir, "X_processed.csv")
        y_path = os.path.join(processed_dir, "y_processed.csv")
        meta_path = os.path.join(processed_dir, "metadata.csv")

        X.to_csv(x_path, index=False)
        y.to_csv(y_path, index=False)
        metadata.reset_index(drop=True).to_csv(meta_path, index=False)

        logger.info(
            "Wrote processed outputs: X=%s (%d rows, %d cols), y=%s, metadata=%s",
            x_path, len(X), len(X.columns), y_path, meta_path,
        )

        return X, y, metadata

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _find_label_column(self, df: pd.DataFrame) -> str:
        """
        Find the label column by matching stripped column names to 'Label'.

        Parameters:
            df (pd.DataFrame): Input DataFrame.

        Returns:
            str: Exact column name in df that matches the Label column.

        Raises:
            ValueError: If no label column is found.
        """
        for col in df.columns:
            if col.strip() == config.LABEL_COLUMN:
                return col
        raise ValueError(
            f"Label column '{config.LABEL_COLUMN}' not found in DataFrame. "
            f"Available columns: {list(df.columns)}"
        )

    def _extract_metadata(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract the four metadata columns into a separate DataFrame.

        Matches case-insensitively (after stripping whitespace) against the
        canonical names in config.METADATA_COLUMNS. Missing metadata columns
        are filled with NaN and logged at WARNING level (Requirement 2.3).

        Parameters:
            df (pd.DataFrame): DataFrame with label already removed.

        Returns:
            pd.DataFrame: Metadata DataFrame with canonical column names as
                          headers (lower-cased, space-separated).
        """
        # Build a lookup: lowercase(stripped) → actual column name in df
        col_lookup = {c.strip().lower(): c for c in df.columns}

        meta_data = {}
        for canonical in config.METADATA_COLUMNS:
            key = canonical.strip().lower()
            if key in col_lookup:
                meta_data[canonical] = df[col_lookup[key]].values
            else:
                logger.warning(
                    "Metadata column '%s' not found in DataFrame; "
                    "filling with NaN.", canonical
                )
                meta_data[canonical] = np.full(len(df), np.nan)

        return pd.DataFrame(meta_data)
