"""
Preprocessor module for the NIDS pipeline.

Discovers, loads, and cleans all CIC-IDS2017 CSV files from data/raw/.
"""

import glob
import logging
import os
from typing import Optional

import numpy as np
import pandas as pd

import src.config as config

logger = logging.getLogger(__name__)


class Preprocessor:
    """Handles raw CSV ingestion and basic cleaning for the NIDS pipeline."""

    def load_data(self, sample: Optional[int] = None) -> pd.DataFrame:
        """
        Discovers all *.csv files in data/raw/, loads and concatenates them.
        Strips column-name whitespace, removes duplicates, replaces ±inf with
        NaN, drops NaN rows. Returns a single cleaned DataFrame.

        Parameters:
            sample (int | None): If provided, returns only the first `sample`
                rows after all cleaning steps are applied.

        Returns:
            pd.DataFrame: Cleaned, concatenated flow records.

        Raises:
            FileNotFoundError: If data/raw/ contains no CSVs or all files fail
                to load. The error message includes the absolute path of data/raw/.
        """
        raw_dir = os.path.abspath(config.RAW_DATA_DIR)
        pattern = os.path.join(raw_dir, "*.csv")
        csv_files = glob.glob(pattern)

        if not csv_files:
            raise FileNotFoundError(
                f"No CSV files found in raw data directory: {raw_dir}"
            )

        frames = []
        for filepath in csv_files:
            try:
                df = pd.read_csv(filepath)
                frames.append(df)
                logger.info("Loaded %d rows from %s", len(df), filepath)
            except Exception as exc:
                logger.warning(
                    "Skipping file '%s': %s — %s",
                    filepath,
                    type(exc).__name__,
                    exc,
                )

        if not frames:
            raise FileNotFoundError(
                f"All CSV files failed to load from: {raw_dir}"
            )

        # Concatenate with outer union so mismatched columns become NaN
        combined = pd.concat(frames, join="outer", ignore_index=True)

        # Strip leading/trailing whitespace from all column names
        combined.columns = [col.strip() for col in combined.columns]

        # Remove duplicate rows, keeping first occurrence
        combined = combined.drop_duplicates(keep="first")

        # Replace ±inf with NaN
        combined = combined.replace([np.inf, -np.inf], np.nan)

        # Drop all rows containing any NaN
        combined = combined.dropna()

        # Reset index after all cleaning
        combined = combined.reset_index(drop=True)

        # Apply optional row limit (after cleaning)
        if sample is not None:
            combined = combined.iloc[:sample]

        return combined
