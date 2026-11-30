"""
Unit tests for Feature_Engineer.engineer_features (Task 3.1 / Task 3.5).

Covers:
  - Requirement 2.1  label column separation
  - Requirement 2.2  metadata extraction and preservation
  - Requirement 2.3  missing metadata column → NaN + WARNING
  - Requirement 2.4  zero-variance column removal
  - Requirement 2.5  LabelEncoder persistence
  - Requirement 2.6  output CSV files written, no StandardScaler applied
  - Requirement 2.7  non-finite values raise ValueError before writing
  - Requirement 2.8  no usable columns raises ValueError, no files written
"""

import logging
import os

import joblib
import numpy as np
import pandas as pd
import pytest

import src.config as config
from src.preprocessing.feature_engineer import Feature_Engineer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_df(
    n_rows: int = 10,
    include_label: bool = True,
    include_metadata: bool = True,
    extra_cols: dict | None = None,
    zero_var_col: str | None = None,
    object_col: str | None = None,
) -> pd.DataFrame:
    """
    Build a minimal valid DataFrame that Feature_Engineer can process.

    All numeric feature values are finite floats.
    """
    rng = np.random.default_rng(seed=0)
    data: dict = {}

    if include_label:
        data["Label"] = rng.choice(["BENIGN", "DoS Hulk", "PortScan"], size=n_rows)

    if include_metadata:
        data["Source IP"] = [f"192.168.0.{i}" for i in range(n_rows)]
        data["Destination IP"] = [f"10.0.0.{i}" for i in range(n_rows)]
        data["Destination Port"] = rng.integers(1024, 65535, size=n_rows).astype(float)
        data["Timestamp"] = pd.date_range("2017-07-07", periods=n_rows, freq="s").astype(str)

    # At least two numeric feature columns
    data["feat_a"] = rng.random(n_rows)
    data["feat_b"] = rng.random(n_rows) + 1.0

    if zero_var_col:
        data[zero_var_col] = np.full(n_rows, 42.0)

    if object_col:
        data[object_col] = ["some_string"] * n_rows

    if extra_cols:
        data.update(extra_cols)

    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# 1. Label column separation (Req 2.1)
# ---------------------------------------------------------------------------

class TestLabelSeparation:
    def test_label_not_in_feature_matrix(self, tmp_path, monkeypatch):
        """'Label' column must not appear in X."""
        monkeypatch.setattr(config, "PROCESSED_DIR", str(tmp_path / "processed"))
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))
        df = _make_df()
        fe = Feature_Engineer()
        X, y, metadata = fe.engineer_features(df)
        assert "Label" not in X.columns

    def test_y_has_correct_length(self, tmp_path, monkeypatch):
        """y must have the same number of rows as the input DataFrame."""
        monkeypatch.setattr(config, "PROCESSED_DIR", str(tmp_path / "processed"))
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))
        df = _make_df(n_rows=15)
        fe = Feature_Engineer()
        X, y, metadata = fe.engineer_features(df)
        assert len(y) == len(df)

    def test_missing_label_column_raises_value_error(self, tmp_path, monkeypatch):
        """Missing label column raises ValueError before any file is written."""
        monkeypatch.setattr(config, "PROCESSED_DIR", str(tmp_path / "processed"))
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))
        df = _make_df(include_label=False)
        fe = Feature_Engineer()
        with pytest.raises(ValueError, match="Label column"):
            fe.engineer_features(df)


# ---------------------------------------------------------------------------
# 2. Metadata extraction and preservation (Req 2.2)
# ---------------------------------------------------------------------------

class TestMetadataExtraction:
    def test_metadata_columns_not_in_X(self, tmp_path, monkeypatch):
        """None of the four metadata columns may appear in the ML feature matrix."""
        monkeypatch.setattr(config, "PROCESSED_DIR", str(tmp_path / "processed"))
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))
        df = _make_df(include_metadata=True)
        fe = Feature_Engineer()
        X, y, metadata = fe.engineer_features(df)
        for col in ["Source IP", "Destination IP", "Destination Port", "Timestamp"]:
            assert col not in X.columns, f"Metadata column '{col}' leaked into X"

    def test_metadata_df_has_four_canonical_columns(self, tmp_path, monkeypatch):
        """metadata DataFrame must contain the four canonical metadata column names."""
        monkeypatch.setattr(config, "PROCESSED_DIR", str(tmp_path / "processed"))
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))
        df = _make_df(include_metadata=True)
        fe = Feature_Engineer()
        X, y, metadata = fe.engineer_features(df)
        for col in config.METADATA_COLUMNS:
            assert col in metadata.columns, f"'{col}' missing from metadata DataFrame"

    def test_metadata_csv_written(self, tmp_path, monkeypatch):
        """metadata.csv must be written to data/processed/."""
        processed_dir = str(tmp_path / "processed")
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))
        df = _make_df()
        fe = Feature_Engineer()
        fe.engineer_features(df)
        assert os.path.exists(os.path.join(processed_dir, "metadata.csv"))


# ---------------------------------------------------------------------------
# 3. Missing metadata column fills with NaN and logs WARNING (Req 2.3)
# ---------------------------------------------------------------------------

class TestMissingMetadataColumn:
    def test_missing_metadata_fills_nan_and_logs_warning(
        self, tmp_path, monkeypatch, caplog
    ):
        """
        When one or more metadata columns are absent, they are filled with NaN
        in metadata.csv and a WARNING is logged (not an error raised).
        """
        monkeypatch.setattr(config, "PROCESSED_DIR", str(tmp_path / "processed"))
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))
        # Build DF without any metadata columns
        df = _make_df(include_metadata=False)
        fe = Feature_Engineer()

        with caplog.at_level(logging.WARNING, logger="src.preprocessing.feature_engineer"):
            X, y, metadata = fe.engineer_features(df)

        # All four metadata columns present, all NaN
        for col in config.METADATA_COLUMNS:
            assert col in metadata.columns
            assert metadata[col].isna().all(), f"Expected NaN in metadata['{col}']"

        # At least one WARNING logged per missing column
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) >= 1

    def test_no_exception_when_metadata_absent(self, tmp_path, monkeypatch):
        """engineer_features must not raise when metadata columns are absent."""
        monkeypatch.setattr(config, "PROCESSED_DIR", str(tmp_path / "processed"))
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))
        df = _make_df(include_metadata=False)
        fe = Feature_Engineer()
        # Should complete without raising
        X, y, metadata = fe.engineer_features(df)
        assert X is not None


# ---------------------------------------------------------------------------
# 4. Zero-variance column removal (Req 2.4)
# ---------------------------------------------------------------------------

class TestZeroVarianceRemoval:
    def test_zero_variance_column_not_in_X(self, tmp_path, monkeypatch):
        """A column with identical values across all rows must be dropped from X."""
        monkeypatch.setattr(config, "PROCESSED_DIR", str(tmp_path / "processed"))
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))
        df = _make_df(zero_var_col="constant_col")
        fe = Feature_Engineer()
        X, y, metadata = fe.engineer_features(df)
        assert "constant_col" not in X.columns

    def test_varying_column_retained(self, tmp_path, monkeypatch):
        """A column with non-zero variance must be retained in X."""
        monkeypatch.setattr(config, "PROCESSED_DIR", str(tmp_path / "processed"))
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))
        df = _make_df()
        fe = Feature_Engineer()
        X, y, metadata = fe.engineer_features(df)
        assert "feat_a" in X.columns
        assert "feat_b" in X.columns


# ---------------------------------------------------------------------------
# 5. Object/category column removal (Req 2.3)
# ---------------------------------------------------------------------------

class TestObjectColumnRemoval:
    def test_object_column_not_in_feature_matrix(self, tmp_path, monkeypatch):
        """Object-dtype columns (other than metadata) must be dropped from X."""
        monkeypatch.setattr(config, "PROCESSED_DIR", str(tmp_path / "processed"))
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))
        df = _make_df(object_col="protocol_name")
        fe = Feature_Engineer()
        X, y, metadata = fe.engineer_features(df)
        assert "protocol_name" not in X.columns


# ---------------------------------------------------------------------------
# 6. No usable columns raises ValueError, no files written (Req 2.8)
# ---------------------------------------------------------------------------

class TestNoUsableColumnsGuard:
    def test_no_usable_cols_raises_value_error(self, tmp_path, monkeypatch):
        """If all feature columns are removed, ValueError is raised before any write."""
        processed_dir = str(tmp_path / "processed")
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))

        # Only a label column + one constant column → zero-variance filter removes it
        n = 10
        df = pd.DataFrame({
            "Label": ["BENIGN"] * n,
            "only_constant": np.full(n, 1.0),
        })
        fe = Feature_Engineer()
        with pytest.raises(ValueError, match="[Nn]o usable numeric feature"):
            fe.engineer_features(df)

        # No CSV files should have been written
        assert not os.path.exists(os.path.join(processed_dir, "X_processed.csv"))


# ---------------------------------------------------------------------------
# 7. Non-finite values raise ValueError before writing (Req 2.7)
# ---------------------------------------------------------------------------

class TestNonFiniteGuard:
    def test_non_finite_in_feature_raises_value_error(self, tmp_path, monkeypatch):
        """
        If X contains NaN/inf after all cleaning steps, ValueError is raised
        and no output files are written.
        """
        processed_dir = str(tmp_path / "processed")
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))

        # Inject NaN into a numeric feature column; the Preprocessor would
        # normally drop such rows, but Feature_Engineer gets the raw df here.
        df = _make_df(n_rows=5)
        df.loc[2, "feat_a"] = np.nan  # inject non-finite directly

        fe = Feature_Engineer()
        with pytest.raises(ValueError, match="[Nn]on-finite"):
            fe.engineer_features(df)

        assert not os.path.exists(os.path.join(processed_dir, "X_processed.csv"))


# ---------------------------------------------------------------------------
# 8. LabelEncoder persistence (Req 2.5)
# ---------------------------------------------------------------------------

class TestLabelEncoderPersistence:
    def test_label_encoder_written_to_models(self, tmp_path, monkeypatch):
        """label_encoder.joblib must be created in models/."""
        models_dir = str(tmp_path / "models")
        monkeypatch.setattr(config, "PROCESSED_DIR", str(tmp_path / "processed"))
        monkeypatch.setattr(config, "MODELS_DIR", models_dir)
        df = _make_df()
        fe = Feature_Engineer()
        fe.engineer_features(df)
        encoder_path = os.path.join(models_dir, "label_encoder.joblib")
        assert os.path.exists(encoder_path)

    def test_label_encoder_round_trip(self, tmp_path, monkeypatch):
        """
        The persisted LabelEncoder must decode encoded integers back to the
        original class names exactly (Property 4: encode-decode identity).
        """
        models_dir = str(tmp_path / "models")
        monkeypatch.setattr(config, "PROCESSED_DIR", str(tmp_path / "processed"))
        monkeypatch.setattr(config, "MODELS_DIR", models_dir)
        classes = ["BENIGN", "DoS Hulk", "PortScan"]
        n = 30
        rng = np.random.default_rng(1)
        df = _make_df(n_rows=n)
        df["Label"] = rng.choice(classes, size=n)

        fe = Feature_Engineer()
        X, y, metadata = fe.engineer_features(df)

        le = joblib.load(os.path.join(models_dir, "label_encoder.joblib"))
        decoded = le.inverse_transform(y.values)
        expected = df["Label"].values
        np.testing.assert_array_equal(decoded, expected)


# ---------------------------------------------------------------------------
# 9. Output CSV files written correctly (Req 2.6)
# ---------------------------------------------------------------------------

class TestOutputFiles:
    def test_all_three_csvs_written(self, tmp_path, monkeypatch):
        """X_processed.csv, y_processed.csv, and metadata.csv must all be created."""
        processed_dir = str(tmp_path / "processed")
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))
        fe = Feature_Engineer()
        fe.engineer_features(_make_df())
        for fname in ("X_processed.csv", "y_processed.csv", "metadata.csv"):
            assert os.path.exists(os.path.join(processed_dir, fname)), \
                f"{fname} not found after engineer_features"

    def test_csvs_have_correct_row_count(self, tmp_path, monkeypatch):
        """Row counts in all three output CSVs must equal the input row count."""
        processed_dir = str(tmp_path / "processed")
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))
        n = 20
        fe = Feature_Engineer()
        fe.engineer_features(_make_df(n_rows=n))
        for fname in ("X_processed.csv", "y_processed.csv", "metadata.csv"):
            loaded = pd.read_csv(os.path.join(processed_dir, fname))
            assert len(loaded) == n, f"{fname}: expected {n} rows, got {len(loaded)}"

    def test_x_processed_has_no_index_column(self, tmp_path, monkeypatch):
        """X_processed.csv must not include a row-index column."""
        processed_dir = str(tmp_path / "processed")
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))
        fe = Feature_Engineer()
        fe.engineer_features(_make_df())
        X_loaded = pd.read_csv(os.path.join(processed_dir, "X_processed.csv"))
        # An unnamed index column would appear as 'Unnamed: 0'
        assert "Unnamed: 0" not in X_loaded.columns

    def test_x_processed_all_finite(self, tmp_path, monkeypatch):
        """Every value in X_processed.csv must be a finite floating-point number."""
        processed_dir = str(tmp_path / "processed")
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        monkeypatch.setattr(config, "MODELS_DIR", str(tmp_path / "models"))
        fe = Feature_Engineer()
        fe.engineer_features(_make_df())
        X_loaded = pd.read_csv(os.path.join(processed_dir, "X_processed.csv"))
        assert np.isfinite(X_loaded.values).all(), \
            "X_processed.csv contains non-finite values"

    def test_no_scaler_in_models_dir(self, tmp_path, monkeypatch):
        """
        engineer_features must NOT create a scaler.joblib — scaling belongs
        in the Classifier (design: leakage-free ML, Requirement 2.6).
        """
        models_dir = str(tmp_path / "models")
        monkeypatch.setattr(config, "PROCESSED_DIR", str(tmp_path / "processed"))
        monkeypatch.setattr(config, "MODELS_DIR", models_dir)
        fe = Feature_Engineer()
        fe.engineer_features(_make_df())
        scaler_path = os.path.join(models_dir, "scaler.joblib")
        assert not os.path.exists(scaler_path), \
            "scaler.joblib must NOT be created by Feature_Engineer"
