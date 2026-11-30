"""
Unit and property-based tests for Preprocessor.load_data.
"""

import io
import logging
import os
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import src.config as config
from src.preprocessing.preprocessor import Preprocessor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_csv(path: str, df: pd.DataFrame) -> None:
    """Write a DataFrame to a CSV file at the given path."""
    df.to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------


class TestLoadDataEmptyDir:
    def test_empty_raw_dir_raises_file_not_found(self, tmp_path, monkeypatch):
        """FileNotFoundError is raised when data/raw/ is empty (no CSVs)."""
        monkeypatch.setattr(config, "RAW_DATA_DIR", str(tmp_path))
        p = Preprocessor()
        with pytest.raises(FileNotFoundError) as exc_info:
            p.load_data()
        # Absolute path of the (empty) directory must appear in the message
        assert os.path.abspath(str(tmp_path)) in str(exc_info.value)


class TestColumnNameStripping:
    def test_whitespace_column_names_stripped(self, tmp_path, monkeypatch):
        """Columns with leading/trailing whitespace are stripped after loading."""
        monkeypatch.setattr(config, "RAW_DATA_DIR", str(tmp_path))
        df = pd.DataFrame({" col_a ": [1.0, 2.0], "  col_b": [3.0, 4.0]})
        _write_csv(str(tmp_path / "data.csv"), df)

        p = Preprocessor()
        result = p.load_data()

        for col in result.columns:
            assert col == col.strip(), f"Column '{col}' has surrounding whitespace"


class TestDeduplication:
    def test_duplicates_removed_keep_first(self, tmp_path, monkeypatch):
        """Duplicate rows are removed; only the first occurrence is retained."""
        monkeypatch.setattr(config, "RAW_DATA_DIR", str(tmp_path))
        df = pd.DataFrame({"a": [1.0, 2.0, 1.0], "b": [10.0, 20.0, 10.0]})
        _write_csv(str(tmp_path / "data.csv"), df)

        p = Preprocessor()
        result = p.load_data()

        assert len(result) == 2
        assert list(result["a"]) == [1.0, 2.0]


class TestInfAndNanHandling:
    def test_inf_replaced_and_nan_rows_dropped(self, tmp_path, monkeypatch):
        """Rows with inf/-inf (→ NaN) are dropped; the clean row survives."""
        monkeypatch.setattr(config, "RAW_DATA_DIR", str(tmp_path))
        df = pd.DataFrame({
            "a": [float("inf"), float("-inf"), 3.0],
            "b": [1.0, 2.0, 4.0],
        })
        _write_csv(str(tmp_path / "data.csv"), df)

        p = Preprocessor()
        result = p.load_data()

        assert len(result) == 1
        assert result.iloc[0]["a"] == pytest.approx(3.0)
        assert result.iloc[0]["b"] == pytest.approx(4.0)


class TestPerFileFailure:
    def test_per_file_failure_logs_warning_and_continues(
        self, tmp_path, monkeypatch, caplog
    ):
        """A bad file is skipped with a WARNING; valid rows from good file are returned."""
        monkeypatch.setattr(config, "RAW_DATA_DIR", str(tmp_path))

        # Valid CSV
        good_df = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
        _write_csv(str(tmp_path / "good.csv"), good_df)

        # Malformed CSV (will fail pd.read_csv)
        bad_path = tmp_path / "bad.csv"
        bad_path.write_text("a,b\n1,2\n,,,,\x00\x01\x02broken")

        p = Preprocessor()
        with caplog.at_level(logging.WARNING, logger="src.preprocessing.preprocessor"):
            result = p.load_data()

        # Good rows should be present
        assert len(result) == 2
        # A WARNING must have been logged for the bad file
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) >= 1

    def test_all_files_fail_raises_file_not_found(self, tmp_path, monkeypatch):
        """FileNotFoundError is raised when every CSV in the directory fails to load."""
        monkeypatch.setattr(config, "RAW_DATA_DIR", str(tmp_path))

        # Write two files that will trigger read errors
        for name in ("bad1.csv", "bad2.csv"):
            path = tmp_path / name
            path.write_bytes(b"\xff\xfe" + b"\x00" * 10)  # invalid UTF-8 / binary

        p = Preprocessor()

        # Patch pd.read_csv to always raise to guarantee failure
        with mock.patch("pandas.read_csv", side_effect=pd.errors.ParserError("bad")):
            with pytest.raises(FileNotFoundError):
                p.load_data()


class TestSampleParameter:
    def test_sample_parameter_limits_rows(self, tmp_path, monkeypatch):
        """sample=10 returns exactly 10 rows from a 100-row CSV."""
        monkeypatch.setattr(config, "RAW_DATA_DIR", str(tmp_path))
        df = pd.DataFrame({"val": list(range(100)), "other": list(range(100, 200))})
        _write_csv(str(tmp_path / "data.csv"), df)

        p = Preprocessor()
        result = p.load_data(sample=10)

        assert len(result) == 10
        # First 10 values should be 0..9
        assert list(result["val"]) == list(range(10))


# ---------------------------------------------------------------------------
# Property-Based Tests
# ---------------------------------------------------------------------------

# Feature: network-intrusion-detection, Property 2: Column name whitespace is always stripped

# Strategy: generate a list of core names (alphanumeric + underscore), each wrapped
# in a fixed amount of whitespace so that the padded names are still unique as strings.
_core_name_st = st.text(
    alphabet=st.characters(
        whitelist_categories=("Lu", "Ll", "Nd"),
        whitelist_characters="_",
    ),
    min_size=1,
    max_size=8,
)

_padding_st = st.sampled_from(["", " ", "  ", "\t"])

_padded_col_st = st.tuples(_padding_st, _core_name_st, _padding_st).map(
    lambda t: t[0] + t[1] + t[2]
)


@given(
    col_names=st.lists(
        _padded_col_st,
        min_size=1,
        max_size=5,
        unique=True,
    )
)
@settings(
    max_examples=50,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
    deadline=None,
)
def test_column_name_whitespace_always_stripped(col_names):
    """
    # Feature: network-intrusion-detection, Property 2: Column name whitespace is always stripped
    For any CSV whose column names have arbitrary leading/trailing whitespace,
    Preprocessor.load_data must return a DataFrame with no such whitespace.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Build a DataFrame with the generated (possibly-padded) column names
        data = {col: [1.0, 2.0] for col in col_names}
        df = pd.DataFrame(data)
        _write_csv(os.path.join(tmp_dir, "data.csv"), df)

        with mock.patch.object(config, "RAW_DATA_DIR", tmp_dir):
            p = Preprocessor()
            result = p.load_data()

        for col in result.columns:
            assert col == col.strip(), (
                f"Column '{col}' still has surrounding whitespace after load_data"
            )


@st.composite
def dataframe_with_duplicates(draw):
    """
    Strategy that produces a dict suitable for pd.DataFrame with at least
    one duplicated row.  All columns are pure-float to avoid NaN-drop issues.
    """
    n_cols = draw(st.integers(min_value=1, max_value=4))
    col_names = [f"col_{i}" for i in range(n_cols)]

    # Generate a pool of base rows (each row is a tuple of finite floats)
    base_rows = draw(
        st.lists(
            st.tuples(*[st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False) for _ in range(n_cols)]),
            min_size=2,
            max_size=8,
        )
    )

    # Pick one row to duplicate and insert it at a random later position
    dup_idx = draw(st.integers(min_value=0, max_value=len(base_rows) - 1))
    dup_row = base_rows[dup_idx]
    insert_at = draw(st.integers(min_value=dup_idx + 1, max_value=len(base_rows)))
    rows = base_rows[:insert_at] + [dup_row] + base_rows[insert_at:]

    data = {col: [row[i] for row in rows] for i, col in enumerate(col_names)}
    return data, dup_row, col_names


# Feature: network-intrusion-detection, Property 3: Deduplication retains only first occurrence
@given(df_info=dataframe_with_duplicates())
@settings(
    max_examples=50,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
    deadline=None,
)
def test_deduplication_retains_first_occurrence(df_info):
    """
    # Feature: network-intrusion-detection, Property 3: Deduplication retains only first occurrence
    For any DataFrame with repeated rows, after load_data:
    - no duplicate rows remain in the output, and
    - every row in the output was present in the input.
    """
    data, _dup_row, _cols = df_info
    df = pd.DataFrame(data)

    with tempfile.TemporaryDirectory() as tmp_dir:
        _write_csv(os.path.join(tmp_dir, "data.csv"), df)

        with mock.patch.object(config, "RAW_DATA_DIR", tmp_dir):
            p = Preprocessor()
            result = p.load_data()

    # No duplicates in the output
    assert not result.duplicated().any(), "Output DataFrame still contains duplicate rows"

    # Every output row must exist somewhere in the input DataFrame
    for _, out_row in result.iterrows():
        match = (df == out_row).all(axis=1)
        assert match.any(), (
            f"Output row {out_row.to_dict()} not found in input DataFrame"
        )
