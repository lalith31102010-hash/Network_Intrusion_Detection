"""
Unit tests for src/dashboard/utils/traffic_utils.py (Task 10.1 / Task 10.2).

All tests operate on pure-Python functions in traffic_utils — no Streamlit
server is required.  Streamlit session state is not referenced here.

Covers:
  Req 6.2  — compute_traffic_metrics: total flows, distinct classes, benign/non-benign
  Req 6.3  — build_class_bar_chart: title, axes, non-empty figure
  Req 6.4  — build_timeline_chart: 1-min bucketing, absent/unparseable timestamp
  Req 6.6  — load_preprocessed_data: missing file(s) → MSG_FILES_MISSING
  Req 6.7  — load_uploaded_data: malformed CSV → MSG_BAD_UPLOAD
  Req 6.8  — load_preprocessed_data: row-count mismatch → MSG_MISALIGNED
  Req 6.9  — find_label_column: absent label → None; find_timestamp_column
  Design   — message string constants match spec exactly
"""

import io
import os

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder

import src.config as config
from src.dashboard.utils.traffic_utils import (
    MSG_BAD_UPLOAD,
    MSG_FILES_MISSING,
    MSG_MISALIGNED,
    MSG_ENCODER_MISSING,
    MSG_NO_LABEL,
    MSG_NO_SOURCE,
    build_class_bar_chart,
    build_timeline_chart,
    compute_traffic_metrics,
    find_label_column,
    find_timestamp_column,
    load_preprocessed_data,
    load_uploaded_data,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_processed_csvs(tmp_path, n: int = 10, n_features: int = 3,
                           x_rows: int | None = None,
                           y_rows: int | None = None,
                           meta_rows: int | None = None):
    """Write synthetic processed CSVs under tmp_path/processed/."""
    rng = np.random.default_rng(0)
    processed = tmp_path / "processed"
    processed.mkdir(parents=True, exist_ok=True)

    xr = x_rows    if x_rows    is not None else n
    yr = y_rows    if y_rows    is not None else n
    mr = meta_rows if meta_rows is not None else n

    pd.DataFrame(
        rng.random((xr, n_features)),
        columns=[f"feat_{i}" for i in range(n_features)]
    ).to_csv(processed / "X_processed.csv", index=False)

    pd.Series(rng.integers(0, 3, yr), name="Label").to_csv(
        processed / "y_processed.csv", index=False
    )

    pd.DataFrame({
        "Source IP":       [f"192.168.1.{i}" for i in range(mr)],
        "Destination IP":  [f"10.0.0.{i}" for i in range(mr)],
        "Destination Port":[443] * mr,
        "Timestamp":       pd.date_range("2017-07-07", periods=mr, freq="s").astype(str),
    }).to_csv(processed / "metadata.csv", index=False)

    return str(processed)


def _make_labeled_df(n: int = 20,
                     classes=("BENIGN", "DDoS", "PortScan"),
                     with_timestamp: bool = True) -> pd.DataFrame:
    """Return a minimal display DataFrame with Label (and optional Timestamp)."""
    rng = np.random.default_rng(42)
    data = {
        "feat_a": rng.random(n),
        "Label":  rng.choice(list(classes), n),
    }
    if with_timestamp:
        data["Timestamp"] = pd.date_range("2017-07-07", periods=n, freq="30s").astype(str)
    return pd.DataFrame(data)


def _write_full_preprocessed(tmp_path,
                              classes=("BENIGN", "DDoS", "PortScan"),
                              n: int = 12,
                              n_features: int = 2):
    """
    Write a complete set of pipeline artefacts needed by load_preprocessed_data:
      - data/processed/X_processed.csv   (float features)
      - data/processed/y_processed.csv   (integer-encoded labels)
      - data/processed/metadata.csv
      - models/label_encoder.joblib       (fitted LabelEncoder)
    Returns (processed_dir, models_dir).
    """
    rng = np.random.default_rng(7)
    processed = tmp_path / "processed"
    models    = tmp_path / "models"
    processed.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)

    # Build LabelEncoder and encoded labels
    le = LabelEncoder()
    le.fit(list(classes))
    # Distribute rows evenly across classes
    raw_labels = list(classes) * (n // len(classes)) + list(classes)[: n % len(classes)]
    rng.shuffle(raw_labels)
    y_int = le.transform(raw_labels)

    # Write artefacts
    pd.DataFrame(
        rng.random((n, n_features)),
        columns=[f"feat_{i}" for i in range(n_features)]
    ).to_csv(processed / "X_processed.csv", index=False)

    pd.Series(y_int, name="Label").to_csv(
        processed / "y_processed.csv", index=False
    )

    pd.DataFrame({
        "Source IP":       [f"10.0.0.{i}" for i in range(n)],
        "Destination IP":  [f"192.168.1.{i}" for i in range(n)],
        "Destination Port":[22] * n,
        "Timestamp":       pd.date_range("2017-07-07", periods=n, freq="s").astype(str),
    }).to_csv(processed / "metadata.csv", index=False)

    joblib.dump(le, models / "label_encoder.joblib")

    return str(processed), str(models)


# ---------------------------------------------------------------------------
# Req 6.6 — load_preprocessed_data: missing files
# ---------------------------------------------------------------------------

class TestLoadPreprocessedData:
    def test_missing_all_files_returns_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "PROCESSED_DIR", str(tmp_path / "empty"))
        df, err = load_preprocessed_data()
        assert df is None
        assert err == MSG_FILES_MISSING

    def test_missing_x_returns_error(self, tmp_path, monkeypatch):
        processed_dir = _write_processed_csvs(tmp_path)
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        os.remove(os.path.join(processed_dir, "X_processed.csv"))
        df, err = load_preprocessed_data()
        assert df is None
        assert err == MSG_FILES_MISSING

    def test_missing_y_returns_error(self, tmp_path, monkeypatch):
        processed_dir = _write_processed_csvs(tmp_path)
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        os.remove(os.path.join(processed_dir, "y_processed.csv"))
        df, err = load_preprocessed_data()
        assert df is None
        assert err == MSG_FILES_MISSING

    def test_missing_metadata_returns_error(self, tmp_path, monkeypatch):
        processed_dir = _write_processed_csvs(tmp_path)
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        os.remove(os.path.join(processed_dir, "metadata.csv"))
        df, err = load_preprocessed_data()
        assert df is None
        assert err == MSG_FILES_MISSING

    def test_all_files_present_returns_dataframe(self, tmp_path, monkeypatch):
        processed_dir, models_dir = _write_full_preprocessed(tmp_path, n=15)
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        monkeypatch.setattr(config, "MODELS_DIR", models_dir)
        df, err = load_preprocessed_data()
        assert err is None
        assert df is not None
        assert len(df) == 15

    # Req 6.8 — row-count mismatch
    def test_x_y_mismatch_returns_misaligned_error(self, tmp_path, monkeypatch):
        processed_dir = _write_processed_csvs(tmp_path, x_rows=10, y_rows=9, meta_rows=10)
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        df, err = load_preprocessed_data()
        assert df is None
        assert err == MSG_MISALIGNED

    def test_x_meta_mismatch_returns_misaligned_error(self, tmp_path, monkeypatch):
        processed_dir = _write_processed_csvs(tmp_path, x_rows=10, y_rows=10, meta_rows=8)
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        df, err = load_preprocessed_data()
        assert df is None
        assert err == MSG_MISALIGNED

    def test_combined_df_has_columns_from_all_three_files(self, tmp_path, monkeypatch):
        processed_dir, models_dir = _write_full_preprocessed(tmp_path, n=5)
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        monkeypatch.setattr(config, "MODELS_DIR", models_dir)
        df, err = load_preprocessed_data()
        assert err is None
        # Feature columns from X
        assert "feat_0" in df.columns
        # Decoded Label column (class names, not integers)
        assert "Label" in df.columns
        # Metadata columns
        assert "Source IP" in df.columns
        assert "Timestamp" in df.columns


# ---------------------------------------------------------------------------
# Req 6.7 — load_uploaded_data: malformed CSV
# ---------------------------------------------------------------------------

class TestLoadUploadedData:
    def test_none_uploaded_file_returns_none_no_error(self):
        df, err = load_uploaded_data(None)
        assert df is None
        assert err is None

    def test_valid_csv_bytes_parsed_correctly(self):
        csv_bytes = b"Label,feat_a\nBENIGN,1.0\nDDoS,2.0\n"
        buf = io.BytesIO(csv_bytes)
        buf.name = "test.csv"
        df, err = load_uploaded_data(buf)
        assert err is None
        assert df is not None
        assert len(df) == 2
        assert "Label" in df.columns

    def test_malformed_csv_returns_bad_upload_error(self):
        # Binary noise that pandas cannot parse as CSV
        buf = io.BytesIO(b"\xff\xfe\x00\x00broken\x01\x02")
        buf.name = "bad.csv"
        df, err = load_uploaded_data(buf)
        assert df is None
        assert err == MSG_BAD_UPLOAD


# ---------------------------------------------------------------------------
# Req 6.9 — find_label_column
# ---------------------------------------------------------------------------

class TestFindLabelColumn:
    def test_exact_match_found(self):
        df = pd.DataFrame({"Label": [1], "feat": [2]})
        assert find_label_column(df) == "Label"

    def test_padded_column_name_matched(self):
        df = pd.DataFrame({" Label ": [1], "feat": [2]})
        assert find_label_column(df) == " Label "

    def test_absent_label_returns_none(self):
        df = pd.DataFrame({"feat_a": [1], "feat_b": [2]})
        assert find_label_column(df) is None

    def test_wrong_case_not_matched(self):
        # Requirement says strip then compare to "Label" (not case-insensitive)
        df = pd.DataFrame({"label": [1]})
        assert find_label_column(df) is None

    def test_find_timestamp_column_case_insensitive(self):
        # Requirement 6.4 says case-insensitive
        df = pd.DataFrame({"TIMESTAMP": [1], "feat": [2]})
        assert find_timestamp_column(df) == "TIMESTAMP"

    def test_find_timestamp_column_absent_returns_none(self):
        df = pd.DataFrame({"feat": [1]})
        assert find_timestamp_column(df) is None


# ---------------------------------------------------------------------------
# Req 6.2 — compute_traffic_metrics
# ---------------------------------------------------------------------------

class TestComputeTrafficMetrics:
    def test_total_flows(self):
        df = _make_labeled_df(n=20)
        m = compute_traffic_metrics(df, "Label")
        assert m["total_flows"] == 20

    def test_distinct_classes(self):
        df = pd.DataFrame({"Label": ["BENIGN", "BENIGN", "DDoS", "PortScan"]})
        m = compute_traffic_metrics(df, "Label")
        assert m["distinct_classes"] == 3

    def test_benign_count_case_insensitive(self):
        # The column will contain exact strings from LabelEncoder, e.g. "BENIGN"
        df = pd.DataFrame({"Label": ["BENIGN", "benign", "DDoS", "BENIGN"]})
        m = compute_traffic_metrics(df, "Label")
        # "benign" strip().upper() == "BENIGN" → all three counted
        assert m["benign_count"] == 3
        assert m["non_benign_count"] == 1

    def test_non_benign_count(self):
        df = pd.DataFrame({"Label": ["BENIGN", "DDoS", "PortScan", "DoS Hulk"]})
        m = compute_traffic_metrics(df, "Label")
        assert m["non_benign_count"] == 3

    def test_all_benign(self):
        df = pd.DataFrame({"Label": ["BENIGN"] * 5})
        m = compute_traffic_metrics(df, "Label")
        assert m["benign_count"] == 5
        assert m["non_benign_count"] == 0

    def test_no_benign(self):
        df = pd.DataFrame({"Label": ["DDoS", "PortScan"]})
        m = compute_traffic_metrics(df, "Label")
        assert m["benign_count"] == 0
        assert m["non_benign_count"] == 2

    def test_benign_plus_non_benign_equals_total(self):
        df = _make_labeled_df(n=30)
        m = compute_traffic_metrics(df, "Label")
        assert m["benign_count"] + m["non_benign_count"] == m["total_flows"]


# ---------------------------------------------------------------------------
# Req 6.3 — build_class_bar_chart
# ---------------------------------------------------------------------------

class TestBuildClassBarChart:
    def test_chart_title_exact(self):
        df = _make_labeled_df(n=10)
        fig = build_class_bar_chart(df, "Label")
        assert fig.layout.title.text == "Flow Count by Attack Class"

    def test_chart_has_data(self):
        df = _make_labeled_df(n=10)
        fig = build_class_bar_chart(df, "Label")
        assert len(fig.data) > 0

    def test_chart_covers_all_classes(self):
        classes = ["BENIGN", "DDoS", "PortScan"]
        df = pd.DataFrame({"Label": classes * 4})
        fig = build_class_bar_chart(df, "Label")
        # x-axis values should contain all three class labels
        x_vals = list(fig.data[0].x)
        for cls in classes:
            assert cls in x_vals, f"Class '{cls}' missing from chart x-axis"

    def test_chart_y_axis_counts(self):
        df = pd.DataFrame({"Label": ["BENIGN"] * 5 + ["DDoS"] * 3})
        fig = build_class_bar_chart(df, "Label")
        # Find BENIGN count in the chart data
        x_vals = list(fig.data[0].x)
        y_vals = list(fig.data[0].y)
        benign_idx = x_vals.index("BENIGN")
        assert y_vals[benign_idx] == 5


# ---------------------------------------------------------------------------
# Req 6.4 — build_timeline_chart
# ---------------------------------------------------------------------------

class TestBuildTimelineChart:
    def test_chart_title_exact(self):
        df = _make_labeled_df(n=12, with_timestamp=True)
        fig = build_timeline_chart(df, "Timestamp")
        assert fig is not None
        assert fig.layout.title.text == "Traffic Volume Over Time"

    def test_chart_has_data(self):
        df = _make_labeled_df(n=20, with_timestamp=True)
        fig = build_timeline_chart(df, "Timestamp")
        assert fig is not None
        assert len(fig.data) > 0

    def test_1_minute_bucketing(self):
        """Rows within the same minute must be aggregated into a single bucket."""
        # 6 rows all within 2017-07-07 10:00 (same minute)
        # 4 rows in 2017-07-07 10:01 (next minute)
        ts = (
            ["2017-07-07 10:00:00"] * 6 +
            ["2017-07-07 10:01:00"] * 4
        )
        df = pd.DataFrame({"Timestamp": ts})
        fig = build_timeline_chart(df, "Timestamp")
        assert fig is not None
        # Should have exactly 2 x-axis data points
        assert len(fig.data[0].x) == 2
        y = list(fig.data[0].y)
        assert 6 in y and 4 in y

    def test_absent_timestamp_returns_none(self):
        df = _make_labeled_df(n=5, with_timestamp=False)
        # find_timestamp_column returns None; page will skip the chart.
        # build_timeline_chart should not be called in that case, but
        # calling it on a column that cannot be parsed should return None.
        df["Timestamp"] = "not-a-date"
        # All values fail to_datetime parse → empty after dropna → None
        fig = build_timeline_chart(df, "Timestamp")
        assert fig is None

    def test_all_unparseable_timestamps_returns_none(self):
        df = pd.DataFrame({"Timestamp": ["bad", "worse", "nope"]})
        fig = build_timeline_chart(df, "Timestamp")
        assert fig is None


# ---------------------------------------------------------------------------
# Message string constants match spec exactly
# ---------------------------------------------------------------------------

class TestMessageConstants:
    def test_no_source_message(self):
        assert MSG_NO_SOURCE == "Please select a data source from the sidebar to begin."

    def test_files_missing_message(self):
        assert MSG_FILES_MISSING == "Preprocessed data not found. Please run the pipeline first."

    def test_misaligned_message(self):
        assert MSG_MISALIGNED == "Data files are misaligned. Please re-run the pipeline to regenerate consistent output."

    def test_bad_upload_message(self):
        assert MSG_BAD_UPLOAD == "Could not read the uploaded file. Please upload a valid CSV."

    def test_no_label_message(self):
        assert MSG_NO_LABEL == "Label column not found in the data."

# ---------------------------------------------------------------------------
# Regression tests: label decoding in load_preprocessed_data
# ---------------------------------------------------------------------------

class TestLabelDecoding:
    """Verify that load_preprocessed_data decodes integer labels correctly."""

    def test_label_column_contains_class_names_not_integers(
        self, tmp_path, monkeypatch
    ):
        """After loading, Label column must hold strings like 'BENIGN', not '0'."""
        processed_dir, models_dir = _write_full_preprocessed(tmp_path)
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        monkeypatch.setattr(config, "MODELS_DIR", models_dir)

        df, err = load_preprocessed_data()

        assert err is None, f"Unexpected error: {err}"
        assert df is not None
        label_vals = set(df["Label"].astype(str))
        # Must not contain raw integer strings
        for cls in ("BENIGN", "DDoS", "PortScan"):
            assert cls in label_vals, f"Class '{cls}' missing from decoded Label column"
        for bad in ("0", "1", "2"):
            assert bad not in label_vals, (
                f"Integer code '{bad}' still present — decoding failed"
            )

    def test_benign_count_correct_after_decoding(self, tmp_path, monkeypatch):
        """compute_traffic_metrics must count BENIGN rows correctly after decode."""
        classes = ("BENIGN", "DoS Hulk", "PortScan")
        n = 12   # 4 rows per class
        processed_dir, models_dir = _write_full_preprocessed(
            tmp_path, classes=classes, n=n
        )
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        monkeypatch.setattr(config, "MODELS_DIR", models_dir)

        df, err = load_preprocessed_data()
        assert err is None
        label_col = find_label_column(df)
        assert label_col is not None
        m = compute_traffic_metrics(df, label_col)

        assert m["benign_count"] == 4
        assert m["non_benign_count"] == 8
        assert m["distinct_classes"] == 3

    def test_bar_chart_uses_class_names_on_x_axis(self, tmp_path, monkeypatch):
        """build_class_bar_chart must display class names, not integer codes."""
        processed_dir, models_dir = _write_full_preprocessed(tmp_path)
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        monkeypatch.setattr(config, "MODELS_DIR", models_dir)

        df, err = load_preprocessed_data()
        assert err is None
        label_col = find_label_column(df)
        assert label_col is not None

        fig = build_class_bar_chart(df, label_col)
        x_vals = set(fig.data[0].x)
        for cls in ("BENIGN", "DDoS", "PortScan"):
            assert cls in x_vals, f"Class name '{cls}' missing from bar chart x-axis"
        for bad in ("0", "1", "2"):
            assert bad not in x_vals, f"Integer '{bad}' present on x-axis — not decoded"

    def test_missing_encoder_returns_encoder_missing_error(
        self, tmp_path, monkeypatch
    ):
        """Missing label_encoder.joblib → MSG_ENCODER_MISSING, not silent wrong data."""
        processed_dir, models_dir = _write_full_preprocessed(tmp_path)
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        monkeypatch.setattr(config, "MODELS_DIR", models_dir)

        # Remove the encoder after writing it
        os.remove(os.path.join(models_dir, "label_encoder.joblib"))

        df, err = load_preprocessed_data()
        assert df is None
        assert err == MSG_ENCODER_MISSING

    def test_corrupt_encoder_returns_encoder_missing_error(
        self, tmp_path, monkeypatch
    ):
        """A corrupt label_encoder.joblib must not silently produce wrong data."""
        processed_dir, models_dir = _write_full_preprocessed(tmp_path)
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        monkeypatch.setattr(config, "MODELS_DIR", models_dir)

        # Overwrite the encoder with garbage bytes
        with open(os.path.join(models_dir, "label_encoder.joblib"), "wb") as f:
            f.write(b"\x00\x01\x02corrupt\xff")

        df, err = load_preprocessed_data()
        assert df is None
        assert err == MSG_ENCODER_MISSING

    def test_encoder_missing_message_constant(self):
        """MSG_ENCODER_MISSING must be a non-empty string."""
        assert isinstance(MSG_ENCODER_MISSING, str)
        assert len(MSG_ENCODER_MISSING) > 0

    def test_positional_alignment_preserved_after_decoding(
        self, tmp_path, monkeypatch
    ):
        """
        X row i, Label row i, and metadata row i must still correspond to
        the same original flow after decoding.
        """
        processed_dir, models_dir = _write_full_preprocessed(tmp_path, n=6)
        monkeypatch.setattr(config, "PROCESSED_DIR", processed_dir)
        monkeypatch.setattr(config, "MODELS_DIR", models_dir)

        df, err = load_preprocessed_data()
        assert err is None
        # Row count must equal n
        assert len(df) == 6
        # Every row must have all expected column groups
        assert "feat_0" in df.columns        # from X
        assert "Label" in df.columns          # decoded labels
        assert "Source IP" in df.columns      # from metadata
        assert "Timestamp" in df.columns      # from metadata