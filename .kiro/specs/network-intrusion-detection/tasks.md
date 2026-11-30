# Implementation Plan: Intelligent Network Intrusion Detection and Security Analytics System (NIDS)

## Overview

This plan breaks the NIDS pipeline into incremental coding tasks ordered by dependency: project scaffolding → preprocessing → feature engineering → classification → rule-based detection → alert management → dashboard → orchestration. Each task builds directly on the previous ones, ending with a fully wired `main.py`. Property-based tests (using `hypothesis`) and unit tests are included as optional sub-tasks under each parent task.

---

## Tasks

- [x] 1. Project scaffolding and configuration
  - Create the directory structure: `src/preprocessing/`, `src/detection/`, `src/dashboard/`, `src/dashboard/pages/`, `tests/preprocessing/`, `tests/detection/`, `tests/dashboard/`, `data/raw/`, `data/processed/`, `models/`, `reports/`
  - Add `__init__.py` files to every `src/` and `tests/` sub-package
  - Write `src/config.py` with all named constants: `RAW_DATA_DIR`, `PROCESSED_DIR`, `MODELS_DIR`, `REPORTS_DIR`, `RANDOM_STATE`, `TEST_SIZE`, `IMBALANCE_THRESHOLD`, `MAX_FLOW_DURATION`, `HIGH_TRAFFIC_BYTES_PER_SEC`, `HIGH_PACKET_RATE`, `SYN_FLAG_THRESHOLD`, `SHORT_DURATION_THRESHOLD`, `SENSITIVE_PORTS`, `LABEL_COLUMN`, `METADATA_COLUMNS`, `RULE_ENGINE_COLUMNS`
  - Create `conftest.py` at project root with Hypothesis profile `settings.register_profile("ci", max_examples=100)` and `settings.load_profile("ci")`
  - _Requirements: 9.1, 10.1, 10.4_

- [x] 2. Implement `Preprocessor` (`src/preprocessing/preprocessor.py`)
  - [x] 2.1 Write `Preprocessor.load_data` method
    - Discover all `*.csv` files in `data/raw/` (non-recursively)
    - Load each with `pd.read_csv`, log `WARNING` and skip on per-file failures
    - Concatenate with outer-union columns; strip whitespace from all column names
    - Remove duplicate rows (keep first occurrence)
    - Replace `±inf` with `NaN`, then drop all NaN rows
    - Raise `FileNotFoundError` (with absolute path) if no CSVs found or all fail
    - Apply optional `sample` slicing
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7_

  - [x]* 2.2 Write property test for column-name whitespace stripping
    - **Property 2: Column name whitespace is always stripped**
    - **Validates: Requirements 1.2**

  - [x]* 2.3 Write property test for deduplication
    - **Property 3: Deduplication retains only first occurrence**
    - **Validates: Requirements 1.3**

  - [x]* 2.4 Write unit tests for `Preprocessor`
    - Empty `data/raw/` raises `FileNotFoundError`
    - File with leading/trailing whitespace column names is stripped
    - Duplicates removed, `inf` replaced and rows dropped
    - Per-file failure logs warning and continues; all-fail raises `FileNotFoundError`

- [x] 3. Implement `Feature_Engineer` (`src/preprocessing/feature_engineer.py`)
  - [x] 3.1 Write `Feature_Engineer.engineer_features` method
    - Separate `Label` column (case-insensitive strip match)
    - Extract metadata columns (`Source IP`, `Destination IP`, `Destination Port`, `Timestamp`) into a separate DataFrame; fill missing ones with `NaN` and log `WARNING`
    - Drop `object`/`category` columns from the ML feature set
    - Remove zero-variance numeric columns
    - Encode labels with `LabelEncoder`; persist to `models/label_encoder.joblib`
    - Raise `ValueError` if no ML feature columns remain
    - Raise `ValueError` if any non-finite value is detected in the feature matrix
    - Ensure `data/processed/` exists; write `X_processed.csv`, `y_processed.csv`, `metadata.csv` (no index)
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8_

  - [ ]* 3.2 Write property test for non-finite value elimination
    - **Property 1: Preprocessing eliminates all non-finite values**
    - **Validates: Requirements 1.4, 1.5, 2.7**

  - [ ]* 3.3 Write property test for metadata/label column exclusion
    - **Property 5: Feature matrix contains no metadata or label columns**
    - **Validates: Requirements 2.1, 2.2**

  - [ ]* 3.4 Write property test for zero-variance column removal
    - **Property 6: Zero-variance columns are never present in the feature matrix**
    - **Validates: Requirements 2.4**

  - [x]* 3.5 Write unit tests for `Feature_Engineer`
    - Zero-variance column is dropped
    - Missing metadata column fills with `NaN` and logs `WARNING`
    - Output CSVs exist and are non-empty after a successful run
    - No usable columns raises `ValueError` and no output files written

- [x] 4. Checkpoint — Preprocessing complete
  - All 29 preprocessing tests pass (9 Preprocessor + 20 Feature_Engineer).

- [x] 5. Implement `Classifier` (`src/detection/classifier.py`)
  - [x] 5.1 Write `Classifier.train_and_evaluate` method
    - Raise `FileNotFoundError` if processed CSVs are missing
    - Validate minimum sample count per class (≥ `ceil(1 / TEST_SIZE)` = 5 for default); raise `ValueError` listing offending classes if violated
    - Split 80/20 with `stratify=y`, `random_state=42`; preserve positional `test_indices`
    - Fit `StandardScaler` on `X_train` only; transform `X_train` and `X_test`; persist scaler to `models/scaler.joblib`
    - Apply `class_weight="balanced"` when minority class fraction < `IMBALANCE_THRESHOLD` (RF and DT only)
    - Train selected model (`random_forest` → `RandomForestClassifier`, `decision_tree` → `DecisionTreeClassifier`, `knn` → `KNeighborsClassifier`); raise `ValueError` for unsupported algorithm
    - Persist model to `models/{algorithm}_model.joblib` (overwrite if exists)
    - Evaluate on test set; compute accuracy, precision, recall, F1 (all macro)
    - Write `reports/{algorithm}/classification_report.txt` and `reports/{algorithm}/confusion_matrix.png`
    - Return `(y_pred, test_indices, metrics)`
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 3.10_

  - [ ]* 5.2 Write property test for scaler trained on train split only
    - **Property 7: Scaler is fit exclusively on training data**
    - **Validates: Requirements 3.4**

  - [ ]* 5.3 Write property test for prediction count matching test split size
    - **Property 8: ML prediction count matches test split size**
    - **Validates: Requirements 3.3**

  - [x]* 5.4 Write unit tests for `Classifier`
    - Unsupported algorithm raises `ValueError`
    - Class with fewer than 5 samples raises `ValueError` before any split
    - Class with exactly 5 samples passes validation
    - Returns 3-tuple where `len(y_pred) == len(test_indices)`
    - `raw_df.iloc[test_indices]` has same row count as `y_pred`
    - Missing processed CSV raises `FileNotFoundError`

- [x] 6. Implement `Rule_Engine` (`src/detection/rule_engine.py`)
  - [x] 6.1 Write `Rule_Engine.apply_rules` method
    - Raise `KeyError` listing all missing columns before evaluating any rule if required columns are absent
    - Apply five rules in fixed priority order using values from `src/config.py`:
      1. Anomalous Duration (`Flow Duration < 0` or `> MAX_FLOW_DURATION`)
      2. High Traffic Volume (`Flow Bytes/s > HIGH_TRAFFIC_BYTES_PER_SEC`)
      3. High Packet Rate (`Fwd Packets/s > HIGH_PACKET_RATE` or `Bwd Packets/s > HIGH_PACKET_RATE`)
      4. Potential SYN Scan (`SYN Flag Count > SYN_FLAG_THRESHOLD` AND `Flow Duration < SHORT_DURATION_THRESHOLD`)
      5. Sensitive Port Access (`Destination Port in SENSITIVE_PORTS`)
    - Unflagged flows receive `rule_alert = "Normal"`
    - Return a **new** DataFrame (original left unmodified) with `rule_alert` column added
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9_

  - [ ]* 6.2 Write property test for rule threshold application
    - **Property 9: Rule Engine thresholds are correctly applied to all flows**
    - **Validates: Requirements 4.2, 4.3, 4.4, 4.5, 4.6**

  - [ ]* 6.3 Write property test for non-mutation of input DataFrame
    - **Property 10: Rule Engine is non-mutating and returns a new DataFrame**
    - **Validates: Requirements 4.7**

  - [ ]* 6.4 Write property test for deterministic rule priority
    - **Property 11: Rule priority order is deterministic for multi-rule flows**
    - **Validates: Requirements 4.8**

  - [x]* 6.5 Write unit tests for `Rule_Engine`
    - Each of the five rules fires individually on a minimal synthetic DataFrame
    - A flow matching rules 2 and 4 gets rule 2's label (priority enforcement)
    - Missing required column raises `KeyError`

- [x] 7. Implement `Alert_Manager` (`src/detection/alert_manager.py`)
  - [x] 7.1 Write `Alert_Manager.generate_alerts` method
    - Raise `ValueError` if `len(y_pred) != len(df)` (alignment guard)
    - Create one alert record per flow where `rule_alert != "Normal"` OR ML prediction is not benign (case-insensitive)
    - Assign `detection_method`: `"Both"`, `"Rule"`, or `"ML"` per flow; deduplicate doubly-flagged flows to a single record
    - Assign `severity` per the mapping in `src/config.py` and design Severity Mapping table
    - Populate all alert fields: `timestamp` (ISO 8601 or `null`), `detected_at` (wall-clock ISO 8601), `source_ip`, `destination_ip`, `destination_port`, `attack_type`, `severity`, `detection_method`
    - Append records to `reports/alerts.csv` (create with headers if absent; header-only row if no alerts)
    - Write `reports/alert_summary.json` grouped by severity then attack_type (overwrite)
    - Raise `IOError` on filesystem write failure
    - Log `"No threats detected in this batch"` at INFO when no flows are flagged
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8_

  - [ ]* 7.2 Write property test for alert count equals flagged flows
    - **Property 12: Alert count is exactly the number of uniquely flagged flows**
    - **Validates: Requirements 5.1, 5.4**

  - [ ]* 7.3 Write property test for alert severity always valid
    - **Property 13: Alert severity is always one of three valid values**
    - **Validates: Requirements 5.2**

  - [ ]* 7.4 Write property test for append-only alert CSV
    - **Property 14: Alert CSV grows monotonically across pipeline runs**
    - **Validates: Requirements 5.5**

  - [x]* 7.5 Write unit tests for `Alert_Manager`
    - Non-flagged batch writes header-only CSV and logs INFO message
    - Both-flagged flow produces single record with `detection_method="Both"`
    - Write failure raises `IOError`
    - Mismatched `y_pred` / `df` lengths raise `ValueError`

- [x] 8. Checkpoint — Detection pipeline complete
  - All detection tests pass (33 Classifier + 47 Rule_Engine + 48 Alert_Manager = 128 detection tests).

- [x] 9. Implement Dashboard — shared app entry-point (`src/dashboard/app.py`)
  - [x] 9.1 Write `src/dashboard/app.py`
    - Configure `st.navigation` with three `st.Page` objects: Traffic Overview, Model Performance, Security Alerts
    - Render sidebar with `st.radio` for data-source selection (`"Use Preprocessed Data"` / `"Upload CSV File"`)
    - Pass data-source selection as shared state to page modules
    - _Requirements: 6.1, 10.1_

- [x] 10. Implement Dashboard — Traffic Overview page (`src/dashboard/pages/traffic_overview.py`)
  - [x] 10.1 Write `traffic_overview.py`
    - Load preprocessed files (`X_processed.csv`, `y_processed.csv`, `metadata.csv`) or handle uploaded CSV
    - Validate row-count alignment across the three preprocessed files; display `"Data files are misaligned. Please re-run the pipeline to regenerate consistent output."` on mismatch
    - Display `"Please select a data source from the sidebar to begin."` when no source is selected
    - Display missing-file error `"Preprocessed data not found. Please run the pipeline first."` if any file absent
    - Display `"Could not read the uploaded file. Please upload a valid CSV."` on malformed upload
    - Display `"Label column not found in the data."` when `Label` column is absent
    - Render four `st.metric` cards: total flows, distinct attack classes, benign count, non-benign count
    - Render Plotly bar chart `"Flow Count by Attack Class"`
    - Render Plotly line chart `"Traffic Volume Over Time"` (1-minute buckets) when `Timestamp` column present; silently omit otherwise
    - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7, 6.8, 6.9_

  - [x]* 10.2 Write unit tests for Traffic Overview utilities
    - Alignment check detects mismatched row counts
    - Missing label column surfaces correct error message
    - Missing preprocessed file surfaces correct error message

- [x] 11. Implement Dashboard — Model Performance page (`src/dashboard/pages/model_performance.py`)
  - [x] 11.1 Write `model_performance.py`
    - Discover `*_model.joblib` files in `models/`; show `"No trained models found. Please run the pipeline to train a model."` if none found
    - Render `st.selectbox` populated with discovered algorithm names
    - Parse `reports/{algorithm}/classification_report.txt`; display four `st.metric` cards (Accuracy, Precision macro, Recall macro, F1 macro)
    - Re-run prediction on test split to obtain confusion matrix values; render as Plotly annotated heatmap
    - Display per-class sortable data table (class, precision, recall, f1-score) parsed from the report
    - Show `"Classification report not found. Please re-run the pipeline to regenerate evaluation results."` if report missing
    - Show `"Model file not found. Please train the model first."` if `.joblib` absent
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6_

  - [x]* 11.2 Write unit tests for Model Performance utilities
    - No model files shows correct informational message
    - Missing classification report shows correct error message
    - Missing model file shows correct error message

- [x] 12. Implement Dashboard — Security Alerts page (`src/dashboard/pages/alerts.py`)
  - [x] 12.1 Write `alerts.py`
    - Load `reports/alerts.csv`; show `"No alerts found. Run the detection pipeline first."` if file absent or header-only
    - Render `st.dataframe` with all alert columns
    - Render two `st.multiselect` widgets (severity, attack_type) with all distinct values pre-selected
    - Render Plotly pie chart `"Alert Distribution by Severity"` and Plotly bar chart `"Alert Count by Attack Type"`
    - Filter table and charts reactively when multiselect values change
    - Show `"No alerts match the selected filters."` when no records remain after filtering
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7_

  - [ ]* 12.2 Write property test for dashboard alert filter correctness
    - **Property 15: Dashboard alert filter returns only matching records**
    - **Validates: Requirements 8.5**

  - [ ]* 12.3 Write unit tests for Alerts page utilities
    - Absent or header-only CSV shows correct informational message
    - No records after filtering shows correct message
    - Misaligned data files surface alignment error message

- [x] 13. Checkpoint — Dashboard complete
  - Ensure all dashboard tests pass, ask the user if questions arise.

- [x] 14. Implement `main.py` — pipeline orchestration
  - [x] 14.1 Write `main.py`
    - Add `argparse` setup: `--algorithm` (choices: `random_forest`, `decision_tree`, `knn`; default `random_forest`) and `--sample` (positive integer; reject values < 1 with exit code 2)
    - Configure root logger at `INFO` with format `"%(asctime)s [%(levelname)s] %(name)s: %(message)s"`
    - Call pipeline steps in fixed order: (1) `Preprocessor.load_data`, (2) `Feature_Engineer.engineer_features`, (3) `Classifier.train_and_evaluate`, (4) slice `raw_df.iloc[test_indices].reset_index(drop=True)` → `test_df`, (5) `Rule_Engine.apply_rules(test_df)`, (6) `Alert_Manager.generate_alerts`
    - Log `[START]` and `[DONE]` (with elapsed time) around each step
    - Catch all exceptions from each step, log at ERROR, exit with code 1
    - Load `label_encoder.joblib` from `models/` and pass it to `Alert_Manager`
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 10.3_

  - [x]* 14.2 Write integration smoke test (`tests/test_pipeline_integration.py`)
    - Run `main.py --algorithm random_forest --sample 1000` against synthetic CIC-IDS2017-shaped data
    - Assert exit code 0
    - Assert all expected output files exist and are non-empty
    - Assert `reports/alerts.csv` is a valid CSV with the correct column headers

- [x] 15. Write `README.md` at project root
  - [x] 15.1 Create `README.md`
    - Document prerequisites and `pip install -r requirements.txt` setup
    - Document how to download and place the CIC-IDS2017 dataset in `data/raw/`
    - Document `main.py` usage with all supported `--algorithm` and `--sample` arguments
    - Document `streamlit run src/dashboard/app.py` launch instructions
    - _Requirements: 10.5_

- [ ] 16. Final checkpoint — Ensure all tests pass
  - Run the full test suite (`pytest tests/`). Ensure all tests pass, ask the user if questions arise.

---

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP; all core implementation tasks must be completed for a fully functional pipeline.
- Each task references specific requirements for traceability.
- Checkpoints (tasks 4, 8, 13, 16) are lightweight verification gates, not new features.
- Property tests use `hypothesis` with `settings.load_profile("ci")` (100 examples); unit tests use `pytest`.
- The scaler must **never** be fit on `X_test` or the full dataset — this invariant is enforced by Property 7.
- `main.py` contains **no** algorithmic logic — only imports, `argparse`, logging setup, and sequential module calls (Requirement 10.3).
- All configurable constants live in `src/config.py` (Requirement 10.4); no inline literals in module code.

---

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["2.1"] },
    { "id": 1, "tasks": ["2.2", "2.3", "2.4", "3.1"] },
    { "id": 2, "tasks": ["3.2", "3.3", "3.4", "3.5", "5.1"] },
    { "id": 3, "tasks": ["5.2", "5.3", "5.4", "6.1"] },
    { "id": 4, "tasks": ["6.2", "6.3", "6.4", "6.5", "7.1"] },
    { "id": 5, "tasks": ["7.2", "7.3", "7.4", "7.5", "9.1"] },
    { "id": 6, "tasks": ["10.1", "11.1", "12.1"] },
    { "id": 7, "tasks": ["10.2", "11.2", "12.2", "12.3", "14.1"] },
    { "id": 8, "tasks": ["14.2", "15.1"] }
  ]
}
```
