# Design Document: Intelligent Network Intrusion Detection and Security Analytics System (NIDS)

## Overview

The NIDS is a Python-based, modular pipeline that ingests the CIC-IDS2017 network traffic dataset, preprocesses and engineers features, classifies flows via machine learning (Random Forest, Decision Tree, KNN) and a rule-based engine, generates structured security alerts, and presents results through an interactive Streamlit dashboard.

The system is designed as a college engineering mini-project: each concern is isolated in its own module, a single `main.py` orchestrates the full pipeline end-to-end, and every configurable value lives in `src/config.py`. No live network capture is involved; the system operates exclusively on the pre-recorded CIC-IDS2017 CSV files.

### Key Design Goals

- **Correctness over cleverness** — explicit, readable code with documented contracts at every boundary.
- **Leakage-free ML** — the `StandardScaler` is fit only on `X_train`; no test data influences preprocessing.
- **Separation of concerns** — preprocessing, detection, alerting, and visualization are independent; only `main.py` wires them together.
- **Reproducibility** — all randomness is seeded (`random_state=42`); models and encoders are persisted via `joblib`.

### Research Findings

The CIC-IDS2017 dataset ([Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html)) contains approximately 2.8 million flow records across 79 CSV columns: 78 numerical features plus a `Label` column. Known dataset quirks that directly shape the design:

- Several columns (`Bwd PSH Flags`, `Bwd URG Flags`, and all six `*Bulk*` features) are constant across all rows — their variance is zero, so the Feature_Engineer's zero-variance filter eliminates them automatically.
- `Flow Bytes/s` and `Flow Packets/s` contain ±`inf` values — the Preprocessor must replace infinities with `NaN` before the drop-NaN step.
- The dataset is severely class-imbalanced (benign traffic dominates); the `class_weight="balanced"` mechanism in Requirement 3.10 compensates for this.
- Attack categories include: BENIGN, DoS Hulk, PortScan, DDoS, DoS GoldenEye, FTP-Patator, SSH-Patator, DoS Slowloris, DoS Slowhttptest, Bot, Web Attack – Brute Force, Web Attack – XSS, Infiltration, Web Attack – Sql Injection, Heartbleed.

The Streamlit dashboard uses `st.Page` / `st.navigation` (available since Streamlit 1.31) for structured multipage navigation, providing full control over page ordering and shared sidebar state.

---

## Architecture

The system follows a **linear pipeline architecture** with a shared filesystem as the communication medium between stages. Each stage reads well-defined input files and writes well-defined output files; no in-memory coupling exists between stages except when they are called sequentially within a single `main.py` invocation.

```mermaid
flowchart TD
    A["data/raw/*.csv"] -->|load & concat| B[Preprocessor]
    B -->|clean DataFrame| C[Feature_Engineer]
    C -->|X_processed.csv\ny_processed.csv\nmetadata.csv| D[Classifier]
    D -->|"y_pred, test_indices\nscaler.joblib\n*_model.joblib\nreports/*/"| E[main.py]
    C -->|"cleaned DataFrame\n(in-memory)"| E
    E -->|"test-set rows\n(iloc[test_indices])"| F[Rule_Engine]
    F -->|rule_alert column| G[Alert_Manager]
    E -->|"y_pred + test_indices\n→ aligned predictions"| G
    G -->|alerts.csv\nalert_summary.json| H[Dashboard]
    D -->|model files| H
```

### Module Boundaries

| Module | Input | Output |
|---|---|---|
| `Preprocessor` | `data/raw/*.csv` | cleaned `pd.DataFrame` (in-memory) |
| `Feature_Engineer` | cleaned `pd.DataFrame` | `data/processed/X_processed.csv`, `y_processed.csv`, `metadata.csv`, `models/label_encoder.joblib` |
| `Classifier` | processed CSVs | `(y_pred, test_indices, metrics)` in-memory; `models/{algo}_model.joblib`, `models/scaler.joblib`, `reports/{algo}/` on disk |
| `Rule_Engine` | test-set `pd.DataFrame` (rows at `test_indices`) | same DataFrame + `rule_alert` column (new DataFrame, original rows unchanged) |
| `Alert_Manager` | test-set flow DataFrame with `rule_alert`, `y_pred` aligned to `test_indices`, fitted `LabelEncoder` | `reports/alerts.csv`, `reports/alert_summary.json` |
| `Dashboard` | all above output files | Streamlit web UI |

### Data Flow Within `main.py`

The critical invariant is that **every ML prediction `y_pred[i]` corresponds to the original flow record at `raw_df.iloc[test_indices[i]]`**. `main.py` is responsible for slicing the raw DataFrame to the test-set rows using `test_indices` before passing it to the Rule_Engine, ensuring rule alerts and ML predictions are evaluated on exactly the same set of flows in the same row order.

```mermaid
sequenceDiagram
    participant M as main.py
    participant P as Preprocessor
    participant FE as Feature_Engineer
    participant CL as Classifier
    participant RE as Rule_Engine
    participant AM as Alert_Manager

    M->>P: load_data(sample=N)
    P-->>M: raw_df
    M->>FE: engineer_features(raw_df)
    FE-->>M: X, y, metadata (also writes CSVs)
    M->>CL: train_and_evaluate(algorithm)
    CL-->>M: y_pred, test_indices, metrics (also writes models/reports)
    Note over M: test_df = raw_df.iloc[test_indices].reset_index(drop=True)
    M->>RE: apply_rules(test_df)
    RE-->>M: test_df_with_rule_alert
    M->>AM: generate_alerts(test_df_with_rule_alert, y_pred, label_encoder)
    AM-->>M: (writes alerts.csv, alert_summary.json)
```

---

## Components and Interfaces

### `src/preprocessing/preprocessor.py` — `Preprocessor`

```python
class Preprocessor:
    def load_data(self, sample: int | None = None) -> pd.DataFrame:
        """
        Discovers all *.csv files in data/raw/, loads and concatenates them.
        Strips column-name whitespace, removes duplicates, replaces ±inf with
        NaN, drops NaN rows. Returns a single cleaned DataFrame.

        Parameters:
            sample: If provided, returns only the first `sample` rows.
        Returns:
            pd.DataFrame — cleaned, concatenated flow records.
        Raises:
            FileNotFoundError: if data/raw/ contains no CSVs or all fail.
        """
```

### `src/preprocessing/feature_engineer.py` — `Feature_Engineer`

```python
class Feature_Engineer:
    def engineer_features(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        """
        Separates label + metadata, drops object/category/zero-variance cols,
        encodes labels, persists encoder, writes processed CSVs.

        Parameters:
            df: cleaned DataFrame from Preprocessor.
        Returns:
            (X, y, metadata) — feature matrix, encoded label array, metadata DF.
        Raises:
            ValueError: if no usable numeric columns remain, or if non-finite
                        values persist after preprocessing.
        """
```

### `src/detection/classifier.py` — `Classifier`

```python
class Classifier:
    def train_and_evaluate(
        self, algorithm: str
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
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
            algorithm: one of "random_forest", "decision_tree", "knn".
        Returns:
            (y_pred, test_indices, metrics) — predictions on the test split
            as integer class codes; integer positional indices of the test
            rows in the original processed DataFrame (same length as y_pred,
            in the order produced by train_test_split); dict of accuracy/
            precision/recall/f1 (all macro-averaged).
        Raises:
            FileNotFoundError: if processed CSVs are absent.
            ValueError: if algorithm is unsupported or any class has fewer
                        than ceil(1 / TEST_SIZE) samples.

        Note: This method is strictly for test-set evaluation. Full-dataset
        inference (e.g., scoring all flows for deployment) is a separate
        concern and must NOT be added to this method.
        """
```

### `src/detection/rule_engine.py` — `Rule_Engine`

```python
class Rule_Engine:
    def apply_rules(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies five threshold/signature rules in fixed priority order.
        Returns a NEW DataFrame identical to input plus a `rule_alert` column.

        The input DataFrame must contain only the test-set flow records
        (i.e., raw_df.iloc[test_indices]) so that rule alerts are evaluated
        on the same flows as the ML predictions.

        Parameters:
            df: Test-set DataFrame (rows from raw_df at test_indices) containing
                the required CIC-IDS2017 feature columns.
        Returns:
            pd.DataFrame — copy of df with `rule_alert` column added.
        Raises:
            KeyError: if any required feature column is absent.
        """
```

### `src/detection/alert_manager.py` — `Alert_Manager`

```python
class Alert_Manager:
    def generate_alerts(
        self,
        df: pd.DataFrame,
        y_pred: np.ndarray,
        label_encoder: LabelEncoder,
    ) -> pd.DataFrame:
        """
        Creates alert records for flagged flows, assigns severity, sets
        detection_method, appends to reports/alerts.csv, writes summary JSON.

        Alignment contract: df must be the test-set DataFrame produced by
        Rule_Engine.apply_rules (i.e., raw_df.iloc[test_indices] with a
        rule_alert column added). y_pred must be the prediction array returned
        by Classifier.train_and_evaluate — both sequences must have the same
        length and share the same positional ordering so that y_pred[i]
        corresponds to df.iloc[i].

        Parameters:
            df:            Test-set DataFrame with rule_alert column (from
                           Rule_Engine.apply_rules on raw_df.iloc[test_indices]).
            y_pred:        ML predictions as integer class codes, aligned
                           positionally with the rows of df.
            label_encoder: fitted LabelEncoder to decode y_pred to class names.
        Returns:
            pd.DataFrame — the alert records created during this call.
        Raises:
            ValueError:  if len(y_pred) != len(df) (misalignment guard).
            IOError:     if writing to alerts.csv or alert_summary.json fails.
        """
```

### `src/dashboard/app.py` — Dashboard entry-point

The dashboard is launched via `streamlit run src/dashboard/app.py`. It uses `st.navigation` with three `st.Page` objects:

| Page | File | View |
|---|---|---|
| Traffic Overview | `src/dashboard/pages/traffic_overview.py` | metrics, bar chart, timeline |
| Model Performance | `src/dashboard/pages/model_performance.py` | metrics, heatmap, per-class table |
| Security Alerts | `src/dashboard/pages/alerts.py` | alert table, filters, pie + bar charts |

The sidebar (rendered in `app.py`, common across all pages) holds the data-source selector (`st.radio`) and the page navigation widget.

---

## Data Models

### Filesystem Layout (all paths relative to project root)

```
data/
  raw/                         # source CSV files (user-provided)
  processed/
    X_processed.csv            # float feature matrix, no index, no Label/metadata
    y_processed.csv            # integer-encoded label array, single column
    metadata.csv               # source_ip, destination_ip, destination_port, timestamp

models/
  label_encoder.joblib         # fitted sklearn LabelEncoder
  scaler.joblib                # fitted sklearn StandardScaler (train-set only)
  random_forest_model.joblib   # trained RandomForestClassifier
  decision_tree_model.joblib   # trained DecisionTreeClassifier
  knn_model.joblib             # trained KNeighborsClassifier

reports/
  alerts.csv                   # append-only alert log
  alert_summary.json           # severity × attack_type counts (overwritten each run)
  random_forest/
    classification_report.txt
    confusion_matrix.png
  decision_tree/
    classification_report.txt
    confusion_matrix.png
  knn/
    classification_report.txt
    confusion_matrix.png
```

### Alert Record Schema (`reports/alerts.csv`)

| Field | Type | Description |
|---|---|---|
| `timestamp` | ISO 8601 string or null | Original network-flow timestamp from `metadata.csv` |
| `detected_at` | ISO 8601 string | Wall-clock time when alert was created |
| `source_ip` | string or null | Source IP from metadata |
| `destination_ip` | string or null | Destination IP from metadata |
| `destination_port` | int or null | Destination port from metadata |
| `attack_type` | string | ML-predicted class name or rule label |
| `severity` | "High" \| "Medium" \| "Low" | Derived by Alert_Manager severity rules |
| `detection_method` | "ML" \| "Rule" \| "Both" | Which detection layer flagged the flow |

### Severity Mapping

| Condition | Severity |
|---|---|
| `attack_type` in {DDoS, DoS Slowloris, DoS Slowhttptest, DoS Hulk, DoS GoldenEye} OR `rule_alert` == "Potential SYN Scan" | High |
| `attack_type` contains "PortScan" or "Brute Force" OR `rule_alert` == "High Packet Rate" | Medium |
| All other flagged flows | Low |

### `src/config.py` — Configuration Constants

```python
# Paths
RAW_DATA_DIR          = "data/raw"
PROCESSED_DIR         = "data/processed"
MODELS_DIR            = "models"
REPORTS_DIR           = "reports"

# ML
RANDOM_STATE          = 42
TEST_SIZE             = 0.2
IMBALANCE_THRESHOLD   = 0.10   # minority class fraction below which class_weight="balanced"

# Rule thresholds (see Requirement 4 for calibration notes)
MAX_FLOW_DURATION          = 120_000_000    # microseconds
HIGH_TRAFFIC_BYTES_PER_SEC = 1_000_000      # bytes/s
HIGH_PACKET_RATE           = 10_000         # packets/s
SYN_FLAG_THRESHOLD         = 5
SHORT_DURATION_THRESHOLD   = 500_000        # microseconds
SENSITIVE_PORTS            = [22, 23, 445, 3389]

# CIC-IDS2017 column name constants (post-strip)
LABEL_COLUMN         = "Label"
METADATA_COLUMNS     = ["Source IP", "Destination IP", "Destination Port", "Timestamp"]
RULE_ENGINE_COLUMNS  = [
    "Flow Duration", "Flow Bytes/s",
    "Fwd Packets/s", "Bwd Packets/s",
    "SYN Flag Count", "Destination Port",
]
```

### CIC-IDS2017 Feature Space

The raw dataset has **78 numerical features** covering:
- **Flow-level timing**: `Flow Duration`, `Flow IAT Mean/Std/Max/Min`, `Fwd/Bwd IAT *`
- **Packet length statistics**: `Total Length of Fwd/Bwd Packets`, `Packet Length Mean/Std/Max/Min/Variance`
- **Packet counts**: `Total Fwd/Bwd Packets`, `Fwd/Bwd Packets/s`
- **Byte rates**: `Flow Bytes/s`, `Fwd/Bwd Header Length`
- **TCP flags**: `FIN/SYN/RST/PSH/ACK/URG/CWE/ECE Flag Count`
- **Window sizes**: `Init_Win_bytes_forward/backward`, `act_data_pkt_fwd`
- **Bulk metrics** (zero-variance in CIC-IDS2017, automatically dropped): `Avg Fwd/Bwd Segment Size`, `*Bulk*` columns
- **Subflow and active/idle stats**: `Subflow Fwd/Bwd *`, `Active/Idle Mean/Std/Max/Min`

After applying the zero-variance filter, the practical ML feature count is typically **~70 features**.

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Preprocessing eliminates all non-finite values

*For any* valid set of CIC-IDS2017 CSV files processed by the Preprocessor and Feature_Engineer, every cell in the resulting ML feature matrix (`X`) SHALL be a finite floating-point number — no `NaN`, `inf`, or `-inf` value SHALL appear after infinite-value replacement, NaN row-dropping, and zero-variance column removal have been applied.

**Validates: Requirements 1.4, 1.5, 2.7**

---

### Property 2: Column name whitespace is always stripped

*For any* CSV file whose columns have leading or trailing whitespace in their names, the DataFrame produced by the Preprocessor SHALL have no column name with leading or trailing whitespace — this invariant holds regardless of how much whitespace surrounds the original names.

**Validates: Requirements 1.2**

---

### Property 3: Deduplication retains only first occurrence

*For any* DataFrame containing duplicate rows, after deduplication the output SHALL contain no duplicate rows, and every row in the output SHALL have been present in the input with its first-occurrence position preserved.

**Validates: Requirements 1.3**

---

### Property 4: Label encoder round-trip preserves class identity

*For any* list of class-name strings encoded by the fitted `LabelEncoder`, applying `inverse_transform` to the encoded integer array SHALL return the original string values exactly — the encode-then-decode round trip is the identity function on the set of class names.

**Validates: Requirements 2.5**

---

### Property 5: Feature matrix contains no metadata or label columns

*For any* input DataFrame containing both the `Label` column and any subset of the four metadata columns (`Source IP`, `Destination IP`, `Destination Port`, `Timestamp`), the ML feature matrix `X` produced by Feature_Engineer SHALL contain none of those columns — they are fully separated before the feature matrix is constructed.

**Validates: Requirements 2.1, 2.2**

---

### Property 6: Zero-variance columns are never present in the feature matrix

*For any* input DataFrame in which one or more numeric columns are constant across all rows (variance = 0), those columns SHALL NOT appear in the output feature matrix `X` produced by Feature_Engineer.

**Validates: Requirements 2.4**

---

### Property 7: Scaler is fit exclusively on training data

*For any* dataset split 80/20 by `train_test_split`, the mean vector stored in the fitted `StandardScaler` SHALL equal `np.mean(X_train, axis=0)` — never `np.mean(X_full, axis=0)` — confirming that no test-set rows influenced the scaler fit.

**Validates: Requirements 3.4**

---

### Property 8: ML prediction count matches test split size

*For any* dataset of size N with sufficient samples per class, the prediction array returned by `Classifier.train_and_evaluate` SHALL have length equal to the 20% test split of N — i.e., `len(y_pred) == len(X_test)` where `X_test` is the split produced by `train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)`. Additionally, `len(test_indices)` SHALL equal `len(y_pred)`, and every value in `test_indices` SHALL be a valid positional index into the original processed DataFrame (i.e., `0 ≤ test_indices[i] < N`).

**Validates: Requirements 3.3**

---

### Property 9: Rule Engine thresholds are correctly applied to all flows

*For any* DataFrame row whose feature value crosses a rule's threshold (e.g., `Flow Duration > MAX_FLOW_DURATION`, or `Flow Bytes/s > HIGH_TRAFFIC_BYTES_PER_SEC`), the `rule_alert` column in the output SHALL reflect that rule having fired; and conversely, for any row where no threshold is crossed and no sensitive port is matched, `rule_alert` SHALL equal `"Normal"`.

**Validates: Requirements 4.2, 4.3, 4.4, 4.5, 4.6**

---

### Property 10: Rule Engine is non-mutating and returns a new DataFrame

*For any* input DataFrame passed to `Rule_Engine.apply_rules`, the original DataFrame SHALL be unchanged after the call — the returned object is a new DataFrame that is identical to the input except for the addition of the `rule_alert` column.

**Validates: Requirements 4.7**

---

### Property 11: Rule priority order is deterministic for multi-rule flows

*For any* flow that simultaneously satisfies more than one rule condition, the `rule_alert` value SHALL always match the highest-priority applicable rule in the fixed order (Anomalous Duration → High Traffic Volume → High Packet Rate → Potential SYN Scan → Sensitive Port Access), regardless of the specific combination of rules matched.

**Validates: Requirements 4.8**

---

### Property 12: Alert count is exactly the number of uniquely flagged flows

*For any* batch of flows where F flows are flagged (by Rule_Engine, Classifier, or both), `Alert_Manager.generate_alerts` SHALL produce exactly F alert records — no flow produces more than one alert and no flagged flow is silently omitted. For flows flagged by both methods, `detection_method` SHALL be `"Both"` and only one record is created.

**Validates: Requirements 5.1, 5.4**

---

### Property 13: Alert severity is always one of three valid values

*For any* flagged flow with any combination of `attack_type` and `rule_alert` values, the `severity` field in the generated alert SHALL always be exactly one of `"High"`, `"Medium"`, or `"Low"` — the assignment is exhaustive (no flow can produce a null or unknown severity) and deterministic (the same input pair always produces the same severity).

**Validates: Requirements 5.2**

---

### Property 14: Alert CSV grows monotonically across pipeline runs

*For any* sequence of pipeline runs producing A₁, A₂, … Aₙ alert records respectively, the total data-row count in `reports/alerts.csv` after all runs SHALL equal A₁ + A₂ + … + Aₙ — each run appends its records without overwriting or deleting any prior records.

**Validates: Requirements 5.5**

---

### Property 15: Dashboard alert filter returns only matching records

*For any* alert DataFrame filtered by a selected set of severity values S and attack type values T, every row in the filtered result SHALL have `severity ∈ S` AND `attack_type ∈ T` — no row outside the selected values is ever shown, and no matching row is omitted.

**Validates: Requirements 8.5**

---

## Error Handling

### Error Classification

| Error Type | Trigger | Response |
|---|---|---|
| `FileNotFoundError` | No CSVs in `data/raw/`, or all files fail to load, or processed CSVs absent when Classifier runs | Raised with absolute path in message; `main.py` catches, logs at ERROR, exits with code 1 |
| `ValueError` | Unsupported algorithm name; any class has fewer than `ceil(1 / TEST_SIZE)` samples (default: 5) making stratified split impossible; no usable feature columns; non-finite values in output; `len(y_pred) != len(df)` alignment mismatch in Alert_Manager | Raised with descriptive message; same catch-and-exit path in `main.py` |
| `KeyError` | Required Rule_Engine column missing from input DataFrame | Raised listing all missing column names; `main.py` catches and exits with code 1 |
| `IOError` | Alert CSV or JSON write failure | Raised with failing file path; `main.py` catches and exits with code 1 |
| Parse warning | Individual CSV file fails to load | Logged at `WARNING` level; file is skipped; pipeline continues if other files succeed |

### Logging Strategy

All modules use Python's `logging` module with module-level loggers (`logging.getLogger(__name__)`). `main.py` configures the root logger at `INFO` level with a format that includes timestamp, level, and module name:

```python
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
```

`main.py` wraps each pipeline step:

```python
logging.info(f"[START] {step_name}")
start = time.time()
try:
    step_function(...)
    logging.info(f"[DONE] {step_name} ({time.time() - start:.2f}s)")
except Exception as e:
    logging.error(f"{type(e).__name__}: {e}")
    sys.exit(1)
```

### Dashboard Error Handling

The Dashboard uses `st.error()` for user-facing error messages and never raises exceptions to the Streamlit runtime. All file I/O in the dashboard is wrapped in `try/except` blocks that display the appropriate message from the requirements and return early (no partial chart rendering).

---

## Testing Strategy

### Dual-Layer Approach

The testing strategy combines **unit/example-based tests** (for concrete behaviours, edge cases, and error conditions) with **property-based tests** (for universal invariants across generated inputs). The two approaches are complementary: unit tests pin down known-good examples; property tests find unexpected edge cases through randomisation.

**Property-based testing library**: [`hypothesis`](https://hypothesis.readthedocs.io/) (Python), configured with `settings(max_examples=100)` per property test.

### Unit Tests

Located in `tests/` mirroring the `src/` structure:

```
tests/
  preprocessing/
    test_preprocessor.py
    test_feature_engineer.py
  detection/
    test_classifier.py
    test_rule_engine.py
    test_alert_manager.py
  dashboard/
    test_dashboard_utils.py
```

Key example-based tests:
- Preprocessor: empty `data/raw/` raises `FileNotFoundError`; a file with leading-whitespace column names is stripped; duplicates are removed; inf values become NaN then rows are dropped.
- Feature_Engineer: zero-variance column is dropped; missing metadata column fills with NaN; output CSVs exist after a successful run.
- Classifier: unsupported algorithm name raises `ValueError`; a class with fewer than 5 samples (for `TEST_SIZE=0.2`) raises `ValueError` before splitting; a class with exactly 5 samples passes validation; `train_and_evaluate` returns a 3-tuple `(y_pred, test_indices, metrics)` where `len(y_pred) == len(test_indices)`; scaler is not fit on test data (verify by checking scaler mean against train-set mean only); `raw_df.iloc[test_indices]` has the same number of rows as `y_pred`.
- Rule_Engine: each of the five rules fires individually on a minimal synthetic DataFrame; a flow matching rules 2 and 4 gets rule 2's label; missing column raises `KeyError`.
- Alert_Manager: a non-flagged batch writes header-only CSV; both-flagged flow produces single alert with `detection_method="Both"`; write failure raises `IOError`; passing `y_pred` and `df` with mismatched lengths raises `ValueError`.
- Dashboard: misaligned file row counts display the alignment error message; missing `Label` column shows the label-not-found message.

### Property-Based Tests

Each property test is tagged with a comment in the format:
`# Feature: network-intrusion-detection, Property N: <property_text>`

**Property 1** — `test_preprocessing_eliminates_non_finite_values`
Generate random DataFrames with numeric columns containing `inf`, `-inf`, `NaN`, and valid floats scattered throughout. After running through the Preprocessor + Feature_Engineer pipeline, assert every value in `X` is a finite float. (`hypothesis.strategies.floats` with `allow_nan=True, allow_infinity=True`)

**Property 2** — `test_column_name_whitespace_stripped`
Generate column names with random amounts of leading/trailing whitespace (spaces, tabs). Load a synthetic DataFrame through the Preprocessor. Assert no column name in the output has leading or trailing whitespace.

**Property 3** — `test_deduplication_retains_first_occurrence`
Generate DataFrames with randomly repeated rows. After deduplication, assert the output contains no duplicate rows and every row appears in the original with its first-occurrence index.

**Property 4** — `test_label_encoder_round_trip`
Generate random lists of class-name strings. Fit a `LabelEncoder`, encode the list, then decode with `inverse_transform`. Assert the decoded values exactly equal the original strings for any input list.

**Property 5** — `test_feature_matrix_excludes_metadata_and_label`
Generate DataFrames containing `Label` and all four metadata columns alongside numeric feature columns. Run through `Feature_Engineer`. Assert `X` contains none of the five excluded column names.

**Property 6** — `test_zero_variance_columns_removed`
Generate DataFrames in which a random subset of numeric columns are constant (all values identical). Run through `Feature_Engineer`. Assert none of the constant columns appear in the output `X`.

**Property 7** — `test_scaler_fit_on_train_only`
Generate random float arrays of varying sizes. Split 80/20 with `random_state=42`. Fit a `StandardScaler` on the train split only. Assert `scaler.mean_` equals `np.mean(X_train, axis=0)` and does NOT equal `np.mean(X_full, axis=0)` (unless they coincidentally match, which the generator makes statistically improbable).

**Property 8** — `test_prediction_count_matches_test_split`
Generate datasets of varying sizes N (with at least 5 samples per class to satisfy the `ceil(1 / TEST_SIZE)` threshold). Run the Classifier. Assert `len(y_pred) == len(X_test)` and `len(test_indices) == len(y_pred)`, where `X_test` is the 20% split produced by `train_test_split`. Also assert every value in `test_indices` is a valid positional index into the original processed DataFrame.

**Property 9** — `test_rule_thresholds_applied_correctly`
Generate DataFrames where feature values are drawn from both above and below each of the five rule thresholds. Call `apply_rules`. Assert that flows above each threshold have the corresponding `rule_alert` label (subject to priority) and flows below all thresholds have `"Normal"`.

**Property 10** — `test_rule_engine_non_mutating`
Generate random DataFrames with the six required rule columns. Take a deep copy before calling `apply_rules`. After the call, assert the original DataFrame is byte-for-byte identical to the pre-call copy.

**Property 11** — `test_rule_priority_deterministic`
Generate flows that simultaneously satisfy multiple rule conditions. Assert the `rule_alert` value always equals the highest-priority applicable rule's label, for every possible combination of simultaneously satisfied rules.

**Property 12** — `test_alert_count_equals_flagged_flows`
Generate random `(y_pred, rule_alert)` arrays of varying length. Count flagged flows manually. Run `generate_alerts`. Assert the returned DataFrame row count equals the manual count, with doubly-flagged flows producing exactly one record.

**Property 13** — `test_alert_severity_is_always_valid`
Generate random `(attack_type, rule_alert)` string pairs covering known attack names, made-up names, and empty strings. Run through the Alert_Manager severity logic. Assert the result is always one of `{"High", "Medium", "Low"}` — never `None`, empty string, or any other value.

**Property 14** — `test_alert_csv_append_only`
Make a sequence of K calls to `generate_alerts` with batches of known sizes B₁, B₂, … Bₖ. After each call, read the CSV and assert the data-row count equals B₁ + B₂ + … + Bᵢ (cumulative sum). Assert no prior row is modified or deleted.

**Property 15** — `test_dashboard_filter_returns_matching_rows_only`
Generate random alert DataFrames with varying `severity` and `attack_type` distributions. Apply the dashboard filter logic with random subsets of severity and attack_type values. Assert every row in the result has `severity ∈ selected_severities` AND `attack_type ∈ selected_attack_types`, and no matching row is omitted.

### Integration Test

A single end-to-end smoke test (`tests/test_pipeline_integration.py`) runs `main.py --algorithm random_forest --sample 1000` against a small sample of real or synthetic CIC-IDS2017-shaped data and asserts:
- Exit code 0
- All expected output files exist and are non-empty
- `reports/alerts.csv` is a valid CSV with the correct column headers

### Test Configuration

```python
# conftest.py / pytest.ini
[tool:pytest]
testpaths = tests
addopts = --tb=short -q

# Hypothesis settings in each test file
from hypothesis import settings
settings.register_profile("ci", max_examples=100)
settings.load_profile("ci")
```
