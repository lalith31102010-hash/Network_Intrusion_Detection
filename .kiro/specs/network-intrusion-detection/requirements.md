# Requirements Document

## Introduction

This document defines the requirements for an Intelligent Network Intrusion Detection and Security Analytics System (NIDS). The system processes the CIC-IDS2017 dataset, applies preprocessing and feature engineering, performs traffic classification using both rule-based and machine learning techniques, and displays security insights through an interactive Streamlit dashboard. The project is designed to be modular and beginner-friendly, suitable as a college engineering mini project.

---

## Glossary

- **NIDS**: Network Intrusion Detection System — the overall system described in this document.
- **CIC-IDS2017**: A publicly available benchmark dataset of network traffic with labeled attack and benign flows, produced by the Canadian Institute for Cybersecurity.
- **Flow**: A single network traffic record (row) in the dataset, characterized by features such as packet lengths, flow duration, and protocol flags.
- **Preprocessor**: The module responsible for loading raw CSV data, cleaning it, encoding labels, scaling features, and saving processed outputs.
- **Feature_Engineer**: The sub-module of Preprocessor responsible for selecting and transforming raw features into model-ready form.
- **Classifier**: The machine learning module that trains, evaluates, and persists traffic classification models.
- **Rule_Engine**: The rule-based detection module that applies threshold-based or signature-based rules to flag suspicious flows.
- **Alert_Manager**: The module that generates, prioritizes, and stores security alerts.
- **Dashboard**: The Streamlit web application that visualizes traffic data, model results, and security alerts.
- **Attack Class**: A labeled category of malicious traffic (e.g., DoS, DDoS, PortScan, Brute Force, Web Attack, Infiltration, Botnet, Benign).
- **Model**: A trained Scikit-learn classifier persisted to disk via joblib.
- **Report**: A summary document (CSV or JSON) capturing evaluation metrics and alert statistics saved to the `reports/` directory.
- **Metadata**: The per-flow identity columns (`source_ip`, `destination_ip`, `destination_port`, `timestamp`) preserved separately from the ML feature set and used by the Alert_Manager and Dashboard.
- **detected_at**: The wall-clock datetime recorded at the moment an alert is created by the Alert_Manager, distinct from `timestamp` which carries the original network-flow timestamp from the dataset.

---

## Requirements

### Requirement 1: Data Ingestion and Validation

**User Story:** As a student developer, I want to load the CIC-IDS2017 dataset from the `data/raw/` directory, so that the system has a consistent, validated source of network traffic data to process.

#### Acceptance Criteria

1. WHEN the Preprocessor is invoked, THE Preprocessor SHALL discover all files with a `.csv` extension in the `data/raw/` directory (non-recursively), load each one into a DataFrame using pandas, and concatenate all resulting DataFrames into a single DataFrame using an outer union of columns (filling missing columns with `NaN`).
2. WHEN a CSV file contains column names with leading or trailing whitespace, THE Preprocessor SHALL strip the whitespace from all column names before further processing.
3. WHEN the loaded DataFrame contains duplicate rows (all column values identical), THE Preprocessor SHALL remove all duplicate rows and retain only the first occurrence.
4. WHEN the loaded DataFrame contains rows with infinite values (`inf` or `-inf`) in any numeric column, THE Preprocessor SHALL replace those values with `NaN` before handling missing values.
5. WHEN the loaded DataFrame contains rows with `NaN` values in any column after infinite-value replacement, THE Preprocessor SHALL drop those rows entirely.
6. IF no CSV files are found in the `data/raw/` directory, THEN THE Preprocessor SHALL raise a `FileNotFoundError` whose message contains the absolute path of `data/raw/`, with no alternative fallback behavior permitted.
7. IF a CSV file in `data/raw/` cannot be read (e.g., permission error, encoding error, malformed CSV), THEN THE Preprocessor SHALL log the filename and error reason at `WARNING` level, skip that file, and continue loading remaining files; IF all files fail to load, THEN THE Preprocessor SHALL raise a `FileNotFoundError` as specified in criterion 6.

---

### Requirement 2: Feature Engineering and Preprocessing

**User Story:** As a student developer, I want the raw dataset to be cleaned and transformed into model-ready features, so that the machine learning models receive well-structured numeric input.

#### Acceptance Criteria

1. THE Feature_Engineer SHALL identify the label column by checking for a column whose name, after stripping whitespace, equals `"Label"`, and SHALL separate it from all remaining columns before any feature transformations are applied.
2. THE Feature_Engineer SHALL extract and preserve the metadata columns `source_ip`, `destination_ip`, `destination_port`, and `timestamp` (matched case-insensitively after stripping whitespace against the column names `Source IP`, `Destination IP`, `Destination Port`, and `Timestamp`) from the cleaned DataFrame into a separate metadata DataFrame before feature selection; these columns SHALL be carried alongside the feature matrix and label array throughout the pipeline so they are available to the Alert_Manager and Dashboard, but SHALL NOT be included in the ML feature set passed to the Classifier or the StandardScaler.
3. THE Feature_Engineer SHALL drop any remaining column whose pandas `dtype` is `object` or `category` (after metadata extraction in criterion 2) from the ML feature set; IF a metadata column listed in criterion 2 is absent from the DataFrame, THE Feature_Engineer SHALL fill that column with `NaN` in the metadata DataFrame and log a `WARNING` rather than raising an error.
4. WHEN any numeric feature column has a variance of exactly zero across all rows in the DataFrame, THE Feature_Engineer SHALL remove that column from the ML feature set before scaling.
5. THE Feature_Engineer SHALL encode the label column values into integer class codes using `LabelEncoder` and persist the fitted encoder to `models/label_encoder.joblib` using `joblib.dump`.
6. THE Feature_Engineer SHALL ensure the `data/processed/` directory exists (creating it if absent) and save the unscaled ML feature matrix as `data/processed/X_processed.csv`, the encoded label array as `data/processed/y_processed.csv`, and the metadata DataFrame as `data/processed/metadata.csv`, all without an index column; scaling SHALL be performed by the Classifier after the train/test split (see Requirement 3) to prevent data leakage.
7. FOR ALL rows in `data/processed/X_processed.csv`, every value SHALL be a finite floating-point number (no `NaN`, `inf`, or `-inf`) after preprocessing completes; IF any non-finite value is detected, THEN THE Feature_Engineer SHALL raise a `ValueError` identifying the offending column(s) before writing output files.
8. IF after applying criteria 3 and 4 no ML feature columns remain, THEN THE Feature_Engineer SHALL raise a `ValueError` with a message stating that no usable numeric feature columns were found, and SHALL NOT write any output files.

---

### Requirement 3: Traffic Classification Using Machine Learning

**User Story:** As a student developer, I want to train and evaluate machine learning models on the preprocessed data, so that the system can classify network flows as benign or a specific attack type.

#### Acceptance Criteria

1. THE Classifier SHALL support exactly the following algorithms selectable by name string: `"random_forest"` (maps to `RandomForestClassifier`), `"decision_tree"` (maps to `DecisionTreeClassifier`), and `"knn"` (maps to `KNeighborsClassifier`); IF an unsupported algorithm name is provided, THEN THE Classifier SHALL raise a `ValueError` listing the valid options.
2. BEFORE performing the train/test split, THE Classifier SHALL validate that every class present in `y` has at least 2 samples; IF any class has fewer than 2 samples, THEN THE Classifier SHALL raise a `ValueError` whose message identifies the offending class label(s) and their sample counts, and SHALL NOT proceed with splitting or training.
3. THE Classifier SHALL split the processed dataset into training (80%) and testing (20%) subsets using `train_test_split` with `random_state=42` and `stratify=y` to preserve class proportions.
4. AFTER the train/test split and BEFORE fitting any model, THE Classifier SHALL fit a `StandardScaler` exclusively on the training feature matrix (`X_train`), transform `X_train` with the fitted scaler, transform `X_test` with the same fitted scaler (without re-fitting), and persist the fitted scaler to `models/scaler.joblib` using `joblib.dump`; the scaler SHALL NOT be fit on the full dataset or on `X_test` at any point.
5. WHEN training is initiated, THE Classifier SHALL fit the selected model on the scaled training subset; IF a model file already exists at `models/{algorithm_name}_model.joblib`, THEN THE Classifier SHALL overwrite it with the newly trained model using `joblib.dump`.
6. WHEN training completes, THE Classifier SHALL immediately evaluate the trained model on the scaled test subset and compute Accuracy, Precision (macro-averaged), Recall (macro-averaged), and F1-Score (macro-averaged) using `sklearn.metrics`.
7. WHEN training completes, THE Classifier SHALL produce a per-class classification report using `classification_report`, ensure the directory `reports/{algorithm_name}/` exists (creating it if absent), and save the report to `reports/{algorithm_name}/classification_report.txt`, overwriting any existing file.
8. WHEN training completes, THE Classifier SHALL generate a confusion matrix using `confusion_matrix`, ensure the directory `reports/{algorithm_name}/` exists (creating it if absent), and save a rendered heatmap image to `reports/{algorithm_name}/confusion_matrix.png`, overwriting any existing file.
9. IF either `data/processed/X_processed.csv` or `data/processed/y_processed.csv` is missing from the filesystem, THEN THE Classifier SHALL raise a `FileNotFoundError` identifying the missing file path before attempting to load data or train.
10. WHERE the number of samples in the minority class is less than 10% of the total number of samples in the dataset, THE Classifier SHALL pass `class_weight="balanced"` when constructing `RandomForestClassifier` or `DecisionTreeClassifier`; IF `"knn"` is selected under the same condition, THE Classifier SHALL silently proceed without `class_weight` (KNN does not support this parameter).

---

### Requirement 4: Rule-Based Intrusion Detection

**User Story:** As a student developer, I want a transparent rule-based detection layer that flags obviously suspicious flows without relying on ML, so that the system is interpretable and the rule logic is easy to understand.

#### Acceptance Criteria

1. THE Rule_Engine SHALL define exactly five detection rules, each operating on one or more named feature columns present in the CIC-IDS2017 dataset, identified by their exact post-strip column names.
2. WHEN a flow's `Flow Duration` value is less than `0` or greater than `MAX_FLOW_DURATION` (default: `120,000,000` microseconds; valid range: `1` to `9,999,999,999`; defined in `src/config.py`; note: this default threshold requires evaluation and calibration against the actual dataset before use in production), THE Rule_Engine SHALL flag that flow with label `"Anomalous Duration"`.
3. WHEN a flow's `Flow Bytes/s` value exceeds `HIGH_TRAFFIC_BYTES_PER_SEC` (default: `1,000,000` bytes/s; valid range: `1` to `1,000,000,000`; defined in `src/config.py`; note: this default threshold requires evaluation and calibration against the actual dataset before use in production), THE Rule_Engine SHALL flag that flow with label `"High Traffic Volume"`.
4. WHEN a flow's `Fwd Packets/s` value or `Bwd Packets/s` value exceeds `HIGH_PACKET_RATE` (default: `10,000` packets/s; valid range: `1` to `1,000,000`; defined in `src/config.py`; note: this default threshold requires evaluation and calibration against the actual dataset before use in production), THE Rule_Engine SHALL flag that flow with label `"High Packet Rate"`.
5. WHEN a flow's `SYN Flag Count` exceeds `SYN_FLAG_THRESHOLD` (default: `5`; valid range: `1` to `1,000`; defined in `src/config.py`) AND the flow's `Flow Duration` is less than `SHORT_DURATION_THRESHOLD` (default: `500,000` microseconds; valid range: `1` to `MAX_FLOW_DURATION`; defined in `src/config.py`; note: both thresholds require evaluation and calibration against the actual dataset before use in production), THE Rule_Engine SHALL flag that flow with label `"Potential SYN Scan"`.
6. WHEN a flow's `Destination Port` value is contained in `SENSITIVE_PORTS` (default: `[22, 23, 445, 3389]`; maximum list length: `100` entries; defined in `src/config.py`; note: this list requires review and adjustment for the target network environment before use in production), THE Rule_Engine SHALL flag that flow with label `"Sensitive Port Access"`.
7. THE Rule_Engine SHALL return a new DataFrame (leaving the input DataFrame unmodified) that is identical to the input except for an added column `rule_alert`; for flows that are not flagged by any rule, `rule_alert` SHALL contain the string `"Normal"`.
8. IF a flow matches more than one rule, THEN THE Rule_Engine SHALL assign the label of the first matching rule according to the fixed evaluation order: (1) Anomalous Duration, (2) High Traffic Volume, (3) High Packet Rate, (4) Potential SYN Scan, (5) Sensitive Port Access.
9. IF any required feature column (`Flow Duration`, `Flow Bytes/s`, `Fwd Packets/s`, `Bwd Packets/s`, `SYN Flag Count`, `Destination Port`) is absent from the input DataFrame, THEN THE Rule_Engine SHALL raise a `KeyError` identifying the missing column name(s) before evaluating any rule.

---

### Requirement 5: Security Alert Generation

**User Story:** As a student developer, I want the system to generate structured security alerts for detected threats, so that suspicious events are clearly communicated with severity and context.

#### Acceptance Criteria

1. WHEN the Alert_Manager is invoked with flow records and their detection results, THE Alert_Manager SHALL create one alert record for every flow whose `rule_alert` value is not `"Normal"` OR whose ML-predicted class is not `"BENIGN"` (case-insensitive match against the label encoder's class list).
2. WHEN creating an alert, THE Alert_Manager SHALL assign severity as follows: `"High"` if `attack_type` is any of `"DDoS"`, `"DoS Slowloris"`, `"DoS Slowhttptest"`, `"DoS Hulk"`, `"DoS GoldenEye"`, or `rule_alert` is `"Potential SYN Scan"`; `"Medium"` if `attack_type` contains `"PortScan"`, `"Brute Force"`, or `rule_alert` is `"High Packet Rate"`; `"Low"` for all other flagged classes not covered above.
3. THE Alert_Manager SHALL include the following fields in each alert record: `timestamp` (the original network-flow timestamp carried from `data/processed/metadata.csv` for the flagged flow, formatted as ISO 8601; if absent or `NaN` in metadata, the value SHALL be `null`), `detected_at` (the wall-clock datetime at the moment the alert record is created by the Alert_Manager, formatted as ISO 8601), `source_ip`, `destination_ip`, `destination_port`, `attack_type`, `severity`, `detection_method`.
4. WHEN a flow is flagged by both the Rule_Engine (non-`"Normal"` `rule_alert`) and the Classifier (non-benign ML prediction), THE Alert_Manager SHALL set `detection_method` to `"Both"`; WHEN flagged only by the Rule_Engine, to `"Rule"`; WHEN flagged only by the Classifier, to `"ML"`; and SHALL produce a single deduplicated alert record for that flow.
5. WHEN alerts are generated, THE Alert_Manager SHALL append all new alert records to `reports/alerts.csv`; IF the file already exists, new records SHALL be appended without overwriting; IF the file does not exist, it SHALL be created with the correct column headers.
6. THE Alert_Manager SHALL produce a summary object grouped first by `severity` then by `attack_type` (counting alert records at each leaf) and save it as valid JSON to `reports/alert_summary.json`, overwriting any existing file.
7. IF no flows are flagged during a run, THEN THE Alert_Manager SHALL write (or overwrite) `reports/alerts.csv` containing only the header row (with columns: `timestamp`, `detected_at`, `source_ip`, `destination_ip`, `destination_port`, `attack_type`, `severity`, `detection_method`) and log the message `"No threats detected in this batch"` at the `INFO` level.
8. IF writing to `reports/alerts.csv` or `reports/alert_summary.json` fails due to a filesystem error, THEN THE Alert_Manager SHALL raise an `IOError` with the failing file path included in the message.

---

### Requirement 6: Streamlit Dashboard — Traffic Overview

**User Story:** As a student or instructor, I want an interactive web dashboard that shows a high-level overview of network traffic, so that I can quickly understand the composition and volume of the dataset.

#### Acceptance Criteria

1. THE Dashboard SHALL display a sidebar with a radio button offering two data-source options: `"Use Preprocessed Data"` (loads `data/processed/X_processed.csv`, `data/processed/y_processed.csv`, and `data/processed/metadata.csv` together) and `"Upload CSV File"` (renders a file-upload widget accepting `.csv` files).
2. WHEN a data source is selected and data loads successfully, THE Dashboard SHALL display four `st.metric` cards in a single row showing: total flow count, number of distinct attack class labels, count of flows labeled `"BENIGN"`, and count of flows with any non-benign label.
3. WHEN a data source is selected and data loads successfully, THE Dashboard SHALL display a Plotly bar chart with attack class labels on the x-axis and flow counts on the y-axis, titled `"Flow Count by Attack Class"`.
4. WHEN a data source is selected, data loads successfully, AND a column named `Timestamp` (case-insensitive) is present, THE Dashboard SHALL display a Plotly line chart of flow count aggregated into 1-minute time buckets on the x-axis and flow count on the y-axis, titled `"Traffic Volume Over Time"`; IF no timestamp column is present, THE Dashboard SHALL silently omit this chart without displaying an error.
5. WHEN no data source has been selected or data has not yet loaded, THE Dashboard SHALL display the instructional message `"Please select a data source from the sidebar to begin."` in the main content area.
6. IF `"Use Preprocessed Data"` is selected and any of `data/processed/X_processed.csv`, `data/processed/y_processed.csv`, or `data/processed/metadata.csv` does not exist, THEN THE Dashboard SHALL display the error message `"Preprocessed data not found. Please run the pipeline first."` and SHALL NOT attempt to render any charts.
7. IF the uploaded CSV file cannot be parsed (malformed CSV), THEN THE Dashboard SHALL display the error message `"Could not read the uploaded file. Please upload a valid CSV."` and SHALL NOT attempt to render any charts.
8. WHEN `"Use Preprocessed Data"` is selected and all three files load successfully, THE Dashboard SHALL combine them into a single display DataFrame by positional row alignment (index-based join); THE Dashboard SHALL validate that `X_processed.csv`, `y_processed.csv`, and `metadata.csv` all contain the same number of rows before combining; IF row counts differ, THE Dashboard SHALL display the error message `"Data files are misaligned. Please re-run the pipeline to regenerate consistent output."` and SHALL NOT render any charts.
9. IF the loaded DataFrame does not contain a column whose name, after stripping whitespace, equals `"Label"`, THEN THE Dashboard SHALL display the error message `"Label column not found in the data."` and SHALL NOT render the per-class charts.

---

### Requirement 7: Streamlit Dashboard — Model Performance

**User Story:** As a student, I want to view model evaluation results within the dashboard, so that I can compare algorithms and understand classification performance without reading raw text files.

#### Acceptance Criteria

1. THE Dashboard SHALL display a dropdown (`st.selectbox`) populated with algorithm names derived from files matching the pattern `{algorithm_name}_model.joblib` found in the `models/` directory; IF the `models/` directory contains no files matching that pattern, THE Dashboard SHALL display the message `"No trained models found. Please run the pipeline to train a model."` and SHALL NOT render any performance widgets.
2. WHEN a model is selected from the dropdown, THE Dashboard SHALL parse `reports/{algorithm_name}/classification_report.txt` and display Accuracy, Precision (macro avg), Recall (macro avg), and F1-Score (macro avg) as four `st.metric` cards in a single row.
3. WHEN a model is selected from the dropdown, THE Dashboard SHALL read the numeric confusion matrix values (not the saved PNG) by re-running prediction on the test split, then render the matrix as a Plotly annotated heatmap with true labels on the y-axis and predicted labels on the x-axis.
4. WHEN a model is selected from the dropdown, THE Dashboard SHALL display a data table of per-class rows with columns `class`, `precision`, `recall`, `f1-score`, parsed from `reports/{algorithm_name}/classification_report.txt`; clicking a column header SHALL sort the table rows by that column in ascending order; clicking the same header again SHALL sort in descending order.
5. IF `reports/{algorithm_name}/classification_report.txt` does not exist when a model is selected, THEN THE Dashboard SHALL display the error message `"Classification report not found. Please re-run the pipeline to regenerate evaluation results."`.
6. IF the `.joblib` model file for the selected algorithm does not exist in `models/`, THEN THE Dashboard SHALL display the error message `"Model file not found. Please train the model first."` and SHALL NOT attempt to load or run predictions.

---

### Requirement 8: Streamlit Dashboard — Security Alerts View

**User Story:** As a student or instructor, I want to view and filter security alerts in the dashboard, so that I can explore detected threats and understand the distribution of attack types and severities.

#### Acceptance Criteria

1. WHEN the Alerts page is loaded and `reports/alerts.csv` exists with at least one data row, THE Dashboard SHALL display all alert records in an `st.dataframe` table showing all columns defined in Requirement 5 criterion 3 (including both `timestamp` and `detected_at`).
2. THE Dashboard SHALL display two `st.multiselect` filter controls — one for `severity` and one for `attack_type` — with all available distinct values pre-selected as the default state so that all records are shown on first load.
3. WHEN the data loads successfully, THE Dashboard SHALL render a Plotly pie chart of alert counts grouped by `severity`, titled `"Alert Distribution by Severity"`.
4. WHEN the data loads successfully, THE Dashboard SHALL render a Plotly bar chart of alert counts grouped by `attack_type`, with attack type on the x-axis and count on the y-axis, titled `"Alert Count by Attack Type"`.
5. WHEN a user changes one or more filter control values, THE Dashboard SHALL update the alerts table and both charts to display only the records matching the selected `severity` AND `attack_type` values without requiring a page reload.
6. IF no records remain after filtering, THE Dashboard SHALL display the message `"No alerts match the selected filters."` in place of the table and charts.
7. IF `reports/alerts.csv` does not exist OR exists but contains only the header row, THEN THE Dashboard SHALL display the informational message `"No alerts found. Run the detection pipeline first."` and SHALL NOT render any filter controls or charts.

---

### Requirement 9: Pipeline Orchestration

**User Story:** As a student developer, I want a single entry-point script that runs the full pipeline end-to-end, so that I can reproduce results with one command.

#### Acceptance Criteria

1. THE NIDS SHALL provide a `main.py` script at the project root that imports and calls module-level functions to orchestrate the following steps in fixed order: (1) data ingestion, (2) feature engineering and preprocessing, (3) ML model training and evaluation, (4) rule-based detection, (5) alert generation.
2. WHEN `main.py` is executed, THE NIDS SHALL log a `[START]` message with the current timestamp at the beginning of each pipeline step and a `[DONE]` message with elapsed time at its completion, using Python's `logging` module at the `INFO` level.
3. WHEN any pipeline step raises an unhandled exception, THE NIDS SHALL log the exception type and message using `logging.error`, retain any partial outputs written before the exception, and exit the process with exit code `1`.
4. THE NIDS SHALL accept a `--algorithm` command-line argument parsed via `argparse` with allowed choices `["random_forest", "decision_tree", "knn"]` and default value `"random_forest"`.
5. THE NIDS SHALL accept a `--sample` command-line argument parsed via `argparse` as a positive integer (minimum value `1`); IF `--sample` is provided, THE NIDS SHALL pass the value to the data ingestion step to load only the first N rows from the concatenated raw DataFrame; IF `--sample` is provided with a value less than `1`, THEN `main.py` SHALL print an `argparse` error and exit with code `2`.

---

### Requirement 10: Modularity and Code Quality

**User Story:** As a student developer, I want the codebase to be modular and well-documented, so that each component can be understood, tested, and modified independently.

#### Acceptance Criteria

1. THE NIDS SHALL organize source code into the following modules: `src/preprocessing/`, `src/detection/`, and `src/dashboard/`, each containing an `__init__.py` file that explicitly exports the module's public API.
2. EVERY public function, class, and method (those not prefixed with `_`) in each module SHALL include a docstring describing its purpose, parameters (with types), and return value (with type), where applicable to the construct.
3. THE NIDS SHALL constrain `main.py` to contain only `import` statements, `argparse` setup, logging configuration, and top-level calls to module-level functions; no algorithmic or data-manipulation logic SHALL appear inside `main.py` itself.
4. IF a module uses any configurable value (threshold, file path, port list, algorithm name, random seed, train/test split ratio), THEN that value SHALL be defined as a named constant in `src/config.py` rather than as an inline literal at the point of use.
5. THE NIDS SHALL include a `README.md` at the project root that documents: (a) prerequisites and `pip install -r requirements.txt` setup, (b) how to download and place the CIC-IDS2017 dataset, (c) how to run `main.py` with all supported arguments, and (d) how to launch the Streamlit dashboard with `streamlit run`.
