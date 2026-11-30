# Intelligent Network Intrusion Detection System (NIDS)

## Quick Start (Windows 11)

### Prerequisites

| Requirement | Notes |
|---|---|
| **Python 3.11+** | [python.org](https://www.python.org/downloads/) |
| **Npcap** | [npcap.com](https://npcap.com) — required **only** for live packet capture |
| **Administrator PowerShell** | Required **only** for live packet capture |

### Setup (3 steps after cloning)

```powershell
# 1. Create a virtual environment
python -m venv venv

# 2. Install dependencies
.\venv\Scripts\pip install -r requirements.txt

# 3. Done — no dataset download needed to run the dashboard
```

### Run the project

**Launch the Streamlit dashboard** (opens at http://localhost:8501):

```powershell
.\venv\Scripts\python.exe run_dashboard_friday.py
```

**Start live Wi-Fi monitoring** (run in an Administrator PowerShell — prompts you to pick your Wi-Fi adapter by number):

```powershell
.\venv\Scripts\python.exe -m src.live.monitor --ml --timeout 10 --refresh 1 --ml-min-packets 2
```

> **Note — `data/` is omitted from Git for size.** The Live Monitoring, Model Performance, Security Alerts, and Attack Simulation pages all work immediately out-of-the-box on a fresh clone without downloading any datasets. Only the Traffic Overview page requires running the offline training pipeline (`python run_friday.py`) first.

---

A Python-based machine learning pipeline for detecting network intrusions in
the CIC-IDS2017 dataset. Built as a university engineering mini-project, it
combines rule-based and ML-based detection and presents results through an
interactive Streamlit dashboard.

---

## Features

- **Data ingestion** â€” loads and cleans all CSV files in `data/raw/`.
- **Feature engineering** â€” removes non-numeric and zero-variance columns,
  encodes labels, and preserves per-flow metadata for alert reporting.
- **ML classification** â€” trains a Random Forest, Decision Tree, or KNN
  classifier with a leakage-free train/test split; persists the trained model
  and generates a classification report and confusion-matrix PNG.
- **Rule-based detection** â€” applies five threshold-based rules to the test-set
  flows and labels each flow as Normal or a specific threat type.
- **Alert generation** â€” combines ML predictions and rule detections into
  structured alert records; appends them to a CSV log that grows across runs.
- **Interactive dashboard** â€” three-page Streamlit app for exploring traffic,
  model performance, and security alerts.

---

## Technology Stack

| Component | Library / Tool |
|---|---|
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn |
| Model persistence | joblib |
| Visualisation | matplotlib (PNG), Plotly |
| Dashboard | Streamlit |
| Testing | pytest, hypothesis |
| Language | Python 3.10+ (tested on 3.11.9) |

---

## Project Folder Structure

```
Network_Intrusion_Detection/
|-- main.py                    Pipeline entry-point
|-- requirements.txt           Runtime dependencies
|-- conftest.py                Hypothesis test profile
|-- pytest.ini
|
|-- src/
|   |-- config.py              All configurable constants
|   |-- preprocessing/
|   |   |-- preprocessor.py   Data ingestion and cleaning
|   |   +-- feature_engineer.py  Feature selection and encoding
|   |-- detection/
|   |   |-- classifier.py     ML training, evaluation, and persistence
|   |   |-- rule_engine.py    Rule-based threat detection
|   |   +-- alert_manager.py  Alert record generation and storage
|   +-- dashboard/
|       |-- app.py            Streamlit entry-point
|       |-- pages/
|       |   |-- traffic_overview.py
|       |   |-- model_performance.py
|       |   +-- alerts.py
|       +-- utils/            Pure-Python helper functions
|
|-- tests/                    Unit and property-based tests (283 total)
|
|-- data/
|   |-- raw/                  Place CIC-IDS2017 CSV files here
|   +-- processed/            Auto-created by the pipeline
|-- models/                   Auto-created: saved models and encoders
+-- reports/                  Auto-created: evaluation reports and alerts
```

---

## Prerequisites

- Python 3.10 or later
- pip
- Recommended: a dedicated virtual environment

---

## Installation

### 1. Clone or download the project

```bash
cd Network_Intrusion_Detection
```

### 2. Create and activate a virtual environment

**Windows:**
```bash
python -m venv venv
.\\venv\\Scripts\\activate
```

**macOS / Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Dependencies: `pandas`, `numpy`, `scikit-learn`, `streamlit`, `matplotlib`,
`plotly`, `joblib`.

---

## Dataset Preparation

This project uses the **CIC-IDS2017** dataset published by the Canadian
Institute for Cybersecurity.

1. Download the CSV files from:
   <https://www.unb.ca/cic/datasets/ids-2017.html>
2. Place all downloaded `.csv` files directly inside `data/raw/`:

```
data/
+-- raw/
    |-- Monday-WorkingHours.pcap_ISCX.csv
    |-- Tuesday-WorkingHours.pcap_ISCX.csv
    +-- ... (remaining day files)
```

The pipeline discovers and concatenates every `.csv` file found in `data/raw/`
non-recursively. Files with differing column sets are merged with an outer union
(missing columns become `NaN` and are dropped during cleaning).

> **Note:** `data/raw/` is currently empty. The pipeline will raise a
> `FileNotFoundError` and exit with code 1 if no CSV files are present.

---

## Running the Pipeline

```bash
python main.py
```

The pipeline runs the following steps in order:

1. Data ingestion and cleaning
2. Feature engineering and label encoding
3. ML model training and evaluation
4. Rule-based detection on the test-set flows
5. Alert generation and CSV logging

### Algorithm options

```bash
python main.py --algorithm random_forest   # default
python main.py --algorithm decision_tree
python main.py --algorithm knn
```

### Row limit (for faster development runs)

```bash
python main.py --sample 10000
```

`--sample N` limits ingestion to the first N rows of the cleaned dataset.
N must be a positive integer (>= 1); a value of 0 or less is rejected.

### Full usage

```bash
python main.py --help
```

### Pipeline outputs

| Path | Contents |
|---|---|
| `data/processed/X_processed.csv` | Unscaled feature matrix |
| `data/processed/y_processed.csv` | Integer-encoded label array |
| `data/processed/metadata.csv` | Per-flow IP addresses, ports, timestamps |
| `models/label_encoder.joblib` | Fitted LabelEncoder |
| `models/scaler.joblib` | Fitted StandardScaler (train set only) |
| `models/{algorithm}_model.joblib` | Trained classifier |
| `reports/{algorithm}/classification_report.txt` | Per-class precision/recall/F1 |
| `reports/{algorithm}/confusion_matrix.png` | Confusion matrix heatmap |
| `reports/alerts.csv` | Append-only security alert log |
| `reports/alert_summary.json` | Alert counts grouped by severity and type |

---

## Launching the Dashboard

The dashboard requires the pipeline to have been run at least once so that
processed data and model files are available.

```bash
streamlit run src/dashboard/app.py
```

Open the URL printed in the terminal (default: <http://localhost:8501>).

### Dashboard pages

| Page | Description |
|---|---|
| **Traffic Overview** | Displays total flow count, distinct attack classes, benign vs non-benign counts, a bar chart of flows by class, and an optional timeline chart. Supports both preprocessed data and uploaded CSV files. |
| **Model Performance** | Shows accuracy, precision, recall, and F1 for the selected algorithm; renders an annotated confusion matrix; displays a sortable per-class metrics table. |
| **Security Alerts** | Loads `reports/alerts.csv`; shows a filterable alert table, a severity pie chart, and an attack-type bar chart. |

---

## Running the Tests

```bash
python -m pytest tests/ -v
```

**Current verified result:** 283 passed, 0 failures, 2 known warnings.

The 2 warnings are expected: they come from two tests that deliberately pass
unparseable strings to the timeline-chart function to verify its error handling.

To run only the dashboard tests:

```bash
python -m pytest tests/dashboard/ -v
```

---

## Limitations and Unfinished Work

- **End-to-end pipeline not verified on real data.** `data/raw/` is currently
  empty. All modules have been tested individually with synthetic data, but a
  complete run from raw CIC-IDS2017 CSV files to alert output has not yet been
  executed.
- **No integration smoke test.** Task 14.2 (optional integration test) has not
  been implemented. The pipeline entry-point, `main.py`, has been reviewed and
  verified against module signatures but not run end-to-end.
- **No README existed before this file.** This is the initial documentation.
- **Rule thresholds require calibration.** The default values in `src/config.py`
  are starting points and should be tuned against the actual dataset distribution
  before interpreting results.
- **Class imbalance.** The CIC-IDS2017 dataset is heavily dominated by BENIGN
  traffic. The pipeline applies `class_weight="balanced"` for Random Forest and
  Decision Tree when the minority class fraction falls below 10%, but results on
  rare attack classes (e.g. Infiltration, Heartbleed) may still be unreliable
  without additional resampling.
- **`hypothesis` and `pytest` are not in `requirements.txt`.** They are
  installed in the development virtual environment but are listed only as
  dev dependencies.

---

## Project Specification

Full requirements, architecture design, and implementation task plan are in:

```
.kiro/specs/network-intrusion-detection/
  requirements.md
  design.md
  tasks.md
```
