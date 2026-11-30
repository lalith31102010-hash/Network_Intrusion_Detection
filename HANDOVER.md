# Project Handover: Intelligent Network Intrusion Detection System (NIDS)

## 1. Project Overview

A Python 3.11.9 pipeline that processes the CIC-IDS2017 network-traffic dataset,
trains ML classifiers, applies rule-based detection, generates structured security
alerts, and displays results in a Streamlit dashboard.

**Technology stack**: pandas, numpy, scikit-learn, joblib, matplotlib, plotly, Streamlit 1.67.0, pytest, hypothesis.

**Environment:** Windows, Python 3.11.9, venv at venv/

**Entry point:** python main.py --algorithm random_forest
**Dashboard:** streamlit run src/dashboard/app.py

**Spec files** in .kiro/specs/network-intrusion-detection/ -- DO NOT MODIFY:
- requirements.md -- 10 requirements, 60+ criteria
- design.md -- architecture, interfaces, 15 correctness properties
- tasks.md -- 16 tasks with dependency wave graph (all complete)

---

## 2. Project Folder Structure

    src/
      config.py               ALL configurable constants
      preprocessing/
        preprocessor.py      COMPLETE
        feature_engineer.py  COMPLETE
      detection/
        classifier.py        COMPLETE
        rule_engine.py      COMPLETE
        alert_manager.py    COMPLETE (append-only fix applied)
      dashboard/
        app.py               COMPLETE (session-state interface)
        pages/
          traffic_overview.py  COMPLETE (LabelEncoder decode fix)
          model_performance.py COMPLETE (regex + confusion-matrix fixes)
          alerts.py            COMPLETE (Task 12.1)
        utils/
          traffic_utils.py     COMPLETE
          model_utils.py       COMPLETE (two regression fixes)
          alerts_utils.py      COMPLETE

    main.py                   COMPLETE (pipeline entry-point)
    README.md                 COMPLETE

    tests/
      preprocessing/
        test_preprocessor.py     9 tests
        test_feature_engineer.py 20 tests
      detection/
        test_classifier.py    33 tests
        test_rule_engine.py   47 tests
        test_alert_manager.py 48 tests
      dashboard/
        test_traffic_utils.py 45 tests
        test_model_utils.py   52 tests
        test_alerts_utils.py 29 tests
      test_pipeline_integration.py   8 tests

    data/raw/     -- place CIC-IDS2017 CSV files here (currently empty)
    data/processed/ -- auto-created by Feature_Engineer
    models/         -- auto-created by Feature_Engineer/Classifier
    reports/        -- auto-created by Classifier/Alert_Manager
    update_docs.py  -- leftover stub (3 lines, harmless)

---

## 3. Pipeline Architecture

    data/raw/*.csv
      --> Preprocessor.load_data()
            returns: cleaned pd.DataFrame
      --> Feature_Engineer.engineer_features(raw_df)
            writes:  data/processed/X_processed.csv
                     data/processed/y_processed.csv
                     data/processed/metadata.csv
                     models/label_encoder.joblib
            returns: (X, y, metadata)
      --> Classifier.train_and_evaluate(algorithm)
            writes:  models/scaler.joblib
                     models/{algo}_model.joblib
                     reports/{algo}/classification_report.txt
                     reports/{algo}/confusion_matrix.png
            returns: (y_pred, test_indices, metrics)
      --> main.py: test_df = raw_df.iloc[test_indices].reset_index(drop=True)
      --> Rule_Engine.apply_rules(test_df)
            returns: test_df + rule_alert column  [new DataFrame, input unchanged]
      --> Alert_Manager.generate_alerts(df_with_rule_alert, y_pred, label_encoder)
            writes:  reports/alerts.csv        [append-only]
                     reports/alert_summary.json  [overwrite each run]
      --> Streamlit Dashboard (src/dashboard/app.py)
            Traffic Overview   COMPLETE
            Model Performance  COMPLETE
            Security Alerts    COMPLETE

---

## 4. Architecture Contracts

**Metadata separation:** Feature_Engineer extracts Source IP, Destination IP,
Destination Port, Timestamp into metadata.csv. These columns are NEVER in X_processed.csv
or passed to the scaler. They are delivered to Alert_Manager via the df argument.

**Scaler -- train-only:** Classifier calls scaler.fit_transform(X_train) then
scaler.transform(X_test). Never fit on full data or X_test.
The dashboard reload_and_predict calls scaler.transform() only.

**Classifier return tuple:** (y_pred, test_indices, metrics)
- y_pred: integer-coded predictions for the test split
- test_indices: POSITIONAL row numbers (0-based) into the processed DataFrame
- metrics: dict with keys accuracy, precision, recall, f1 (all macro)

**Prediction-to-row alignment:** y_pred[i] corresponds to raw_df.iloc[test_indices[i]].
main.py owns the slice: test_df = raw_df.iloc[test_indices].reset_index(drop=True)
This test_df is passed to Rule_Engine, and the resulting df (with rule_alert)
is passed together with y_pred to Alert_Manager. Both sequences share positional order.

**Alert CSV append-only:** No-alert runs do NOT erase prior rows.
File is only created or headers written if absent or empty.
Subsequent runs with alerts append without duplicating headers.

---

## 5. Applied Bug Fixes

### Fix A -- Alert Manager append-only (alert_manager.py)
Problem: a no-alert pipeline run was overwriting alerts.csv with a header-only file,
silently erasing all previously accumulated alert rows.
Fix: the no-alert path now checks os.path.exists and os.path.getsize first;
it only writes headers when the file is absent or empty (zero bytes).
If the file already contains rows, it is left completely untouched.
This satisfies both Requirement 5.5 (append-only) and design Property 14.

### Fix B -- Traffic Overview LabelEncoder decode (traffic_utils.py)
Problem: load_preprocessed_data was returning the y_processed.csv integer codes
unchanged, so all metrics (benign count, distinct classes, bar chart) showed
integers like 0/1/2 instead of class names like BENIGN/DDoS/PortScan.
Fix: the function now loads models/label_encoder.joblib and calls
le.inverse_transform(y_int) before combining with X and metadata.
Returns MSG_ENCODER_MISSING if the encoder is absent or corrupt.

### Fix C -- Model Performance per-class table regex (model_utils.py)
Problem: build_per_class_table used regex pattern ^\s+ (one-or-more leading spaces).
sklearn emits class names longer than the indent width starting at column 0 with no
leading space, so those classes were silently dropped from the metrics table.
Fix: pattern changed from ^\s+ to ^\s* (zero-or-more).

### Fix D -- Model Performance confusion matrix dimensions (model_utils.py)
Problem: sklearn confusion_matrix without explicit labels returns a k x k matrix
where k = number of classes actually present in y_true and y_pred.
If a class has zero test samples, k < n_classes and the matrix shape mismatches
the class_names list, producing wrong tick labels and misaligned annotations.
Fix: confusion_matrix now called with labels=list(range(len(class_names)))
to force a full n x n matrix, with zero rows/cols for absent classes.

---

## 6. Test Status

291 passed, 0 failures, 2 expected warnings.  Run time approx 48 seconds.

Test command:
    cd C:\Users\lalit\Network_Intrusion_Detection
    .\venv\Scripts\activate
    python -m pytest tests/ -v

| Test file | Tests |
|---|---|
| tests/preprocessing/test_preprocessor.py | 9 |
| tests/preprocessing/test_feature_engineer.py | 20 |
| tests/detection/test_classifier.py | 33 |
| tests/detection/test_rule_engine.py | 47 |
| tests/detection/test_alert_manager.py | 48 |
| tests/dashboard/test_traffic_utils.py | 45 |
| tests/dashboard/test_model_utils.py | 52 |
| tests/dashboard/test_alerts_utils.py | 29 |
| tests/test_pipeline_integration.py | 8 |
| **Total** | **291** |

The 2 expected warnings are pandas timestamp-format inference warnings from
TestBuildTimelineChart tests that deliberately pass unparseable date strings.
The function correctly returns None. No action needed.

**Integration tests** (tests/test_pipeline_integration.py) cover:
- Full pipeline execution on synthetic data, exit code 0
- All expected output files exist and are non-empty
- alerts.csv has correct column headers
- Historical alert rows survive a no-alert pipeline run (append-only verification)
- Prediction-to-metadata row-order alignment verified for Source IP, Destination IP,
  Destination Port, and Timestamp against raw_df.iloc[test_indices]
- Real alert-record generation (rule-triggered, not header-only path)
- --sample 0 exits with code 2; empty data/raw/ exits with code 1

---

## 7. main.py Usage

    python main.py                                    # random_forest, all rows
    python main.py --algorithm decision_tree
    python main.py --algorithm knn --sample 50000
    python main.py --help

Pipeline call sequence:
    raw_df  = Preprocessor().load_data(sample=args.sample)
    X, y, metadata = Feature_Engineer().engineer_features(raw_df)
    y_pred, test_indices, metrics = Classifier().train_and_evaluate(args.algorithm)
    test_df = raw_df.iloc[test_indices].reset_index(drop=True)
    test_df_with_alerts = Rule_Engine().apply_rules(test_df)
    label_encoder = joblib.load(os.path.join(config.MODELS_DIR, label_encoder.joblib))
    Alert_Manager().generate_alerts(test_df_with_alerts, y_pred, label_encoder)

argparse: --algorithm (choices: random_forest, decision_tree, knn; default: random_forest)
and --sample (positive int; argparse exits with code 2 if < 1).
Error handling: each step wrapped; on exception logs at ERROR and exits with code 1.
No algorithmic logic in main.py itself (Requirement 10.3).

---

## 8. Limitation

**The full pipeline has NOT been verified against the complete real CIC-IDS2017 dataset.**
All modules are unit-tested with synthetic data, and the integration smoke test
also uses synthetic data. data/raw/ is currently empty.
Download the dataset from: https://www.unb.ca/cic/datasets/ids-2017.html
Place all CSV files in data/raw/ before running the pipeline end-to-end.

---

## 9. Environment Setup

    cd C:\Users\lalit\Network_Intrusion_Detection
    .\venv\Scripts\activate
    pip install -r requirements.txt

requirements.txt lists: pandas, numpy, scikit-learn, streamlit, matplotlib, plotly, joblib.
hypothesis and pytest are installed in the venv but not in requirements.txt.

data/raw/ is empty. CIC-IDS2017 download: https://www.unb.ca/cic/datasets/ids-2017.html

No Git repository initialised; all files on disk are authoritative.

---

## 10. Miscellaneous Notes

- matplotlib.use(Agg) is called at module level in classifier.py (intentional for headless use).
- plotly.figure_factory was removed in Plotly 7.x; model_utils.py uses go.Heatmap instead.
- select_dtypes(include=[object, category, string]) in feature_engineer.py avoids pandas 4 warning.
- update_docs.py at the project root is a 3-line leftover stub; it can be ignored.
- fix_tests.py and append_tests.py at the project root are build-time helpers; they can be ignored.
