"""
Alert_Manager module for the NIDS pipeline.

Consumes the test-set DataFrame (with rule_alert column from Rule_Engine)
and the aligned ML prediction array (from Classifier), produces structured
alert records, appends them to reports/alerts.csv, and writes a summary to
reports/alert_summary.json.

Alignment contract (design.md):
  - df       : raw_df.iloc[test_indices] with rule_alert column appended;
                positionally aligned with y_pred.
  - y_pred   : integer class codes from Classifier.train_and_evaluate;
                y_pred[i] corresponds to df.iloc[i].
  - len(y_pred) must equal len(df); raises ValueError otherwise.

Alert CSV columns (design.md Alert Record Schema):
  timestamp, detected_at, source_ip, destination_ip, destination_port,
  attack_type, severity, detection_method

Severity mapping (design.md Severity Mapping table):
  High   – attack_type in HIGH_SEVERITY_ATTACKS or rule_alert == "Potential SYN Scan"
  Medium – "PortScan" or "Brute Force" in attack_type or rule_alert == "High Packet Rate"
  Low    – everything else flagged

Requirements covered: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8
"""

import json
import logging
import os
from datetime import datetime, timezone
from typing import List

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

import src.config as config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Alert CSV column order — must stay fixed (Requirement 5.3 / design schema)
# ---------------------------------------------------------------------------
ALERT_COLUMNS: List[str] = [
    "timestamp",
    "detected_at",
    "source_ip",
    "destination_ip",
    "destination_port",
    "attack_type",
    "severity",
    "detection_method",
]

# ---------------------------------------------------------------------------
# Severity classification (design.md Severity Mapping table)
# ---------------------------------------------------------------------------
_HIGH_SEVERITY_ATTACK_TYPES = frozenset(
    {"DDoS", "DoS Slowloris", "DoS Slowhttptest", "DoS Hulk", "DoS GoldenEye"}
)


def _assign_severity(attack_type: str, rule_alert: str) -> str:
    """
    Determine alert severity from attack_type and rule_alert.

    Priority: High → Medium → Low.

    Parameters:
        attack_type (str): ML-decoded class name (or rule label for Rule-only alerts).
        rule_alert  (str): Rule_Engine label for this flow (may be "Normal").

    Returns:
        str: One of "High", "Medium", "Low".
    """
    if attack_type in _HIGH_SEVERITY_ATTACK_TYPES or rule_alert == "Potential SYN Scan":
        return "High"
    if ("PortScan" in attack_type or "Brute Force" in attack_type
            or rule_alert == "High Packet Rate"):
        return "Medium"
    return "Low"


class Alert_Manager:
    """Generate, persist, and summarise security alerts for the NIDS pipeline."""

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
        rule_alert column appended). y_pred must be the prediction array
        returned by Classifier.train_and_evaluate — both sequences must have
        the same length and share the same positional ordering so that
        y_pred[i] corresponds to df.iloc[i].

        Parameters:
            df (pd.DataFrame):
                Test-set DataFrame with rule_alert column.  Must contain the
                metadata columns (Source IP, Destination IP, Destination Port,
                Timestamp) if available; absent columns are treated as null.
            y_pred (np.ndarray):
                ML predictions as integer class codes, aligned positionally
                with the rows of df.
            label_encoder (LabelEncoder):
                Fitted LabelEncoder used to decode y_pred to class name strings.

        Returns:
            pd.DataFrame: The alert records created during this call (may be
                empty if no flows were flagged).

        Raises:
            ValueError: if len(y_pred) != len(df)  (misalignment guard).
            IOError:    if writing alerts.csv or alert_summary.json fails.
        """
        # ------------------------------------------------------------------
        # Step 1: Alignment guard (design.md, Requirement 5 alignment contract)
        # ------------------------------------------------------------------
        if len(y_pred) != len(df):
            raise ValueError(
                f"Misalignment: len(y_pred)={len(y_pred)} != len(df)={len(df)}. "
                "y_pred and df must have identical length and positional ordering."
            )

        # ------------------------------------------------------------------
        # Step 2: Decode ML predictions to class names (Requirement 5.1)
        # ------------------------------------------------------------------
        decoded_classes: np.ndarray = label_encoder.inverse_transform(y_pred)

        # Determine the benign class label (case-insensitive) from the encoder
        benign_label: str | None = None
        for cls in label_encoder.classes_:
            if cls.strip().upper() == "BENIGN":
                benign_label = cls
                break

        # ------------------------------------------------------------------
        # Step 3: Determine which flows are flagged and by which method
        #         (Requirements 5.1, 5.4)
        # ------------------------------------------------------------------
        # Defensive: reset df index so iloc and positional indexing stay consistent
        df_reset = df.reset_index(drop=True)
        rule_alerts: pd.Series = df_reset["rule_alert"]

        rule_flagged = rule_alerts != "Normal"
        ml_flagged = pd.Series(
            [cls.strip().upper() != "BENIGN" for cls in decoded_classes],
            index=df_reset.index,
        )

        any_flagged = rule_flagged | ml_flagged
        flagged_indices = df_reset.index[any_flagged].tolist()

        # ------------------------------------------------------------------
        # Step 4: Build alert records (Requirements 5.2, 5.3, 5.4)
        # ------------------------------------------------------------------
        detected_at_ts: str = datetime.now(timezone.utc).isoformat()

        records = []
        for i in flagged_indices:
            row = df_reset.iloc[i]
            is_rule = bool(rule_flagged.iloc[i])
            is_ml   = bool(ml_flagged.iloc[i])

            # detection_method (Requirement 5.4)
            if is_rule and is_ml:
                detection_method = "Both"
            elif is_rule:
                detection_method = "Rule"
            else:
                detection_method = "ML"

            # attack_type:
            #   For ML-flagged flows (including Both) use the ML-decoded class name —
            #   it carries the specific attack category needed for severity mapping.
            #   For Rule-only flows use the rule label.
            if is_ml:
                attack_type = str(decoded_classes[i])
            else:
                attack_type = str(row["rule_alert"])

            # rule_alert for severity (keep the original rule label even for Both)
            rule_alert_val = str(row["rule_alert"])

            severity = _assign_severity(attack_type, rule_alert_val)

            # Metadata fields — read from df columns; null if absent or NaN
            timestamp_val = _safe_meta(row, "Timestamp")
            source_ip     = _safe_meta(row, "Source IP")
            dest_ip       = _safe_meta(row, "Destination IP")
            dest_port     = _safe_meta(row, "Destination Port")

            records.append({
                "timestamp":        timestamp_val,
                "detected_at":      detected_at_ts,
                "source_ip":        source_ip,
                "destination_ip":   dest_ip,
                "destination_port": dest_port,
                "attack_type":      attack_type,
                "severity":         severity,
                "detection_method": detection_method,
            })

        alerts_df = pd.DataFrame(records, columns=ALERT_COLUMNS)

        # ------------------------------------------------------------------
        # Step 5: No-alert path (Requirement 5.7)
        # ------------------------------------------------------------------
        if alerts_df.empty:
            logger.info("No threats detected in this batch")

        # ------------------------------------------------------------------
        # Step 6: Append to reports/alerts.csv (Requirements 5.5, 5.7)
        # ------------------------------------------------------------------
        reports_dir = os.path.abspath(config.REPORTS_DIR)
        os.makedirs(reports_dir, exist_ok=True)
        alerts_path = os.path.join(reports_dir, "alerts.csv")

        try:
            if alerts_df.empty:
                # No new alerts this run.
                # Only touch the file if it does not exist or is empty —
                # never truncate a file that already holds previous alert rows.
                # This preserves Property 14 (append-only across pipeline runs)
                # while still satisfying Req 5.7's intent of ensuring the file
                # and its headers exist for the first run.
                file_missing_or_empty = (
                    not os.path.exists(alerts_path)
                    or os.path.getsize(alerts_path) == 0
                )
                if file_missing_or_empty:
                    pd.DataFrame(columns=ALERT_COLUMNS).to_csv(
                        alerts_path, index=False
                    )
                # If the file already has content (prior alerts), leave it untouched.
            else:
                file_exists = os.path.exists(alerts_path)
                # Append without header if file already exists and is non-empty
                write_header = not file_exists or os.path.getsize(alerts_path) == 0
                alerts_df.to_csv(
                    alerts_path,
                    mode="a",
                    index=False,
                    header=write_header,
                )
        except OSError as exc:
            raise IOError(
                f"Failed to write alerts CSV to '{alerts_path}': {exc}"
            ) from exc

        # ------------------------------------------------------------------
        # Step 7: Write alert_summary.json (Requirement 5.6)
        # ------------------------------------------------------------------
        summary_path = os.path.join(reports_dir, "alert_summary.json")
        try:
            summary: dict = {}
            if not alerts_df.empty:
                for severity_key, group in alerts_df.groupby("severity"):
                    summary[severity_key] = (
                        group["attack_type"].value_counts().to_dict()
                    )
            with open(summary_path, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=2)
        except OSError as exc:
            raise IOError(
                f"Failed to write alert summary to '{summary_path}': {exc}"
            ) from exc

        logger.info(
            "Alert_Manager: %d alert(s) produced; appended to %s",
            len(alerts_df), alerts_path,
        )

        return alerts_df


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _safe_meta(row: pd.Series, col: str):
    """
    Return the value of *col* from *row*, or None if the column is absent
    or the value is NaN.

    Parameters:
        row (pd.Series): A single DataFrame row.
        col (str):       Column name to retrieve.

    Returns:
        The cell value, or None if missing/NaN.
    """
    if col not in row.index:
        return None
    val = row[col]
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return val
