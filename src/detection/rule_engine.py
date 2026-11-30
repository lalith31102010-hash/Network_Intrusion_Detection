"""
Rule_Engine module for the NIDS pipeline.

Applies five threshold/signature-based detection rules in a fixed priority
order to a test-set DataFrame, adds a ``rule_alert`` column to a copy of
that DataFrame, and returns the copy.  The original DataFrame is never
modified (Requirements 4.7, 4.9; design Property 10).

Rule evaluation order (Requirements 4.2–4.6, 4.8):
  1. Anomalous Duration      – Flow Duration < 0 OR > MAX_FLOW_DURATION
  2. High Traffic Volume     – Flow Bytes/s  > HIGH_TRAFFIC_BYTES_PER_SEC
  3. High Packet Rate        – Fwd Packets/s OR Bwd Packets/s > HIGH_PACKET_RATE
  4. Potential SYN Scan      – SYN Flag Count > SYN_FLAG_THRESHOLD
                               AND Flow Duration < SHORT_DURATION_THRESHOLD
  5. Sensitive Port Access   – Destination Port in SENSITIVE_PORTS

For flows that match no rule, ``rule_alert`` is ``"Normal"``.
When multiple rules match a single flow, the lowest-numbered rule wins
(first-match priority).

All threshold values are read from ``src.config`` — no inline literals
are used (Requirement 10.4).
"""

import logging
from typing import List

import numpy as np
import pandas as pd

import src.config as config

logger = logging.getLogger(__name__)


class Rule_Engine:
    """Applies fixed-priority threshold rules to a test-set DataFrame."""

    def apply_rules(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies five threshold/signature rules in fixed priority order.
        Returns a NEW DataFrame identical to input plus a ``rule_alert`` column.

        The input DataFrame must contain only the test-set flow records
        (i.e., raw_df.iloc[test_indices]) so that rule alerts are evaluated
        on the same flows as the ML predictions.

        Parameters:
            df (pd.DataFrame): Test-set DataFrame containing the required
                CIC-IDS2017 feature columns (see config.RULE_ENGINE_COLUMNS).

        Returns:
            pd.DataFrame: Copy of ``df`` with a ``rule_alert`` column appended.
                Unflagged flows have ``rule_alert == "Normal"``.

        Raises:
            KeyError: If any required feature column is absent from ``df``.
                The message lists all missing column names.
        """
        # ------------------------------------------------------------------
        # Step 1: Validate required columns are present — before any rule
        #         evaluation (Requirement 4.9)
        # ------------------------------------------------------------------
        missing: List[str] = [
            col for col in config.RULE_ENGINE_COLUMNS if col not in df.columns
        ]
        if missing:
            raise KeyError(
                f"Required Rule_Engine column(s) missing from DataFrame: {missing}"
            )

        # ------------------------------------------------------------------
        # Step 2: Work on a copy so the original is never mutated
        #         (Requirement 4.7, design Property 10)
        # ------------------------------------------------------------------
        result = df.copy()

        # ------------------------------------------------------------------
        # Step 3: Initialise every row as "Normal"; rules will overwrite in
        #         priority order (first-match wins, Requirement 4.8).
        #
        #         Implementation strategy: build boolean masks for each rule,
        #         then assign labels from LOWEST priority (5) to HIGHEST (1)
        #         so that higher-priority labels overwrite lower ones.
        #         This guarantees that when multiple rules fire on the same
        #         row, rule 1 is the final winner — without any branching per
        #         row, which keeps the code vectorised and fast.
        # ------------------------------------------------------------------
        rule_alert = pd.Series("Normal", index=result.index, dtype=object)

        # -- Rule 5: Sensitive Port Access (Requirement 4.6) ---------------
        mask_rule5 = result["Destination Port"].isin(config.SENSITIVE_PORTS)
        rule_alert[mask_rule5] = "Sensitive Port Access"

        # -- Rule 4: Potential SYN Scan (Requirement 4.5) ------------------
        mask_rule4 = (
            (result["SYN Flag Count"] > config.SYN_FLAG_THRESHOLD) &
            (result["Flow Duration"] < config.SHORT_DURATION_THRESHOLD)
        )
        rule_alert[mask_rule4] = "Potential SYN Scan"

        # -- Rule 3: High Packet Rate (Requirement 4.4) --------------------
        mask_rule3 = (
            (result["Fwd Packets/s"] > config.HIGH_PACKET_RATE) |
            (result["Bwd Packets/s"] > config.HIGH_PACKET_RATE)
        )
        rule_alert[mask_rule3] = "High Packet Rate"

        # -- Rule 2: High Traffic Volume (Requirement 4.3) -----------------
        mask_rule2 = result["Flow Bytes/s"] > config.HIGH_TRAFFIC_BYTES_PER_SEC
        rule_alert[mask_rule2] = "High Traffic Volume"

        # -- Rule 1: Anomalous Duration (Requirement 4.2) ------------------
        mask_rule1 = (
            (result["Flow Duration"] < 0) |
            (result["Flow Duration"] > config.MAX_FLOW_DURATION)
        )
        rule_alert[mask_rule1] = "Anomalous Duration"

        # ------------------------------------------------------------------
        # Step 4: Attach the computed column and return the new DataFrame
        # ------------------------------------------------------------------
        result["rule_alert"] = rule_alert

        n_flagged = int((rule_alert != "Normal").sum())
        logger.info(
            "Rule_Engine: %d / %d flows flagged.", n_flagged, len(result)
        )

        return result
