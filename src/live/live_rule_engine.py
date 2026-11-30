# live_rule_engine.py - Thin wrapper around Rule_Engine for live flows.
#
# Live_Rule_Engine.analyze() takes a Flow Snapshot DataFrame produced by
# Flow_Tracker.snapshot(), zero-pads any columns required by Rule_Engine
# that are absent from the snapshot, and returns the DataFrame with a
# rule_alert column appended.
#
# Key design decisions:
#   - The original snapshot DataFrame is NEVER modified (a working copy is used).
#   - Destination Port is a metadata column present in every snapshot; it is
#     used directly by the rule engine without fabrication.
#   - The six Rule_Engine columns (config.RULE_ENGINE_COLUMNS) are all
#     live-computable, so zero-padding should be rare in practice.
#   - src.config.RULE_ENGINE_COLUMNS is read at import time; a missing import
#     causes an immediate ImportError with a clear message.
#   - No ML model files are loaded or referenced.

import logging
from typing import List

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Import Rule_Engine columns from the existing pipeline config
# ---------------------------------------------------------------------------
try:
    from src.config import RULE_ENGINE_COLUMNS as _RULE_ENGINE_COLUMNS
except ImportError as _exc:
    raise ImportError(
        "Live_Rule_Engine requires src.config.RULE_ENGINE_COLUMNS. "
        "Ensure the src package is on PYTHONPATH."
    ) from _exc

try:
    from src.detection.rule_engine import Rule_Engine as _Rule_Engine
except ImportError as _exc:
    raise ImportError(
        "Live_Rule_Engine requires src.detection.rule_engine.Rule_Engine. "
        "Ensure the src package is on PYTHONPATH."
    ) from _exc


# ---------------------------------------------------------------------------
# Live_Rule_Engine
# ---------------------------------------------------------------------------

class Live_Rule_Engine:
    """
    Applies the existing Rule_Engine to a live Flow Snapshot.

    Usage::

        engine = Live_Rule_Engine()
        df_with_alerts = engine.analyze(snapshot_df)
    """

    def __init__(self) -> None:
        self._rule_engine = _Rule_Engine()

    def analyze(self, snapshot: pd.DataFrame) -> pd.DataFrame:
        """
        Apply rule-based detection to a Flow Snapshot DataFrame.

        Parameters:
            snapshot -- DataFrame produced by Flow_Tracker.snapshot().
                        Must contain LIVE_COMPUTABLE_FEATURES columns plus
                        metadata columns (Destination Port, Source IP,
                        Destination IP).

        Returns:
            A new DataFrame identical to snapshot with a rule_alert column
            appended (string labels; "Normal" for unmatched flows).
            The original snapshot is not modified.
            Returns an empty DataFrame (with rule_alert column) for
            zero-row input.

        Notes:
            Missing Rule_Engine columns are filled with 0.0 on a working copy
            and a WARNING is logged listing each substituted column.
            Existing rule_alert column is overwritten.
        """
        # --- Handle zero-row input -----------------------------------------
        if snapshot.empty:
            result = snapshot.copy()
            result["rule_alert"] = pd.Series(dtype=object)
            return result

        # --- Work on a copy; never mutate caller's DataFrame ---------------
        working = snapshot.copy()

        # --- Zero-pad missing Rule_Engine columns --------------------------
        missing: List[str] = [
            col for col in _RULE_ENGINE_COLUMNS if col not in working.columns
        ]
        if missing:
            logger.warning(
                "Live_Rule_Engine: substituting 0.0 for missing column(s): %s",
                missing,
            )
            for col in missing:
                working[col] = 0.0

        # --- Apply existing Rule_Engine ------------------------------------
        result = self._rule_engine.apply_rules(working)

        # --- Overwrite pre-existing rule_alert if snapshot had one ---------
        # apply_rules always adds the column, so this is handled automatically.

        return result
