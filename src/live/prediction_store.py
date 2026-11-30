# prediction_store.py - Tracks ML predictions and prevents duplicate output.
#
# Prediction_Store keeps a dict of (flow_key, model_name) -> last_predicted_at.
# A flow+model pair is "fresh" if it was predicted within cooldown_s seconds.
# This prevents the main render loop from showing identical predictions every
# 2 seconds for a long-lived flow.
#
# When a flow disappears from the snapshot (expired), its entry is eventually
# purged by the prune() call to avoid unbounded memory growth.

import logging
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Set, Tuple

from src.live.inference import Prediction

logger = logging.getLogger(__name__)

# (flow_key, model_name) -> unix timestamp of last prediction
_StoreKey = Tuple[tuple, str]


class Prediction_Store:
    """
    Deduplicates live ML predictions so each flow is reported at most once
    per cooldown period per model.

    Parameters:
        cooldown_s  -- minimum seconds between repeated predictions for the
                       same flow+model pair (default: 30 s).
        max_entries -- hard cap on tracked entries; oldest are purged when
                       exceeded (default: 50_000).
    """

    def __init__(self, cooldown_s: float = 30.0, max_entries: int = 50_000) -> None:
        self._cooldown_s = cooldown_s
        self._max_entries = max_entries
        self._last_seen: Dict[_StoreKey, float] = {}  # -> unix timestamp

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def filter_new(self, predictions: List[Prediction]) -> List[Prediction]:
        """
        Return only predictions not seen within the cooldown window.
        Updates internal state for returned predictions.
        """
        now = time.time()
        fresh: List[Prediction] = []
        for pred in predictions:
            key: _StoreKey = (pred.flow_key, pred.model_name)
            last = self._last_seen.get(key, 0.0)
            if (now - last) >= self._cooldown_s:
                fresh.append(pred)
                self._last_seen[key] = now

        if len(self._last_seen) > self._max_entries:
            self._prune_oldest()

        return fresh

    def prune(self, active_flow_keys: Optional[Set[tuple]] = None) -> None:
        """
        Remove entries for flows that are no longer active (optional) and
        entries older than 10x cooldown regardless.

        Parameters:
            active_flow_keys -- set of flow keys currently in the snapshot;
                                if provided, entries for absent flows are removed.
        """
        cutoff = time.time() - self._cooldown_s * 10
        to_del = [k for k, ts in self._last_seen.items() if ts < cutoff]
        if active_flow_keys is not None:
            to_del += [k for k in self._last_seen if k[0] not in active_flow_keys]
        for k in set(to_del):
            self._last_seen.pop(k, None)
        if to_del:
            logger.debug("Prediction_Store pruned %d stale entries", len(set(to_del)))

    def total_tracked(self) -> int:
        return len(self._last_seen)

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _prune_oldest(self) -> None:
        """Remove the oldest half of entries when max_entries is exceeded."""
        sorted_keys = sorted(self._last_seen, key=lambda k: self._last_seen[k])
        half = len(sorted_keys) // 2
        for k in sorted_keys[:half]:
            del self._last_seen[k]
        logger.warning(
            "Prediction_Store: evicted %d entries (max_entries=%d)",
            half, self._max_entries,
        )
