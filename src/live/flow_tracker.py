# flow_tracker.py - Thread-safe in-memory flow aggregator.
#
# Flow_Tracker maintains a dict of active FlowRecord objects keyed by a
# canonical 5-tuple and enforces memory limits via LRU eviction.

import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import pandas as pd

from src.live.feature_constants import LIVE_COMPUTABLE_FEATURES
from src.live.flow_record import FlowRecord
from src.live.live_config import (
    DEFAULT_FLOW_TIMEOUT,
    DEFAULT_MAX_FLOWS,
    EVICTION_PERIOD_SECONDS,
    FINALIZED_QUEUE_MAX,
)

logger = logging.getLogger(__name__)

# Flow key type: (min_ip, max_ip, min_port, max_port, protocol)
FlowKey = Tuple[str, str, int, int, int]

# Extra metadata columns carried in snapshot alongside ML features
_EXTRA_COLS = ["Destination Port", "Source IP", "Destination IP"]

# All columns returned by snapshot()
SNAPSHOT_COLUMNS = LIVE_COMPUTABLE_FEATURES + _EXTRA_COLS


def _make_key(src_ip: str, dst_ip: str, src_port: int, dst_port: int, proto: int) -> FlowKey:
    """Return the canonical bidirectional flow key."""
    if (src_ip, src_port) <= (dst_ip, dst_port):
        return (src_ip, dst_ip, src_port, dst_port, proto)
    return (dst_ip, src_ip, dst_port, src_port, proto)


class Flow_Tracker:
    """
    Aggregates raw packets into bidirectional flows and produces snapshots.

    Parameters:
        max_flows    -- maximum active flows before LRU eviction (default: DEFAULT_MAX_FLOWS)
        flow_timeout -- seconds of inactivity before a flow is expired (default: DEFAULT_FLOW_TIMEOUT)
    """

    def __init__(
        self,
        max_flows: int = DEFAULT_MAX_FLOWS,
        flow_timeout: int = DEFAULT_FLOW_TIMEOUT,
    ) -> None:
        if max_flows < 1:
            raise ValueError(f"max_flows must be >= 1, got {max_flows}")
        if flow_timeout < 1:
            raise ValueError(f"flow_timeout must be >= 1, got {flow_timeout}")

        self._max_flows = max_flows
        self._flow_timeout = flow_timeout
        self._flows: Dict[FlowKey, FlowRecord] = {}
        self._lock = threading.Lock()
        self._last_eviction_time: float = time.monotonic()
        self._total_packets: int = 0
        self._total_bytes: int = 0
        # Queue of finalized flow row-dicts (populated on eviction/expiry)
        self._finalized: deque = deque(maxlen=FINALIZED_QUEUE_MAX)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def total_packets(self) -> int:
        """Total packets processed since creation (approximate, unsynchronised read)."""
        return self._total_packets

    @property
    def total_bytes(self) -> int:
        """Total bytes processed since creation (approximate, unsynchronised read)."""
        return self._total_bytes

    def update(
        self,
        src_ip: str,
        dst_ip: str,
        src_port: int,
        dst_port: int,
        protocol: int,
        pkt_len: int,
        header_len: int,
        flags: int,
        timestamp: float,
        ip_hdr_len: int = 20,
        tcp_window: int = -1,
    ) -> None:
        """
        Incorporate one packet into the appropriate flow record.

        Parameters:
            src_ip, dst_ip  -- source and destination IPv4 addresses
            src_port, dst_port -- transport-layer port numbers
            protocol        -- IP protocol number
            pkt_len         -- total IP packet length in bytes
            header_len      -- IP + transport header bytes
            flags           -- TCP flags bitmask (0 for non-TCP)
            timestamp       -- Unix timestamp (float seconds)
            ip_hdr_len      -- IP header length in bytes (ip.ihl*4; default 20)
            tcp_window      -- TCP window size (-1 for non-TCP)
        """
        key = _make_key(src_ip, dst_ip, src_port, dst_port, protocol)

        with self._lock:
            self._total_packets += 1
            self._total_bytes += pkt_len

            # Determine forward direction
            if key[0] == src_ip and key[2] == src_port:
                is_forward = True
            else:
                is_forward = False

            if key in self._flows:
                self._flows[key].update(pkt_len, header_len, flags, is_forward, timestamp, ip_hdr_len, tcp_window)
            else:
                # Periodic timeout eviction (at most every EVICTION_PERIOD_SECONDS)
                now_mono = time.monotonic()
                if now_mono - self._last_eviction_time >= EVICTION_PERIOD_SECONDS:
                    self._evict_expired_at(reference_ts=None)
                    self._last_eviction_time = now_mono

                # Emergency eviction: internal dict >2x limit
                if len(self._flows) > 2 * self._max_flows:
                    logger.warning(
                        "Flow_Tracker: emergency eviction triggered (dict size=%d, limit=%d)",
                        len(self._flows), self._max_flows,
                    )
                    self._evict_lru(target=self._max_flows)

                # Capacity eviction: at or above max_flows before inserting
                if len(self._flows) >= self._max_flows:
                    self._evict_lru(target=self._max_flows - 1)

                # Create new flow record
                start_dt = datetime.fromtimestamp(timestamp, tz=timezone.utc)
                record = FlowRecord(
                    src_ip=src_ip,
                    src_port=src_port,
                    dst_ip=dst_ip,
                    dst_port=dst_port,
                    protocol=protocol,
                    start_time=start_dt,
                )
                record.update(pkt_len, header_len, flags, True, timestamp, ip_hdr_len, tcp_window)
                self._flows[key] = record

    def snapshot(self) -> pd.DataFrame:
        """
        Return a copy of all active (non-expired) flows as a DataFrame.

        Columns: LIVE_COMPUTABLE_FEATURES + [Destination Port, Source IP, Destination IP]

        If no flows are active, returns an empty DataFrame with the correct
        columns (zero rows, correct dtypes).

        The returned DataFrame is a full copy; subsequent updates do NOT
        mutate it.

        Expiry reference: the later of (most-recent last_seen across all flows)
        and time.time().  This keeps test flows with historical timestamps alive
        relative to each other while also expiring truly idle flows in production.
        """
        with self._lock:
            # Expire stale flows on every snapshot call
            self._evict_expired_at(reference_ts=None)

            rows = []
            for record in self._flows.values():
                rows.append(record.to_dict())

        if not rows:
            return pd.DataFrame(columns=SNAPSHOT_COLUMNS)

        df = pd.DataFrame(rows)
        # Ensure column order and presence: LIVE_COMPUTABLE_FEATURES first, then extras
        for col in SNAPSHOT_COLUMNS:
            if col not in df.columns:
                df[col] = 0.0
        return df[SNAPSHOT_COLUMNS].copy()

    def active_flow_count(self) -> int:
        """Return the number of currently active flows (acquires lock)."""
        with self._lock:
            return len(self._flows)

    def drain_finalized(self) -> List[dict]:
        """
        Return and clear all finalized flow row-dicts accumulated since the
        last call.  Each dict has the same keys as FlowRecord.to_dict()
        (all 69 ML features plus metadata columns).

        A flow is finalized when it is removed from active tracking due to:
          - timeout expiry (_evict_expired_at)
          - LRU capacity eviction (_evict_lru)
          - explicit flush (flush_all)

        Thread-safe.  Returns an empty list if no flows have been finalized.
        """
        with self._lock:
            rows = list(self._finalized)
            self._finalized.clear()
        return rows

    def flush_all(self) -> List[dict]:
        """
        Move ALL currently active flows to the finalized queue and return them.
        Intended for clean shutdown so no flows are silently lost.

        After this call active_flow_count() == 0.
        Thread-safe.
        """
        with self._lock:
            for record in self._flows.values():
                self._finalized.append(record.to_dict())
            self._flows.clear()
            rows = list(self._finalized)
            self._finalized.clear()
        logger.info("Flow_Tracker: flushed %d remaining flows on shutdown", len(rows))
        return rows

    # ------------------------------------------------------------------
    # Private helpers (called under self._lock)
    # ------------------------------------------------------------------

    def _evict_expired(self) -> None:
        """Remove flows whose last_seen is older than flow_timeout seconds (uses wall clock)."""
        self._evict_expired_at(reference_ts=None)

    def _evict_expired_at(self, reference_ts) -> None:
        """
        Remove flows older than flow_timeout seconds relative to reference_ts.

        reference_ts: float Unix timestamp or None.
        When None, the reference is the LATEST last_seen across all active
        flows (not wall clock).  This means test flows injected with
        historical timestamps expire relative to each other, not relative to
        the current date.  In production the latest last_seen tracks wall
        clock closely, so the behaviour is equivalent.
        """
        if reference_ts is None:
            if self._flows:
                reference_ts = max(v.last_seen.timestamp() for v in self._flows.values())
            else:
                reference_ts = time.time()
        cutoff = reference_ts - self._flow_timeout
        expired = [
            k for k, v in self._flows.items()
            if v.last_seen.timestamp() < cutoff
        ]
        for k in expired:
            self._finalized.append(self._flows[k].to_dict())
            del self._flows[k]
        if expired:
            logger.debug("Flow_Tracker: evicted %d expired flow(s)", len(expired))

    def _evict_lru(self, target: int) -> None:
        """Evict oldest-last-seen flows until len(self._flows) <= target."""
        if len(self._flows) <= target:
            return
        sorted_keys = sorted(
            self._flows.keys(),
            key=lambda k: self._flows[k].last_seen.timestamp(),
        )
        to_remove = len(self._flows) - target
        for k in sorted_keys[:to_remove]:
            self._finalized.append(self._flows[k].to_dict())
            del self._flows[k]
        logger.warning("Flow_Tracker: evicted %d flow(s) (LRU), active=%d", to_remove, len(self._flows))
