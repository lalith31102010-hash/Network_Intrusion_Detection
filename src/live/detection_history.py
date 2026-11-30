# detection_history.py - Unified detection event structure and bounded history.
#
# Detection_Event is a frozen dataclass that represents one security detection
# regardless of whether it came from the rule engine or an ML model.
# Detection_History is a thread-safe bounded deque of Detection_Event objects.
#
# BENIGN / Normal flows are NOT stored.  Only is_attack=True events are recorded.
#
# Severity mapping (independent of detection source):
#   high   -- DDoS, Bot, Potential SYN Scan
#   medium -- PortScan, High Traffic Volume, High Packet Rate, Anomalous Duration
#   low    -- Sensitive Port Access, any other rule alert
#   none   -- BENIGN / Normal (never stored)
#
# Dashboard integration:
#   Import get_detection_history() from this module to get the process-wide
#   singleton.  Call recent(n) or since(dt) for incremental reads.

import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Severity
# ---------------------------------------------------------------------------

_HIGH_LABELS = frozenset({"DDoS", "Bot", "Potential SYN Scan"})
_MEDIUM_LABELS = frozenset({
    "PortScan", "High Traffic Volume", "High Packet Rate", "Anomalous Duration",
})
_LOW_LABELS = frozenset({"Sensitive Port Access"})

SEVERITY_NONE = "none"
SEVERITY_LOW = "low"
SEVERITY_MEDIUM = "medium"
SEVERITY_HIGH = "high"


def assign_severity(label: str) -> str:
    """
    Map a detection label to a severity level.

    Returns "none" for BENIGN/Normal (caller should not store such events).
    """
    if label in _HIGH_LABELS:
        return SEVERITY_HIGH
    if label in _MEDIUM_LABELS:
        return SEVERITY_MEDIUM
    if label in _LOW_LABELS:
        return SEVERITY_LOW
    # Unknown rule labels default to low; unknown ML labels default to medium
    # (conservative: treat unknown as potentially significant)
    up = label.upper()
    if up in ("BENIGN", "NORMAL"):
        return SEVERITY_NONE
    return SEVERITY_LOW


# ---------------------------------------------------------------------------
# Detection_Event
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Detection_Event:
    """
    One security detection from either the rule engine or an ML model.

    Fields:
        source          -- "ml" or "rule"
        model_name      -- e.g. "random_forest", "decision_tree", "rule_engine"
        label           -- human-readable class or rule name
        is_attack       -- always True (BENIGN events are never stored)
        severity        -- "high" | "medium" | "low"
        flow_key        -- canonical 5-tuple (src_ip, dst_ip, src_port, dst_port, proto)
        detected_at     -- UTC datetime of detection
        source_ip       -- originating IP address
        destination_ip  -- destination IP address
        destination_port-- destination port number
        protocol        -- IP protocol number (6=TCP, 17=UDP, etc.)
        total_packets   -- total packet count at time of detection
        flow_duration_us-- flow duration in microseconds
        class_code      -- integer class code (ML only; None for rule events)
        rule_name       -- rule label (rule-engine only; None for ML events)
    """
    source: str
    model_name: str
    label: str
    is_attack: bool
    severity: str
    flow_key: tuple
    detected_at: datetime
    source_ip: str
    destination_ip: str
    destination_port: int
    protocol: int
    total_packets: int
    flow_duration_us: float
    class_code: Optional[int] = None
    rule_name: Optional[str] = None


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------

def event_from_ml(prediction, flow_row: dict) -> Optional["Detection_Event"]:
    """
    Build a Detection_Event from a Prediction and the corresponding flow row-dict.

    Returns None for BENIGN predictions (they are not security events).

    Parameters:
        prediction -- src.live.inference.Prediction instance
        flow_row   -- dict from FlowRecord.to_dict() with flow metadata
    """
    if not prediction.is_attack:
        return None

    severity = assign_severity(prediction.label)
    if severity == SEVERITY_NONE:
        return None

    src_ip, dst_ip, src_port, dst_port, proto = prediction.flow_key
    total = int(flow_row.get("Total Fwd Packets", 0)) + \
            int(flow_row.get("Total Backward Packets", 0))
    duration = float(flow_row.get("Flow Duration", 0.0))

    return Detection_Event(
        source="ml",
        model_name=prediction.model_name,
        label=prediction.label,
        is_attack=True,
        severity=severity,
        flow_key=prediction.flow_key,
        detected_at=prediction.predicted_at,
        source_ip=str(src_ip),
        destination_ip=str(dst_ip),
        destination_port=int(dst_port),
        protocol=int(proto),
        total_packets=total,
        flow_duration_us=duration,
        class_code=prediction.class_code,
        rule_name=None,
    )


def event_from_rule(rule_label: str, flow_row: dict) -> Optional["Detection_Event"]:
    """
    Build a Detection_Event from a rule-engine label and flow row-dict.

    Returns None for "Normal" flows.

    Parameters:
        rule_label -- value from the rule_alert column (e.g. "High Traffic Volume")
        flow_row   -- dict from Flow_Tracker snapshot row or FlowRecord.to_dict()
    """
    if rule_label == "Normal":
        return None

    severity = assign_severity(rule_label)
    if severity == SEVERITY_NONE:
        return None

    src_ip = str(flow_row.get("Source IP", "?"))
    dst_ip = str(flow_row.get("Destination IP", "?"))
    src_port = int(flow_row.get("Source Port", 0))
    dst_port = int(flow_row.get("Destination Port", 0))
    proto = int(flow_row.get("Protocol", 0))
    total = int(flow_row.get("Total Fwd Packets", 0)) + \
            int(flow_row.get("Total Backward Packets", 0))
    duration = float(flow_row.get("Flow Duration", 0.0))
    flow_key = (src_ip, dst_ip, src_port, dst_port, proto)

    return Detection_Event(
        source="rule",
        model_name="rule_engine",
        label=rule_label,
        is_attack=True,
        severity=severity,
        flow_key=flow_key,
        detected_at=datetime.now(timezone.utc),
        source_ip=src_ip,
        destination_ip=dst_ip,
        destination_port=dst_port,
        protocol=proto,
        total_packets=total,
        flow_duration_us=duration,
        class_code=None,
        rule_name=rule_label,
    )


# ---------------------------------------------------------------------------
# Detection_History
# ---------------------------------------------------------------------------

class Detection_History:
    """
    Thread-safe bounded history of Detection_Event objects.

    Only attack events (is_attack=True) are stored.  BENIGN/Normal events
    are silently ignored.

    Parameters:
        max_events  -- maximum stored events; oldest are dropped when full.
    """

    def __init__(self, max_events: int = 1000) -> None:
        if max_events < 1:
            raise ValueError(f"max_events must be >= 1, got {max_events}")
        self._max_events = max_events
        self._events: deque = deque(maxlen=max_events)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def append(self, event: Detection_Event) -> None:
        """
        Add one detection event to the history.

        BENIGN events (is_attack=False) are silently discarded.
        Thread-safe.
        """
        if not event.is_attack:
            return
        with self._lock:
            self._events.append(event)

    def extend(self, events: Iterable[Detection_Event]) -> None:
        """Add multiple events; BENIGN events are silently discarded."""
        with self._lock:
            for event in events:
                if event.is_attack:
                    self._events.append(event)

    # ------------------------------------------------------------------
    # Read (all return copies)
    # ------------------------------------------------------------------

    def recent(self, n: int = 100) -> List[Detection_Event]:
        """Return the n most recent events (or all if fewer than n exist)."""
        with self._lock:
            events = list(self._events)
        return events[-n:] if len(events) > n else events

    def all_events(self) -> List[Detection_Event]:
        """Return all stored events."""
        with self._lock:
            return list(self._events)

    def since(self, after: datetime) -> List[Detection_Event]:
        """Return events with detected_at > after (for incremental dashboard reads)."""
        with self._lock:
            return [e for e in self._events if e.detected_at > after]

    def attacks_only(self) -> List[Detection_Event]:
        """Return all stored events (all are attacks by construction)."""
        return self.all_events()

    def by_source(self, source: str) -> List[Detection_Event]:
        """Return events filtered by source ('ml' or 'rule')."""
        with self._lock:
            return [e for e in self._events if e.source == source]

    def by_severity(self, severity: str) -> List[Detection_Event]:
        """Return events filtered by severity ('high', 'medium', 'low')."""
        with self._lock:
            return [e for e in self._events if e.severity == severity]

    def total_count(self) -> int:
        """Current number of stored events."""
        with self._lock:
            return len(self._events)

    def clear(self) -> None:
        """Remove all stored events."""
        with self._lock:
            self._events.clear()


# ---------------------------------------------------------------------------
# Process-wide singleton
# ---------------------------------------------------------------------------

_singleton: Optional[Detection_History] = None
_singleton_lock = threading.Lock()


def get_detection_history(max_events: int = 1000) -> Detection_History:
    """
    Return the process-wide Detection_History singleton.

    On first call, creates it with max_events capacity.
    Subsequent calls return the same instance regardless of max_events.

    Usage from a future dashboard page::

        from src.live.detection_history import get_detection_history
        history = get_detection_history()
        recent = history.recent(50)
    """
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = Detection_History(max_events=max_events)
    return _singleton


def reset_singleton() -> None:
    """Reset the singleton (for testing only)."""
    global _singleton
    with _singleton_lock:
        _singleton = None
