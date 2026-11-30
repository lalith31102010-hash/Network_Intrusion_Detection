# attack_simulator.py
# Generates synthetic flow data, runs it through the live rule engine,
# and persists detections via the existing event-store pipeline.
# Used exclusively by the Attack Simulation dashboard panel.
#
# SAFETY:
#   - No real network packets are sent.
#   - All synthetic flows use TEST-NET addresses (192.0.2.x, RFC 5737).
#   - Thresholds are read from src.config; nothing is hardcoded.
#   - The rule engine and event store are imported read-only.

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

import src.config as config
from src.live.detection_history import Detection_Event, event_from_rule
from src.live.event_store import Live_Event_Store
from src.live.flow_tracker import SNAPSHOT_COLUMNS
from src.live.live_rule_engine import Live_Rule_Engine

# RFC 5737 TEST-NET addresses — unroutable, clearly synthetic
_SRC_IP = "192.0.2.100"   # simulated attacker
_DST_IP = "192.0.2.1"    # simulated target

# Dedup: same (scenario, minute) is only written once
_last_written: dict[str, float] = {}
_DEDUP_SECONDS = 30.0


@dataclass(frozen=True)
class SimResult:
    success: bool
    alert_label: str
    event: Optional[Detection_Event]
    sqlite_id: Optional[int]
    error: str


def _base_row(src_port: int, dst_port: int, proto: int = 6) -> dict:
    """Return a minimal valid flow row with all SNAPSHOT_COLUMNS zeroed."""
    row = {col: 0.0 for col in SNAPSHOT_COLUMNS}
    row.update({
        "Source IP":        _SRC_IP,
        "Destination IP":   _DST_IP,
        "Source Port":      float(src_port),
        "Destination Port": float(dst_port),
        "Protocol":         float(proto),
    })
    return row


def _run(scenario: str, row: dict) -> SimResult:
    """Pass a synthetic flow through the rule engine and event store."""
    # Per-scenario dedup
    now_mono = time.monotonic()
    last = _last_written.get(scenario, 0.0)
    if (now_mono - last) < _DEDUP_SECONDS:
        return SimResult(False, "", None, None,
                         f"Please wait {int(_DEDUP_SECONDS - (now_mono - last))}s before simulating again.")

    try:
        engine = Live_Rule_Engine()
        df = pd.DataFrame([row])
        result = engine.analyze(df)
        alert = str(result.iloc[0]["rule_alert"])

        if alert == "Normal":
            return SimResult(False, alert, None, None,
                             "Rule did not fire. Check flow values.")

        evt = event_from_rule(alert, row)
        if evt is None:
            return SimResult(False, alert, None, None,
                             "event_from_rule returned None.")

        store = Live_Event_Store()
        store.initialize()
        store._rule_last_written.clear()   # bypass store-level dedup for simulation
        store.write_event(evt)
        _last_written[scenario] = time.monotonic()

        # Read back the new row ID
        import sqlite3
        from src.live.event_store import resolve_db_path
        con = sqlite3.connect(resolve_db_path())
        row_db = con.execute(
            "SELECT id FROM detections WHERE label=? ORDER BY id DESC LIMIT 1",
            (alert,)
        ).fetchone()
        con.close()
        sql_id = row_db[0] if row_db else None

        return SimResult(True, alert, evt, sql_id, "")

    except Exception as exc:
        return SimResult(False, "", None, None, str(exc))


# ---------------------------------------------------------------------------
# Five public simulation functions
# ---------------------------------------------------------------------------

def simulate_port_scan() -> SimResult:
    """
    Potential SYN Scan:
      SYN Flag Count > SYN_FLAG_THRESHOLD (5)
      AND Flow Duration < SHORT_DURATION_THRESHOLD (500,000 µs)
    """
    row = _base_row(src_port=50001, dst_port=19999)
    row.update({
        "SYN Flag Count":  float(config.SYN_FLAG_THRESHOLD + 2),   # 7
        "Flow Duration":   float(config.SHORT_DURATION_THRESHOLD - 150000),  # 350,000 µs
        "Total Fwd Packets": 7.0,
        "Fwd Packets/s":   7.0 / (350000 / 1e6),
    })
    return _run("port_scan", row)


def simulate_sensitive_port() -> SimResult:
    """
    Sensitive Port Access:
      Destination Port ∈ {22, 23, 445, 3389}
    """
    row = _base_row(src_port=50002, dst_port=22)   # SSH port
    row.update({
        "Total Fwd Packets": 1.0,
        "Flow Duration":     1.0,
    })
    return _run("sensitive_port", row)


def simulate_high_traffic() -> SimResult:
    """
    High Traffic Volume:
      Flow Bytes/s > HIGH_TRAFFIC_BYTES_PER_SEC (1,000,000)
    """
    row = _base_row(src_port=50003, dst_port=19998, proto=17)
    bps = float(config.HIGH_TRAFFIC_BYTES_PER_SEC * 4)   # 4 MB/s >> threshold
    row.update({
        "Flow Bytes/s":       bps,
        "Total Fwd Packets":  300.0,
        "Flow Duration":      450000.0 / bps * 1e6,       # consistent duration
    })
    return _run("high_traffic", row)


def simulate_high_packet_rate() -> SimResult:
    """
    High Packet Rate:
      Fwd Packets/s > HIGH_PACKET_RATE (10,000)
    """
    pkts_per_s = float(config.HIGH_PACKET_RATE * 1.5)   # 15,000 pkt/s
    row = _base_row(src_port=50004, dst_port=19997, proto=17)
    row.update({
        "Fwd Packets/s":      pkts_per_s,
        "Total Fwd Packets":  500.0,
        "Flow Duration":      500.0 / pkts_per_s * 1e6,
    })
    return _run("high_packet_rate", row)


def simulate_anomalous_duration() -> SimResult:
    """
    Anomalous Duration:
      Flow Duration > MAX_FLOW_DURATION (120,000,000 µs = 120 s)
    """
    dur = float(config.MAX_FLOW_DURATION + 5_000_000)   # 125 s
    row = _base_row(src_port=50005, dst_port=19996)
    row.update({
        "Flow Duration":        dur,
        "Total Fwd Packets":    10.0,
        "Total Backward Packets": 8.0,
        "Flow Bytes/s":         1200.0,
        "Fwd Packets/s":        10.0 / (dur / 1e6),
        "Bwd Packets/s":        8.0  / (dur / 1e6),
    })
    return _run("anomalous_duration", row)
