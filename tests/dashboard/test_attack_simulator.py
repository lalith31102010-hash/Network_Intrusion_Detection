# tests/dashboard/test_attack_simulator.py
# Tests for the five attack simulation functions.
# Each test verifies:
#   1. The rule engine fires the correct label.
#   2. A Detection_Event is returned with correct attributes.
#   3. A SQLite row is written and readable.
# No network traffic is generated.

import sqlite3
import pytest
from src.live.attack_simulator import (
    simulate_port_scan,
    simulate_sensitive_port,
    simulate_high_traffic,
    simulate_high_packet_rate,
    simulate_anomalous_duration,
    _last_written,
)
from src.live.event_store import resolve_db_path


def _clear_dedup():
    """Clear in-memory dedup so tests do not interfere with each other."""
    _last_written.clear()


def _latest_row(label: str):
    con = sqlite3.connect(resolve_db_path())
    row = con.execute(
        "SELECT id,source,label,severity,source_ip,dest_ip FROM detections "
        "WHERE label=? ORDER BY id DESC LIMIT 1",
        (label,)
    ).fetchone()
    con.close()
    return row


# ---------------------------------------------------------------------------
# Simulate Port Scan
# ---------------------------------------------------------------------------

class TestSimulatePortScan:
    def test_returns_success(self):
        _clear_dedup()
        r = simulate_port_scan()
        assert r.success, r.error

    def test_label_correct(self):
        _clear_dedup()
        r = simulate_port_scan()
        assert r.alert_label == "Potential SYN Scan"

    def test_severity_high(self):
        _clear_dedup()
        r = simulate_port_scan()
        assert r.event.severity == "high"

    def test_simulated_ips(self):
        _clear_dedup()
        r = simulate_port_scan()
        assert r.event.source_ip.startswith("192.0.2")
        assert r.event.destination_ip.startswith("192.0.2")

    def test_sqlite_row_written(self):
        _clear_dedup()
        r = simulate_port_scan()
        assert r.sqlite_id is not None
        row = _latest_row("Potential SYN Scan")
        assert row is not None
        assert row[2] == "Potential SYN Scan"

    def test_dedup_suppresses_repeat(self):
        _clear_dedup()
        simulate_port_scan()           # first: written
        r2 = simulate_port_scan()      # second within cooldown: blocked
        assert not r2.success
        assert "wait" in r2.error.lower() or "s" in r2.error


# ---------------------------------------------------------------------------
# Simulate Sensitive Port Access
# ---------------------------------------------------------------------------

class TestSimulateSensitivePort:
    def test_returns_success(self):
        _clear_dedup()
        r = simulate_sensitive_port()
        assert r.success, r.error

    def test_label_correct(self):
        _clear_dedup()
        r = simulate_sensitive_port()
        assert r.alert_label == "Sensitive Port Access"

    def test_severity_low(self):
        _clear_dedup()
        r = simulate_sensitive_port()
        assert r.event.severity == "low"

    def test_sqlite_row_written(self):
        _clear_dedup()
        simulate_sensitive_port()
        row = _latest_row("Sensitive Port Access")
        assert row is not None


# ---------------------------------------------------------------------------
# Simulate High Traffic Volume
# ---------------------------------------------------------------------------

class TestSimulateHighTraffic:
    def test_returns_success(self):
        _clear_dedup()
        r = simulate_high_traffic()
        assert r.success, r.error

    def test_label_correct(self):
        _clear_dedup()
        r = simulate_high_traffic()
        assert r.alert_label == "High Traffic Volume"

    def test_sqlite_row_written(self):
        _clear_dedup()
        simulate_high_traffic()
        row = _latest_row("High Traffic Volume")
        assert row is not None


# ---------------------------------------------------------------------------
# Simulate High Packet Rate
# ---------------------------------------------------------------------------

class TestSimulateHighPacketRate:
    def test_returns_success(self):
        _clear_dedup()
        r = simulate_high_packet_rate()
        assert r.success, r.error

    def test_label_correct(self):
        _clear_dedup()
        r = simulate_high_packet_rate()
        assert r.alert_label == "High Packet Rate"

    def test_sqlite_row_written(self):
        _clear_dedup()
        simulate_high_packet_rate()
        row = _latest_row("High Packet Rate")
        assert row is not None


# ---------------------------------------------------------------------------
# Simulate Anomalous Duration
# ---------------------------------------------------------------------------

class TestSimulateAnomalousDuration:
    def test_returns_success(self):
        _clear_dedup()
        r = simulate_anomalous_duration()
        assert r.success, r.error

    def test_label_correct(self):
        _clear_dedup()
        r = simulate_anomalous_duration()
        assert r.alert_label == "Anomalous Duration"

    def test_sqlite_row_written(self):
        _clear_dedup()
        simulate_anomalous_duration()
        row = _latest_row("Anomalous Duration")
        assert row is not None
