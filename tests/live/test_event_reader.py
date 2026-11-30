# tests/live/test_event_reader.py

import os
import sqlite3
import time
import pytest
import tempfile
from datetime import datetime, timezone, timedelta

from src.live.event_reader import Live_Event_Reader
from src.live.event_store import Live_Event_Store
from src.live.detection_history import (
    Detection_Event, event_from_rule,
    SEVERITY_HIGH, SEVERITY_MEDIUM, SEVERITY_LOW,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_NOW = datetime.now(timezone.utc)

def _store_and_reader(tmp_path):
    db = str(tmp_path / "test.db")
    store = Live_Event_Store(db_path=db)
    store.initialize()
    reader = Live_Event_Reader(db_path=db)
    return store, reader

def _insert_event(store, label="DDoS", source="ml", severity=SEVERITY_HIGH):
    evt = Detection_Event(
        source=source, model_name="random_forest" if source=="ml" else "rule_engine",
        label=label, is_attack=True, severity=severity,
        flow_key=("1.1.1.1","2.2.2.2",1000,80,6), detected_at=_NOW,
        source_ip="1.1.1.1", destination_ip="2.2.2.2",
        destination_port=80, protocol=6,
        total_packets=15, flow_duration_us=1_000_000.0,
    )
    # Bypass dedup for test insertions
    store._insert(evt)


# ---------------------------------------------------------------------------
# db_exists
# ---------------------------------------------------------------------------

class TestDbExists:

    def test_false_when_missing(self, tmp_path):
        r = Live_Event_Reader(db_path=str(tmp_path / "nonexistent.db"))
        assert r.db_exists() is False

    def test_true_when_present(self, tmp_path):
        store, reader = _store_and_reader(tmp_path)
        assert reader.db_exists() is True


# ---------------------------------------------------------------------------
# get_capture_status
# ---------------------------------------------------------------------------

class TestGetCaptureStatus:

    def test_returns_none_when_db_missing(self, tmp_path):
        r = Live_Event_Reader(db_path=str(tmp_path / "none.db"))
        assert r.get_capture_status() is None

    def test_returns_none_when_no_status_row(self, tmp_path):
        store, reader = _store_and_reader(tmp_path)
        assert reader.get_capture_status() is None

    def test_returns_status_dict(self, tmp_path):
        store, reader = _store_and_reader(tmp_path)
        store.update_status("WiFi", 100, 50000, 5, is_running=True)
        status = reader.get_capture_status()
        assert status is not None
        assert status["total_packets"] == 100
        assert status["interface"] == "WiFi"
        assert status["is_running"] == 1

    def test_not_stale_when_recently_updated(self, tmp_path):
        store, reader = _store_and_reader(tmp_path)
        store.update_status("WiFi", 100, 50000, 5, is_running=True)
        status = reader.get_capture_status()
        assert status["is_stale"] is False

    def test_stale_when_last_updated_old(self, tmp_path):
        store, reader = _store_and_reader(tmp_path)
        # Manually insert a status row with old last_updated
        old_ts = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
        con = sqlite3.connect(store._db_path)
        con.execute(
            "INSERT INTO capture_status (id, started_at, last_updated, interface, "
            "total_packets, total_bytes, active_flows, is_running) "
            "VALUES (1, ?, ?, 'WiFi', 100, 50000, 5, 1)",
            (old_ts, old_ts)
        )
        con.commit(); con.close()
        status = reader.get_capture_status()
        assert status["is_stale"] is True

    def test_stopped_not_stale_even_if_old(self, tmp_path):
        store, reader = _store_and_reader(tmp_path)
        old_ts = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
        con = sqlite3.connect(store._db_path)
        con.execute(
            "INSERT INTO capture_status (id, started_at, last_updated, interface, "
            "total_packets, total_bytes, active_flows, is_running) "
            "VALUES (1, ?, ?, 'WiFi', 100, 50000, 0, 0)",
            (old_ts, old_ts)
        )
        con.commit(); con.close()
        status = reader.get_capture_status()
        # is_running=0 -> not stale (clean stop)
        assert status["is_stale"] is False

    def test_is_monitor_running_true(self, tmp_path):
        store, reader = _store_and_reader(tmp_path)
        store.update_status("WiFi", 100, 50000, 5, is_running=True)
        assert reader.is_monitor_running() is True

    def test_is_monitor_running_false_when_stopped(self, tmp_path):
        store, reader = _store_and_reader(tmp_path)
        store.update_status("WiFi", 100, 50000, 5, is_running=False)
        assert reader.is_monitor_running() is False

    def test_is_monitor_running_false_when_missing(self, tmp_path):
        r = Live_Event_Reader(db_path=str(tmp_path / "none.db"))
        assert r.is_monitor_running() is False


# ---------------------------------------------------------------------------
# get_recent_detections
# ---------------------------------------------------------------------------

class TestGetRecentDetections:

    def test_empty_when_db_missing(self, tmp_path):
        r = Live_Event_Reader(db_path=str(tmp_path / "none.db"))
        assert r.get_recent_detections() == []

    def test_empty_when_no_rows(self, tmp_path):
        _, reader = _store_and_reader(tmp_path)
        assert reader.get_recent_detections() == []

    def test_returns_rows(self, tmp_path):
        store, reader = _store_and_reader(tmp_path)
        _insert_event(store, "DDoS")
        rows = reader.get_recent_detections()
        assert len(rows) == 1
        assert rows[0]["label"] == "DDoS"

    def test_limit_respected(self, tmp_path):
        store, reader = _store_and_reader(tmp_path)
        for i in range(10):
            _insert_event(store, f"Event{i}")
        rows = reader.get_recent_detections(limit=5)
        assert len(rows) == 5

    def test_newest_first(self, tmp_path):
        store, reader = _store_and_reader(tmp_path)
        for i in range(3):
            _insert_event(store, f"Event{i}")
        rows = reader.get_recent_detections()
        ids = [r["id"] for r in rows]
        assert ids == sorted(ids, reverse=True)

    def test_row_has_expected_keys(self, tmp_path):
        store, reader = _store_and_reader(tmp_path)
        _insert_event(store)
        row = reader.get_recent_detections(limit=1)[0]
        for key in ["id","detected_at","source","model_name","label","severity",
                    "source_ip","dest_ip","dest_port","total_pkts"]:
            assert key in row, f"Missing key: {key}"


# ---------------------------------------------------------------------------
# get_detections_since
# ---------------------------------------------------------------------------

class TestGetDetectionsSince:

    def test_since_id_zero_returns_all(self, tmp_path):
        store, reader = _store_and_reader(tmp_path)
        for i in range(5):
            _insert_event(store, f"E{i}")
        rows = reader.get_detections_since(0)
        assert len(rows) == 5

    def test_since_last_id_returns_new_only(self, tmp_path):
        store, reader = _store_and_reader(tmp_path)
        for i in range(3):
            _insert_event(store, f"Old{i}")
        last_id = reader.get_recent_detections(limit=1)[0]["id"]
        for i in range(2):
            _insert_event(store, f"New{i}")
        new_rows = reader.get_detections_since(last_id)
        assert len(new_rows) == 2
        assert all(r["label"].startswith("New") for r in new_rows)


# ---------------------------------------------------------------------------
# get_severity_counts
# ---------------------------------------------------------------------------

class TestGetSeverityCounts:

    def test_empty_dict_when_no_rows(self, tmp_path):
        _, reader = _store_and_reader(tmp_path)
        assert reader.get_severity_counts() == {}

    def test_counts_by_severity(self, tmp_path):
        store, reader = _store_and_reader(tmp_path)
        _insert_event(store, severity=SEVERITY_HIGH)
        _insert_event(store, severity=SEVERITY_HIGH)
        _insert_event(store, severity=SEVERITY_MEDIUM)
        counts = reader.get_severity_counts()
        assert counts.get("high") == 2
        assert counts.get("medium") == 1


# ---------------------------------------------------------------------------
# get_total_detection_count
# ---------------------------------------------------------------------------

class TestGetTotalCount:

    def test_zero_when_empty(self, tmp_path):
        _, reader = _store_and_reader(tmp_path)
        assert reader.get_total_detection_count() == 0

    def test_correct_count(self, tmp_path):
        store, reader = _store_and_reader(tmp_path)
        for i in range(7):
            _insert_event(store)
        assert reader.get_total_detection_count() == 7
