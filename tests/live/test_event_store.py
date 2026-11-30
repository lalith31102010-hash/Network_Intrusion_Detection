# tests/live/test_event_store.py

import os
import sqlite3
import time
import pytest
import tempfile
from datetime import datetime, timezone

from src.live.detection_history import (
    Detection_Event, event_from_rule, event_from_ml, assign_severity,
    SEVERITY_HIGH, SEVERITY_MEDIUM, SEVERITY_LOW,
)
from src.live.event_store import Live_Event_Store, resolve_db_path
from src.live.inference import Prediction


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_NOW = datetime.now(timezone.utc)
_KEY = ("1.1.1.1", "2.2.2.2", 1000, 80, 6)

def _make_event(label="DDoS", source="ml", model="random_forest", key=None):
    return Detection_Event(
        source=source, model_name=model, label=label,
        is_attack=True, severity=SEVERITY_HIGH,
        flow_key=key or _KEY, detected_at=_NOW,
        source_ip="1.1.1.1", destination_ip="2.2.2.2",
        destination_port=80, protocol=6,
        total_packets=15, flow_duration_us=1_000_000.0,
    )

def _rule_event(label="High Traffic Volume", key=None):
    row = {"Source IP":"1.1.1.1","Destination IP":"2.2.2.2",
           "Source Port":1000,"Destination Port":80,"Protocol":6,
           "Total Fwd Packets":10,"Total Backward Packets":5,"Flow Duration":1e6}
    return event_from_rule(label, row)

@pytest.fixture
def store(tmp_path):
    s = Live_Event_Store(db_path=str(tmp_path / "test.db"))
    s.initialize()
    return s

def _count(db_path, table="detections"):
    con = sqlite3.connect(db_path)
    n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    con.close()
    return n

def _rows(db_path):
    con = sqlite3.connect(db_path)
    rows = con.execute("SELECT * FROM detections").fetchall()
    con.close()
    return rows


# ---------------------------------------------------------------------------
# Schema and initialization
# ---------------------------------------------------------------------------

class TestInitialization:

    def test_creates_detections_table(self, store):
        con = sqlite3.connect(store._db_path)
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        con.close()
        assert "detections" in tables

    def test_creates_capture_status_table(self, store):
        con = sqlite3.connect(store._db_path)
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        con.close()
        assert "capture_status" in tables

    def test_wal_mode_enabled(self, store):
        con = sqlite3.connect(store._db_path)
        mode = con.execute("PRAGMA journal_mode").fetchone()[0]
        con.close()
        assert mode == "wal"

    def test_initialize_idempotent(self, store):
        # Calling initialize() twice must not raise or corrupt data
        store.initialize()
        store.write_event(_make_event())
        store.initialize()
        assert _count(store._db_path) == 1


# ---------------------------------------------------------------------------
# write_event: ML events
# ---------------------------------------------------------------------------

class TestWriteMLEvent:

    def test_ml_attack_written(self, store):
        store.write_event(_make_event("DDoS", source="ml"))
        assert _count(store._db_path) == 1

    def test_benign_not_written(self, store):
        benign = Detection_Event(
            source="ml", model_name="random_forest", label="BENIGN",
            is_attack=False, severity="none",
            flow_key=_KEY, detected_at=_NOW,
            source_ip="1.1.1.1", destination_ip="2.2.2.2",
            destination_port=80, protocol=6,
            total_packets=5, flow_duration_us=100_000.0,
        )
        store.write_event(benign)
        assert _count(store._db_path) == 0

    def test_ml_fields_stored(self, store):
        store.write_event(_make_event("DDoS", source="ml", model="random_forest"))
        rows = _rows(store._db_path)
        assert len(rows) == 1
        row = rows[0]
        # columns: id, detected_at, source, model_name, label, severity,
        #          source_ip, dest_ip, dest_port, protocol, total_pkts,
        #          duration_us, class_code, rule_name
        assert row[2] == "ml"           # source
        assert row[3] == "random_forest"  # model_name
        assert row[4] == "DDoS"         # label

    def test_ml_no_cooldown_duplicate_written(self, store):
        # ML events have NO cooldown in event_store (Prediction_Store deduplicates upstream)
        for _ in range(3):
            store.write_event(_make_event("DDoS", source="ml"))
        assert _count(store._db_path) == 3


# ---------------------------------------------------------------------------
# write_event: rule events with cooldown
# ---------------------------------------------------------------------------

class TestWriteRuleEventDedup:

    def test_first_rule_event_written(self, store):
        evt = _rule_event("High Traffic Volume")
        store.write_event(evt)
        assert _count(store._db_path) == 1

    def test_same_rule_suppressed_within_cooldown(self, store):
        evt = _rule_event("High Traffic Volume")
        store.write_event(evt)   # written
        store.write_event(evt)   # suppressed
        store.write_event(evt)   # suppressed
        assert _count(store._db_path) == 1

    def test_different_label_same_flow_both_written(self, store):
        store.write_event(_rule_event("High Traffic Volume"))
        store.write_event(_rule_event("High Packet Rate"))
        assert _count(store._db_path) == 2

    def test_same_label_different_flow_both_written(self, store):
        row_a = {"Source IP":"1.1.1.1","Destination IP":"2.2.2.2",
                 "Source Port":1000,"Destination Port":80,"Protocol":6,
                 "Total Fwd Packets":5,"Total Backward Packets":0,"Flow Duration":1e6}
        row_b = {"Source IP":"3.3.3.3","Destination IP":"4.4.4.4",
                 "Source Port":2000,"Destination Port":443,"Protocol":6,
                 "Total Fwd Packets":5,"Total Backward Packets":0,"Flow Duration":1e6}
        store.write_event(event_from_rule("High Traffic Volume", row_a))
        store.write_event(event_from_rule("High Traffic Volume", row_b))
        assert _count(store._db_path) == 2

    def test_rule_event_allowed_after_cooldown_expires(self, store):
        # Use a fresh store with near-zero cooldown by patching the constant
        import src.live.event_store as es_mod
        original = es_mod.RULE_ALERT_DEDUP_SECONDS
        es_mod.RULE_ALERT_DEDUP_SECONDS = 0.05   # 50ms
        try:
            evt = _rule_event("High Traffic Volume")
            store.write_event(evt)   # written (t=0)
            assert _count(store._db_path) == 1
            time.sleep(0.1)          # wait >50ms
            store.write_event(evt)   # written again (cooldown expired)
            assert _count(store._db_path) == 2
        finally:
            es_mod.RULE_ALERT_DEDUP_SECONDS = original

    def test_rule_cooldown_uses_monotonic_not_db_timestamp(self, store):
        # The dedup must NOT rely on detected_at stored in DB; it uses in-memory monotonic
        evt = _rule_event("High Packet Rate")
        store.write_event(evt)
        # Manually reset the in-memory dict to simulate a fresh store instance
        store._rule_last_written.clear()
        store.write_event(evt)   # should be written again
        assert _count(store._db_path) == 2


# ---------------------------------------------------------------------------
# capture_status
# ---------------------------------------------------------------------------

class TestCaptureStatus:

    def test_update_status_creates_row(self, store):
        store.update_status("WiFi", 100, 50000, 5)
        con = sqlite3.connect(store._db_path)
        row = con.execute("SELECT * FROM capture_status WHERE id=1").fetchone()
        con.close()
        assert row is not None

    def test_update_status_upserts(self, store):
        store.update_status("WiFi", 100, 50000, 5)
        store.update_status("WiFi", 200, 100000, 8)
        con = sqlite3.connect(store._db_path)
        count = con.execute("SELECT COUNT(*) FROM capture_status").fetchone()[0]
        row = con.execute("SELECT total_packets FROM capture_status WHERE id=1").fetchone()
        con.close()
        assert count == 1
        assert row[0] == 200

    def test_mark_stopped_sets_is_running_zero(self, store):
        store.update_status("WiFi", 100, 50000, 5, is_running=True)
        store.mark_stopped()
        con = sqlite3.connect(store._db_path)
        row = con.execute("SELECT is_running FROM capture_status WHERE id=1").fetchone()
        con.close()
        assert row[0] == 0


# ---------------------------------------------------------------------------
# resolve_db_path
# ---------------------------------------------------------------------------

class TestResolveDbPath:

    def test_explicit_path_returned(self, tmp_path):
        p = str(tmp_path / "my.db")
        assert resolve_db_path(p) == os.path.abspath(p)

    def test_default_path_contains_reports_friday(self):
        path = resolve_db_path(None)
        assert "reports_friday" in path
        assert path.endswith("live_detections.db")

    def test_default_path_is_absolute(self):
        assert os.path.isabs(resolve_db_path(None))
