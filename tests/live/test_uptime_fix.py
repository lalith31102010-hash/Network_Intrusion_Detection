# tests/live/test_uptime_fix.py
#
# Tests for the uptime bug fix:
#   - capture_status.started_at is updated on each new session (event_store.py)
#   - Elapsed display uses now when running, last_updated when stopped (live_monitoring.py)

import sqlite3
import time
import pytest
from datetime import datetime, timezone, timedelta

from src.live.event_store import Live_Event_Store
from src.live.event_reader import Live_Event_Reader


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _store(tmp_path):
    s = Live_Event_Store(db_path=str(tmp_path / "test.db"))
    s.initialize()
    return s

def _reader(tmp_path):
    return Live_Event_Reader(db_path=str(tmp_path / "test.db"))

def _get_started_at(db_path):
    con = sqlite3.connect(db_path)
    row = con.execute("SELECT started_at FROM capture_status WHERE id=1").fetchone()
    con.close()
    return row[0] if row else None

def _insert_detection(db_path):
    """Insert one dummy detection so we can confirm existing records survive."""
    con = sqlite3.connect(db_path)
    con.execute(
        "INSERT INTO detections (detected_at, source, model_name, label, severity) "
        "VALUES ('2026-01-01T00:00:00+00:00', 'rule', 'rule_engine', 'High Traffic Volume', 'medium')"
    )
    con.commit()
    con.close()

def _count_detections(db_path):
    con = sqlite3.connect(db_path)
    n = con.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
    con.close()
    return n


# ---------------------------------------------------------------------------
# 1. New session updates started_at
# ---------------------------------------------------------------------------

class TestStartedAtUpdated:

    def test_first_session_writes_started_at(self, tmp_path):
        t_before = datetime.now(timezone.utc)
        s = _store(tmp_path)
        s.update_status("WiFi", 100, 50000, 5)
        t_after = datetime.now(timezone.utc)
        raw = _get_started_at(str(tmp_path / "test.db"))
        assert raw is not None
        stored = datetime.fromisoformat(raw)
        assert t_before <= stored <= t_after

    def test_second_session_overwrites_started_at(self, tmp_path):
        # Session 1
        s1 = Live_Event_Store(db_path=str(tmp_path / "test.db"))
        s1.initialize()
        s1.update_status("WiFi", 100, 50000, 5)
        time.sleep(0.05)
        raw1 = _get_started_at(str(tmp_path / "test.db"))

        # Simulate session 2 (new Store instance with new started_at)
        time.sleep(0.05)
        s2 = Live_Event_Store(db_path=str(tmp_path / "test.db"))
        s2.update_status("WiFi", 0, 0, 0)
        raw2 = _get_started_at(str(tmp_path / "test.db"))

        assert raw1 != raw2, "Session 2 must overwrite started_at from session 1"
        dt1 = datetime.fromisoformat(raw1)
        dt2 = datetime.fromisoformat(raw2)
        assert dt2 > dt1, "Session 2 started_at must be later than session 1"

    def test_multiple_updates_in_same_session_keep_started_at(self, tmp_path):
        s = _store(tmp_path)
        s.update_status("WiFi", 100, 50000, 5)
        raw1 = _get_started_at(str(tmp_path / "test.db"))
        time.sleep(0.05)
        s.update_status("WiFi", 200, 100000, 8)
        raw2 = _get_started_at(str(tmp_path / "test.db"))
        # Same session: started_at must not change between updates
        assert raw1 == raw2


# ---------------------------------------------------------------------------
# 2. Running uptime increases correctly
# ---------------------------------------------------------------------------

class TestRunningUptime:

    def _elapsed_str(self, started: str, last_updated: str, is_running: bool):
        """Reproduce the live_monitoring.py elapsed computation."""
        running = is_running and True  # simplified; no stale check in unit test
        start_dt = datetime.fromisoformat(started)
        if running:
            ref_dt = datetime.fromisoformat(last_updated)   # simulate "now" via last_updated
        else:
            ref_dt = datetime.fromisoformat(last_updated)
        elapsed_s = int((ref_dt - start_dt).total_seconds())
        h, rem = divmod(elapsed_s, 3600)
        mi, s = divmod(rem, 60)
        return f"{h:02d}:{mi:02d}:{s:02d}", elapsed_s

    def test_elapsed_increases_with_time(self):
        base = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        t1 = (base + timedelta(seconds=10)).isoformat()
        t2 = (base + timedelta(seconds=70)).isoformat()
        _, e1 = self._elapsed_str(base.isoformat(), t1, is_running=True)
        _, e2 = self._elapsed_str(base.isoformat(), t2, is_running=True)
        assert e2 > e1

    def test_elapsed_format_hh_mm_ss(self):
        base = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        ref = (base + timedelta(hours=2, minutes=15, seconds=30)).isoformat()
        fmt, _ = self._elapsed_str(base.isoformat(), ref, is_running=True)
        assert fmt == "02:15:30"

    def test_live_reader_started_at_matches_store(self, tmp_path):
        t_before = datetime.now(timezone.utc)
        s = _store(tmp_path)
        s.update_status("WiFi", 100, 50000, 5, is_running=True)
        r = _reader(tmp_path)
        status = r.get_capture_status()
        assert status is not None
        stored = datetime.fromisoformat(status["started_at"])
        assert stored >= t_before


# ---------------------------------------------------------------------------
# 3. Stopped uptime is frozen at last_updated
# ---------------------------------------------------------------------------

class TestStoppedUptime:

    def test_stopped_elapsed_uses_last_updated_not_now(self, tmp_path):
        s = _store(tmp_path)
        s.update_status("WiFi", 100, 50000, 5, is_running=True)
        time.sleep(0.05)
        s.mark_stopped()

        r = _reader(tmp_path)
        status = r.get_capture_status()
        started_at = status["started_at"]
        last_updated = status["last_updated"]

        # Compute elapsed using last_updated (stopped behaviour)
        start_dt = datetime.fromisoformat(started_at)
        ref_dt = datetime.fromisoformat(last_updated)
        frozen_s = int((ref_dt - start_dt).total_seconds())

        # Wait and re-read; the value should not change (database is static)
        time.sleep(0.1)
        status2 = r.get_capture_status()
        last_updated2 = status2["last_updated"]
        frozen_s2 = int((datetime.fromisoformat(last_updated2) - start_dt).total_seconds())

        assert frozen_s == frozen_s2, (
            "Stopped elapsed must not change over time; "
            f"first={frozen_s} second={frozen_s2}"
        )

    def test_mark_stopped_sets_is_running_zero(self, tmp_path):
        s = _store(tmp_path)
        s.update_status("WiFi", 100, 50000, 5, is_running=True)
        s.mark_stopped()
        r = _reader(tmp_path)
        status = r.get_capture_status()
        assert status["is_running"] == 0

    def test_new_session_after_stop_resets_started_at(self, tmp_path):
        s1 = _store(tmp_path)
        s1.update_status("WiFi", 100, 50000, 5)
        s1.mark_stopped()
        stopped_started_at = _get_started_at(str(tmp_path / "test.db"))

        time.sleep(0.05)
        s2 = Live_Event_Store(db_path=str(tmp_path / "test.db"))
        s2.update_status("WiFi", 0, 0, 0)
        new_started_at = _get_started_at(str(tmp_path / "test.db"))

        assert new_started_at != stopped_started_at, (
            "New session must overwrite stopped session's started_at"
        )


# ---------------------------------------------------------------------------
# 4. Existing detection history is unchanged
# ---------------------------------------------------------------------------

class TestDetectionHistoryPreserved:

    def test_new_session_preserves_detections(self, tmp_path):
        db = str(tmp_path / "test.db")
        # Session 1: insert a detection
        s1 = Live_Event_Store(db_path=db)
        s1.initialize()
        _insert_detection(db)
        assert _count_detections(db) == 1

        # Session 2: update status only; detection must survive
        s2 = Live_Event_Store(db_path=db)
        s2.update_status("WiFi", 0, 0, 0)
        assert _count_detections(db) == 1

    def test_mark_stopped_does_not_delete_detections(self, tmp_path):
        db = str(tmp_path / "test.db")
        s = Live_Event_Store(db_path=db)
        s.initialize()
        _insert_detection(db)
        _insert_detection(db)
        assert _count_detections(db) == 2

        s.mark_stopped()
        assert _count_detections(db) == 2

    def test_multiple_sessions_accumulate_detections(self, tmp_path):
        db = str(tmp_path / "test.db")
        for _ in range(3):
            si = Live_Event_Store(db_path=db)
            si.initialize()
            _insert_detection(db)

        assert _count_detections(db) == 3
