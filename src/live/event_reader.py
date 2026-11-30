# event_reader.py - Read-only SQLite reader for the live dashboard.
#
# Live_Event_Reader opens the database in read-only URI mode so it never
# acquires write locks and cannot block the monitor process.
#
# Stale monitor detection:
#   is_monitor_running() compares last_updated against the wall clock.
#   If the gap exceeds CAPTURE_STALE_SECONDS the monitor is assumed to have
#   crashed (is_running may still be 1 in the database).

import logging
import os
import sqlite3
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

from src.live.live_config import CAPTURE_STALE_SECONDS
from src.live.event_store import resolve_db_path

logger = logging.getLogger(__name__)


class Live_Event_Reader:
    """
    Read-only access to live_detections.db for the Streamlit dashboard.

    Parameters:
        db_path -- path to SQLite file; None uses the default location.
    """

    def __init__(self, db_path: Optional[str] = None) -> None:
        self._db_path: str = resolve_db_path(db_path)

    # ------------------------------------------------------------------
    # Availability
    # ------------------------------------------------------------------

    def db_exists(self) -> bool:
        """Return True if the database file exists."""
        return os.path.exists(self._db_path)

    # ------------------------------------------------------------------
    # capture_status
    # ------------------------------------------------------------------

    def get_capture_status(self) -> Optional[Dict]:
        """
        Return the capture_status row as a dict, or None if not present.

        The returned dict has an extra key "is_stale" (bool) set to True when
        the monitor appears to have crashed: last_updated is older than
        CAPTURE_STALE_SECONDS AND is_running == 1.
        """
        if not self.db_exists():
            return None
        try:
            con = self._open_ro()
            try:
                cur = con.execute(
                    "SELECT started_at, last_updated, interface, "
                    "total_packets, total_bytes, active_flows, is_running "
                    "FROM capture_status WHERE id=1"
                )
                row = cur.fetchone()
                if row is None:
                    return None
                keys = ["started_at", "last_updated", "interface",
                        "total_packets", "total_bytes", "active_flows", "is_running"]
                result = dict(zip(keys, row))
                # Stale detection
                stale = False
                if result["is_running"] == 1 and result["last_updated"]:
                    try:
                        last_dt = datetime.fromisoformat(result["last_updated"])
                        age_s = (datetime.now(timezone.utc) - last_dt).total_seconds()
                        stale = age_s > CAPTURE_STALE_SECONDS
                    except Exception:
                        stale = True
                result["is_stale"] = stale
                return result
            finally:
                con.close()
        except Exception as exc:
            logger.warning("Live_Event_Reader: status query failed: %s", exc)
            return None

    def is_monitor_running(self) -> bool:
        """
        Return True only when the monitor is actively running and not stale.
        Returns False if the database does not exist.
        """
        status = self.get_capture_status()
        if status is None:
            return False
        return bool(status.get("is_running")) and not status.get("is_stale", False)

    # ------------------------------------------------------------------
    # detections
    # ------------------------------------------------------------------

    def get_recent_detections(self, limit: int = 100) -> List[Dict]:
        """
        Return up to limit most-recent detection rows, newest-first.
        Returns [] if the database does not exist or has no rows.
        """
        if not self.db_exists():
            return []
        try:
            con = self._open_ro()
            try:
                cur = con.execute(
                    "SELECT id, detected_at, source, model_name, label, severity, "
                    "source_ip, dest_ip, dest_port, protocol, total_pkts, "
                    "duration_us, class_code, rule_name "
                    "FROM detections ORDER BY id DESC LIMIT ?",
                    (limit,),
                )
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row)) for row in cur.fetchall()]
            finally:
                con.close()
        except Exception as exc:
            logger.warning("Live_Event_Reader: detections query failed: %s", exc)
            return []

    def get_detections_since(self, after_id: int) -> List[Dict]:
        """
        Return detection rows with id > after_id, oldest-first.
        Used for incremental dashboard updates.
        """
        if not self.db_exists():
            return []
        try:
            con = self._open_ro()
            try:
                cur = con.execute(
                    "SELECT id, detected_at, source, model_name, label, severity, "
                    "source_ip, dest_ip, dest_port, protocol, total_pkts, "
                    "duration_us, class_code, rule_name "
                    "FROM detections WHERE id > ? ORDER BY id ASC",
                    (after_id,),
                )
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row)) for row in cur.fetchall()]
            finally:
                con.close()
        except Exception as exc:
            logger.warning("Live_Event_Reader: since-query failed: %s", exc)
            return []

    def get_severity_counts(self) -> Dict[str, int]:
        """Return {severity: count} for all stored detections."""
        if not self.db_exists():
            return {}
        try:
            con = self._open_ro()
            try:
                cur = con.execute(
                    "SELECT severity, COUNT(*) FROM detections GROUP BY severity"
                )
                return {row[0]: row[1] for row in cur.fetchall()}
            finally:
                con.close()
        except Exception as exc:
            logger.warning("Live_Event_Reader: severity-count query failed: %s", exc)
            return {}

    def get_total_detection_count(self) -> int:
        """Return total number of stored detection rows."""
        if not self.db_exists():
            return 0
        try:
            con = self._open_ro()
            try:
                cur = con.execute("SELECT COUNT(*) FROM detections")
                return cur.fetchone()[0]
            finally:
                con.close()
        except Exception:
            return 0

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _open_ro(self) -> sqlite3.Connection:
        """Open in read-only URI mode (never creates the file, never writes)."""
        uri = "file:" + self._db_path.replace("\\", "/") + "?mode=ro"
        return sqlite3.connect(uri, uri=True, timeout=5)
