# live_monitoring.py - Live NIDS monitoring Streamlit page.
#
# Reads from the SQLite database written by python -m src.live.monitor.
# Never starts a packet capture process.
#
# DB path resolution:
#   1. Environment variable NIDS_LIVE_DB
#   2. Default: <project_root>/reports_friday/live_detections.db

import os
import time
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
REFRESH_INTERVAL_S = 5    # auto-refresh interval while monitor is running
HISTORY_LIMIT = 100       # most-recent events to display

# Map severity to a hex colour for the Severity column
_SEV_COLOURS = {
    "high":   "background-color:#cc0000;color:#ffffff",
    "medium": "background-color:#cc6600;color:#ffffff",
    "low":    "background-color:#997700;color:#ffffff",
}

# Preferred display order and short labels for the severity bar chart
_SEV_ORDER = ["High", "Medium", "Low"]

# ---------------------------------------------------------------------------
# Reader setup
# ---------------------------------------------------------------------------
_db_path = os.environ.get("NIDS_LIVE_DB") or None

try:
    from src.live.event_reader import Live_Event_Reader
    _reader = Live_Event_Reader(db_path=_db_path)
    _reader_ok = True
except Exception as _e:
    _reader_ok = False
    _reader_error = str(_e)

# ---------------------------------------------------------------------------
# Styling helper (pandas >= 2.1 uses Styler.map, not applymap)
# ---------------------------------------------------------------------------

def _apply_severity_style(df: pd.DataFrame):
    """
    Return a Styler with the Severity column colour-coded.
    Uses Styler.map (pandas >= 2.1) with a fallback to applymap for older versions.
    """
    def _colour(val: str) -> str:
        return _SEV_COLOURS.get(str(val).lower(), "")

    styler = df.style
    if "Severity" in df.columns:
        try:
            styler = styler.map(_colour, subset=["Severity"])
        except AttributeError:
            # pandas < 2.1 fallback
            styler = styler.applymap(_colour, subset=["Severity"])  # type: ignore[attr-defined]
    return styler

# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.title("🔴 Live NIDS Monitoring")

if not _reader_ok:
    st.error(f"Cannot load live monitoring module: {_reader_error}")
    st.stop()

if not _reader.db_exists():
    st.info(
        "No live monitor database found.  "
        "Start the monitor with:\n\n"
        "`\npython -m src.live.monitor --ml\n`"
    )
    st.stop()

# ---------------------------------------------------------------------------
# Capture status
# ---------------------------------------------------------------------------
status = _reader.get_capture_status()

if status is None:
    st.warning("Database exists but capture status is not yet written.")
    st.stop()

running = bool(status.get("is_running")) and not status.get("is_stale", False)
stale   = status.get("is_stale", False)

col_banner, col_btn = st.columns([4, 1])
with col_banner:
    if running:
        st.success("Monitor: **RUNNING**")
    elif stale:
        st.warning(
            f"Monitor: **STALE** — last update: {status.get('last_updated', '?')}.  "
            "The monitor may have crashed."
        )
    else:
        st.info(f"Monitor: **STOPPED** — {status.get('last_updated', '?')}")
with col_btn:
    st.write("")   # spacer so button aligns vertically
    if st.button("⟳ Refresh"):
        st.rerun()

st.divider()

# ---------------------------------------------------------------------------
# Capture metrics — 5 columns with explicit, non-clipping labels
# ---------------------------------------------------------------------------
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Interface",    status.get("interface") or "—")
m2.metric("Packets",      f"{status.get('total_packets', 0):,}")
m3.metric("Bytes",        f"{status.get('total_bytes', 0):,}")
m4.metric("Active flows", f"{status.get('active_flows', 0):,}")

started = status.get("started_at", "")
elapsed_str = "—"
if started:
    try:
        start_dt = datetime.fromisoformat(started)
        if running:
            # Monitor is live: show time since session start (increases each refresh)
            ref_dt = datetime.now(timezone.utc)
        else:
            # Monitor is stopped: show the frozen duration of the completed session
            last_upd = status.get("last_updated", "")
            ref_dt = datetime.fromisoformat(last_upd) if last_upd else datetime.now(timezone.utc)
        elapsed_s = int((ref_dt - start_dt).total_seconds())
        h, rem = divmod(elapsed_s, 3600)
        mi, s = divmod(rem, 60)
        elapsed_str = f"{h:02d}:{mi:02d}:{s:02d}"
    except Exception:
        pass
m5.metric("Elapsed", elapsed_str)

st.divider()

# ---------------------------------------------------------------------------
# Severity distribution
# ---------------------------------------------------------------------------
severity_counts = _reader.get_severity_counts()
total_detections = _reader.get_total_detection_count()

st.subheader("Detection summary")

sm1, sm2, sm3, sm4 = st.columns(4)
sm1.metric("🔴 High",   severity_counts.get("high",   0))
sm2.metric("🟠 Medium", severity_counts.get("medium", 0))
sm3.metric("🟡 Low",    severity_counts.get("low",    0))
sm4.metric("Total",     total_detections)

if severity_counts:
    # Build a tidy DataFrame in the fixed order High > Medium > Low,
    # keeping only severities that have at least one event.
    sev_rows = []
    for label in _SEV_ORDER:
        key = label.lower()
        if key in severity_counts:
            sev_rows.append({"Severity": label, "Detections": severity_counts[key]})

    if sev_rows:
        sev_df = pd.DataFrame(sev_rows).set_index("Severity")
        # Use a compact horizontal bar chart: height grows with the number of rows
        chart_height = max(80, len(sev_rows) * 60)
        st.bar_chart(sev_df, horizontal=True, height=chart_height,
                     color="#cc0000")

st.divider()

# ---------------------------------------------------------------------------
# Recent detections table
# ---------------------------------------------------------------------------
st.subheader(f"Recent detections (last {HISTORY_LIMIT})")

rows = _reader.get_recent_detections(limit=HISTORY_LIMIT)

if not rows:
    st.info("No detections recorded yet.")
else:
    _col_map = {
        "detected_at": "Detected at",
        "source":      "Source",
        "model_name":  "Model",
        "label":       "Label",
        "severity":    "Severity",
        "source_ip":   "Src IP",
        "dest_ip":     "Dst IP",
        "dest_port":   "Dst Port",
        "total_pkts":  "Packets",
    }
    df = pd.DataFrame(rows)
    # Keep only columns that exist in the data, in display order
    keep = [c for c in _col_map if c in df.columns]
    df = df[keep].rename(columns=_col_map)

    if not df.empty:
        st.dataframe(
            _apply_severity_style(df),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No detections recorded yet.")

# ---------------------------------------------------------------------------
# Auto-refresh while monitor is running
# ---------------------------------------------------------------------------
if running:
    time.sleep(REFRESH_INTERVAL_S)
    st.rerun()
