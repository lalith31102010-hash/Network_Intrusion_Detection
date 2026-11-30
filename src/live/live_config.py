# live_config.py - All configurable constants for the live monitoring module.
# Single source of truth for defaults and valid ranges.
# Does NOT import from src.config (Requirement 10 criterion 3).

# Refresh interval for the main render loop (seconds). Valid: 0.1-60.0
DEFAULT_REFRESH_INTERVAL: float = 2.0

# Seconds of inactivity after which a flow is considered expired. Valid: 1-3600
DEFAULT_FLOW_TIMEOUT: int = 120

# How often the background eviction sweep runs (seconds). Valid: 1-3600
EVICTION_PERIOD_SECONDS: int = 60

# Seconds to wait for the capture thread to join on shutdown. Valid: 1-60
CAPTURE_STOP_TIMEOUT_SECONDS: int = 5

# Maximum active flows in memory. Valid: 1-1_000_000
DEFAULT_MAX_FLOWS: int = 10_000

# Rows shown in the terminal table per refresh.
DISPLAY_TOP_N_FLOWS: int = 20

# Maximum finalized flows held in the drain queue before oldest are dropped.
FINALIZED_QUEUE_MAX: int = 10_000

# Maximum detection events stored in the in-memory history.
DETECTION_HISTORY_MAX: int = 1_000

# Default SQLite database path, resolved from project root at runtime.
# Stored alongside the Friday offline outputs so the dashboard can find it.
DEFAULT_DB_FILENAME: str = "live_detections.db"
DEFAULT_DB_SUBDIR: str = "reports_friday"   # relative to project root

# Minimum seconds between writes for the SAME (flow_key, rule_label) pair.
# Prevents repeated rule alerts from filling the database every refresh cycle.
RULE_ALERT_DEDUP_SECONDS: float = 30.0

# Seconds since last_updated after which a capture_status row is considered stale
# (monitor crashed without calling mark_stopped).
CAPTURE_STALE_SECONDS: int = 30
