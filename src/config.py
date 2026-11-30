import os

# --- Paths ---
RAW_DATA_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"
REPORTS_DIR = "reports"

# --- ML ---
RANDOM_STATE = 42
TEST_SIZE = 0.2
IMBALANCE_THRESHOLD = 0.10  # minority class fraction below which class_weight="balanced"

# --- Rule thresholds ---
MAX_FLOW_DURATION = 120_000_000         # microseconds
HIGH_TRAFFIC_BYTES_PER_SEC = 1_000_000  # bytes/s
HIGH_PACKET_RATE = 10_000               # packets/s
SYN_FLAG_THRESHOLD = 5
SHORT_DURATION_THRESHOLD = 500_000      # microseconds
SENSITIVE_PORTS = [22, 23, 445, 3389]

# --- CIC-IDS2017 column name constants (post-strip) ---
LABEL_COLUMN = "Label"
METADATA_COLUMNS = ["Source IP", "Destination IP", "Destination Port", "Timestamp"]
RULE_ENGINE_COLUMNS = [
    "Flow Duration",
    "Flow Bytes/s",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "SYN Flag Count",
    "Destination Port",
]
