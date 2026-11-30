# feature_constants.py - Canonical CIC-IDS2017 feature list and live-computable subset.
#
# AUDIT RESULTS (see docs/feature_audit.md):
#   - Subflow Fwd/Bwd Packets/Bytes: identical to Total Fwd/Bwd counts in single-subflow
#     flows (confirmed on 5000 rows of Friday data). Aliased as exact equivalents.
#   - Init_Win_bytes_forward/backward: TCP window from first SYN/SYN-ACK. Readable
#     from tcp.window header field. -1 for non-TCP flows.
#   - act_data_pkt_fwd: forward packets where pkt_len > header_len (payload > 0).
#   - min_seg_size_forward: minimum ip.ihl*4 across forward packets.
#   - Down/Up Ratio: int(bwd_pkt_count / fwd_pkt_count) - integer division (CICFlowMeter).
#   - Average Packet Size: CICFlowMeter includes per-packet overhead not in our data.
#     Our impl (payload mean, corr=0.9975) is an approximation.
#   - Active/Idle (8): implemented with 5,000,000 us (5s) threshold, population std.

from typing import List

ALL_69_FEATURES: List[str] = [
    "Source Port",
    "Protocol",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Fwd PSH Flags",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "ECE Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Fwd Header Length.1",
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "act_data_pkt_fwd",
    "min_seg_size_forward",
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
]

LIVE_COMPUTABLE_FEATURES: List[str] = [
    "Source Port",
    "Protocol",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Fwd PSH Flags",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "ECE Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Fwd Header Length.1",
    # Subflow aliases (single-subflow: equals Total counts; exact for typical flows)
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    # TCP header fields readable from first packet in each direction
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    # Forward data-carrying packet count (pkt_len > header_len)
    "act_data_pkt_fwd",
    # Minimum IP header length across forward packets (ip.ihl * 4)
    "min_seg_size_forward",
    # Active/idle period statistics (threshold = 5,000,000 us; population std)
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
]

DEFERRED_FEATURES: List[str] = [
    # All features are now live-computable; this list is intentionally empty.
    # Retained for structural consistency and future use.
]

# Integrity checks at import time
_all = set(ALL_69_FEATURES)
_comp = set(LIVE_COMPUTABLE_FEATURES)
_def = set(DEFERRED_FEATURES)
assert len(ALL_69_FEATURES) == 69
assert len(LIVE_COMPUTABLE_FEATURES) == len(_comp), "Duplicates in LIVE_COMPUTABLE_FEATURES"
assert len(DEFERRED_FEATURES) == len(_def), "Duplicates in DEFERRED_FEATURES"
assert _comp & _def == set(), "Overlap between computable and deferred"
assert _comp | _def == _all, (
    f"Union mismatch. Missing: {_all - _comp - _def}  "
    f"Extra-comp: {_comp - _all}  Extra-def: {_def - _all}"
)
