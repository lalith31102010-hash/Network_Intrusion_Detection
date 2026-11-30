# flow_record.py - Per-flow statistics accumulator.
#
# FlowRecord tracks all statistics needed to populate LIVE_COMPUTABLE_FEATURES
# for a single bidirectional network flow.  Welford's online algorithm is used
# for running mean and variance so no per-packet lists are retained.
#
# Direction convention:
#   The src IP:port of the FIRST packet defines the "forward" direction.
#   Subsequent packets with the same src IP:port are forward; all others backward.
#
# Audit-verified calculations:
#   Down/Up Ratio    : int(bwd_pkt_count // fwd_pkt_count)  [CICFlowMeter integer division]
#   Average Pkt Size : payload mean (approximation; CICFlowMeter adds per-pkt overhead)
#   Subflow *        : aliased to Total Fwd/Bwd counts (single-subflow equivalence)
#   Init_Win_bytes_* : tcp.window from first SYN / first bwd packet; -1 for non-TCP
#   act_data_pkt_fwd : count of fwd packets with pkt_len > header_len (payload > 0)
#   min_seg_size_fwd : min(ip.ihl * 4) across forward packets

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

# CICFlowMeter-verified: idle gap threshold in microseconds (5 seconds)
# Confirmed from training data: Idle Min floor = 5,000,135 us
ACTIVE_IDLE_THRESHOLD_US: float = 5_000_000.0


# ---------------------------------------------------------------------------
# Welford online mean/variance accumulator
# ---------------------------------------------------------------------------

class _Welford:
    __slots__ = ("_n", "_mean", "_M2", "_min", "_max")

    def __init__(self) -> None:
        self._n: int = 0
        self._mean: float = 0.0
        self._M2: float = 0.0
        self._min: float = float("inf")
        self._max: float = float("-inf")

    def update(self, value: float) -> None:
        self._n += 1
        delta = value - self._mean
        self._mean += delta / self._n
        delta2 = value - self._mean
        self._M2 += delta * delta2
        if value < self._min:
            self._min = value
        if value > self._max:
            self._max = value

    @property
    def count(self) -> int:
        return self._n

    @property
    def mean(self) -> float:
        return self._mean if self._n > 0 else 0.0

    @property
    def variance(self) -> float:
        return self._M2 / self._n if self._n > 0 else 0.0

    @property
    def std(self) -> float:
        return math.sqrt(self.variance)

    @property
    def minimum(self) -> float:
        return self._min if self._n > 0 else 0.0

    @property
    def maximum(self) -> float:
        return self._max if self._n > 0 else 0.0

    @property
    def total(self) -> float:
        return self._mean * self._n


# ---------------------------------------------------------------------------
# FlowRecord
# ---------------------------------------------------------------------------

@dataclass
class FlowRecord:
    """
    Accumulates per-flow statistics for one bidirectional network flow.

    Fixed at creation:
        src_ip, src_port   -- define the forward direction
        dst_ip, dst_port   -- metadata; Destination Port NOT one of the 69 ML features
        protocol           -- IP protocol number
        start_time         -- UTC datetime of first packet
    """

    src_ip: str
    src_port: int
    dst_ip: str
    dst_port: int
    protocol: int
    start_time: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    last_seen: datetime = field(init=False)

    # Forward direction
    _fwd_pkt_len: _Welford = field(default_factory=_Welford, init=False, repr=False)
    _fwd_iat: _Welford = field(default_factory=_Welford, init=False, repr=False)
    _fwd_bytes: int = field(default=0, init=False)
    _fwd_header_bytes: int = field(default=0, init=False)
    _fwd_psh_flags: int = field(default=0, init=False)
    _fwd_prev_time: Optional[float] = field(default=None, init=False, repr=False)
    _fwd_act_data_pkts: int = field(default=0, init=False)      # act_data_pkt_fwd
    _fwd_min_ip_hdr: Optional[int] = field(default=None, init=False, repr=False)  # min_seg_size_forward

    # Backward direction
    _bwd_pkt_len: _Welford = field(default_factory=_Welford, init=False, repr=False)
    _bwd_iat: _Welford = field(default_factory=_Welford, init=False, repr=False)
    _bwd_bytes: int = field(default=0, init=False)
    _bwd_header_bytes: int = field(default=0, init=False)
    _bwd_prev_time: Optional[float] = field(default=None, init=False, repr=False)

    # Flow-level IAT (all packets)
    _flow_iat: _Welford = field(default_factory=_Welford, init=False, repr=False)
    _flow_prev_time: Optional[float] = field(default=None, init=False, repr=False)

    # All-packet length stats
    _all_pkt_len: _Welford = field(default_factory=_Welford, init=False, repr=False)

    # TCP flag counters (all packets)
    _fin: int = field(default=0, init=False)
    _syn: int = field(default=0, init=False)
    _rst: int = field(default=0, init=False)
    _psh: int = field(default=0, init=False)
    _ack: int = field(default=0, init=False)
    _urg: int = field(default=0, init=False)
    _ece: int = field(default=0, init=False)

    # Init_Win_bytes: TCP window size of FIRST packet in each direction (-1 = non-TCP)
    _init_win_fwd: int = field(default=-1, init=False)
    _init_win_bwd: int = field(default=-1, init=False)
    _fwd_win_set: bool = field(default=False, init=False, repr=False)
    _bwd_win_set: bool = field(default=False, init=False, repr=False)

    # Active/Idle period tracking
    # A new burst begins at flow start; each gap >= ACTIVE_IDLE_THRESHOLD_US ends the
    # current burst and starts a new one.  At finalization the last open burst is closed.
    # Active duration = last_pkt_ts_in_burst - first_pkt_ts_in_burst (0 for 1-pkt bursts).
    # Idle gap = gap >= threshold between consecutive packets.
    _active_stats: _Welford = field(default_factory=_Welford, init=False, repr=False)
    _idle_stats: _Welford = field(default_factory=_Welford, init=False, repr=False)
    _burst_start_us: Optional[float] = field(default=None, init=False, repr=False)
    _burst_last_us: Optional[float] = field(default=None, init=False, repr=False)
    _finalized: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.last_seen = self.start_time

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        pkt_len: int,
        header_len: int,
        flags: int,
        is_forward: bool,
        timestamp: float,
        ip_hdr_len: int = 20,
        tcp_window: int = -1,
    ) -> None:
        """
        Incorporate one packet into this flow record.

        Parameters:
            pkt_len    -- total IP packet length in bytes
            header_len -- IP + transport header bytes (not payload)
            flags      -- TCP flags bitmask (0 for non-TCP)
            is_forward -- True if forward direction
            timestamp  -- Unix timestamp (float seconds)
            ip_hdr_len -- IP header length in bytes (ip.ihl * 4; default 20)
            tcp_window -- TCP window size (-1 for non-TCP or unknown)
        """
        pkt_len_f = float(pkt_len)
        ts_us = timestamp * 1_000_000

        self.last_seen = datetime.fromtimestamp(timestamp, tz=timezone.utc)

        # Flow-level IAT
        if self._flow_prev_time is not None:
            iat_us = ts_us - self._flow_prev_time
            if iat_us >= 0:
                self._flow_iat.update(iat_us)
        self._flow_prev_time = ts_us

        # All-packet length
        self._all_pkt_len.update(pkt_len_f)

        # Active/Idle burst tracking
        self._update_active_idle(ts_us)

        # Direction-specific
        payload_len = max(0, pkt_len - header_len)

        if is_forward:
            self._fwd_pkt_len.update(pkt_len_f)
            self._fwd_bytes += pkt_len
            self._fwd_header_bytes += header_len

            # act_data_pkt_fwd: forward packet with payload
            if payload_len > 0:
                self._fwd_act_data_pkts += 1

            # min_seg_size_forward: minimum IP header length in forward direction
            if self._fwd_min_ip_hdr is None or ip_hdr_len < self._fwd_min_ip_hdr:
                self._fwd_min_ip_hdr = ip_hdr_len

            # Init_Win_bytes_forward: TCP window of FIRST forward packet
            if not self._fwd_win_set:
                self._init_win_fwd = tcp_window
                self._fwd_win_set = True

            if self._fwd_prev_time is not None:
                iat_us = ts_us - self._fwd_prev_time
                if iat_us >= 0:
                    self._fwd_iat.update(iat_us)
            self._fwd_prev_time = ts_us

            if flags & 0x08:  # PSH
                self._fwd_psh_flags += 1
        else:
            self._bwd_pkt_len.update(pkt_len_f)
            self._bwd_bytes += pkt_len
            self._bwd_header_bytes += header_len

            # Init_Win_bytes_backward: TCP window of FIRST backward packet
            if not self._bwd_win_set:
                self._init_win_bwd = tcp_window
                self._bwd_win_set = True

            if self._bwd_prev_time is not None:
                iat_us = ts_us - self._bwd_prev_time
                if iat_us >= 0:
                    self._bwd_iat.update(iat_us)
            self._bwd_prev_time = ts_us

        # TCP flags (all packets)
        if flags:
            if flags & 0x01: self._fin += 1
            if flags & 0x02: self._syn += 1
            if flags & 0x04: self._rst += 1
            if flags & 0x08: self._psh += 1
            if flags & 0x10: self._ack += 1
            if flags & 0x20: self._urg += 1
            if flags & 0x40: self._ece += 1

    def to_dict(self) -> dict:
        """
        Return a dict keyed by LIVE_COMPUTABLE_FEATURES names plus
        metadata fields (Destination Port, Source IP, Destination IP).
        """
        fwd_n = self._fwd_pkt_len.count
        bwd_n = self._bwd_pkt_len.count
        total_n = fwd_n + bwd_n
        total_bytes = self._fwd_bytes + self._bwd_bytes

        start_us = self.start_time.timestamp() * 1_000_000
        last_us = self.last_seen.timestamp() * 1_000_000
        duration_us = max(0.0, last_us - start_us)

        duration_s = duration_us / 1_000_000
        if duration_s > 0:
            flow_bytes_s = total_bytes / duration_s
            flow_pkts_s  = total_n / duration_s
            fwd_pkts_s   = fwd_n / duration_s
            bwd_pkts_s   = bwd_n / duration_s
        else:
            flow_bytes_s = 0.0
            flow_pkts_s  = 0.0
            fwd_pkts_s   = 0.0
            bwd_pkts_s   = 0.0

        # Down/Up Ratio: integer division (CICFlowMeter definition)
        down_up = int(bwd_n // fwd_n) if fwd_n > 0 else 0

        all_len = self._all_pkt_len
        fwd_len = self._fwd_pkt_len
        bwd_len = self._bwd_pkt_len

        return {
            # Metadata (not ML features)
            "Source IP":        self.src_ip,
            "Destination IP":   self.dst_ip,
            "Destination Port": self.dst_port,

            # --- 69 ML features ---
            "Source Port":    self.src_port,
            "Protocol":       self.protocol,
            "Flow Duration":  duration_us,
            "Total Fwd Packets":           fwd_n,
            "Total Backward Packets":      bwd_n,
            "Total Length of Fwd Packets": float(self._fwd_bytes),
            "Total Length of Bwd Packets": float(self._bwd_bytes),
            "Fwd Packet Length Max":  fwd_len.maximum,
            "Fwd Packet Length Min":  fwd_len.minimum,
            "Fwd Packet Length Mean": fwd_len.mean,
            "Fwd Packet Length Std":  fwd_len.std,
            "Bwd Packet Length Max":  bwd_len.maximum,
            "Bwd Packet Length Min":  bwd_len.minimum,
            "Bwd Packet Length Mean": bwd_len.mean,
            "Bwd Packet Length Std":  bwd_len.std,
            "Flow Bytes/s":    flow_bytes_s,
            "Flow Packets/s":  flow_pkts_s,
            "Flow IAT Mean":   self._flow_iat.mean,
            "Flow IAT Std":    self._flow_iat.std,
            "Flow IAT Max":    self._flow_iat.maximum,
            "Flow IAT Min":    self._flow_iat.minimum,
            "Fwd IAT Total":   self._fwd_iat.total,
            "Fwd IAT Mean":    self._fwd_iat.mean,
            "Fwd IAT Std":     self._fwd_iat.std,
            "Fwd IAT Max":     self._fwd_iat.maximum,
            "Fwd IAT Min":     self._fwd_iat.minimum,
            "Bwd IAT Total":   self._bwd_iat.total,
            "Bwd IAT Mean":    self._bwd_iat.mean,
            "Bwd IAT Std":     self._bwd_iat.std,
            "Bwd IAT Max":     self._bwd_iat.maximum,
            "Bwd IAT Min":     self._bwd_iat.minimum,
            "Fwd PSH Flags":   self._fwd_psh_flags,
            "Fwd Header Length":   float(self._fwd_header_bytes),
            "Bwd Header Length":   float(self._bwd_header_bytes),
            "Fwd Packets/s":   fwd_pkts_s,
            "Bwd Packets/s":   bwd_pkts_s,
            "Min Packet Length":      all_len.minimum,
            "Max Packet Length":      all_len.maximum,
            "Packet Length Mean":     all_len.mean,
            "Packet Length Std":      all_len.std,
            "Packet Length Variance": all_len.variance,
            "FIN Flag Count": self._fin,
            "SYN Flag Count": self._syn,
            "RST Flag Count": self._rst,
            "PSH Flag Count": self._psh,
            "ACK Flag Count": self._ack,
            "URG Flag Count": self._urg,
            "ECE Flag Count": self._ece,
            # Down/Up Ratio: int(bwd_pkts // fwd_pkts) per CICFlowMeter
            "Down/Up Ratio":  float(down_up),
            # Average Packet Size: payload mean (approximate; CICFlowMeter adds overhead)
            "Average Packet Size":  all_len.mean,
            "Avg Fwd Segment Size": fwd_len.mean,
            "Avg Bwd Segment Size": bwd_len.mean,
            "Fwd Header Length.1":  float(self._fwd_header_bytes),
            # Subflow aliases (exact for single-subflow flows)
            "Subflow Fwd Packets": float(fwd_n),
            "Subflow Fwd Bytes":   float(self._fwd_bytes),
            "Subflow Bwd Packets": float(bwd_n),
            "Subflow Bwd Bytes":   float(self._bwd_bytes),
            # TCP initial window bytes (-1 for non-TCP)
            "Init_Win_bytes_forward":  float(self._init_win_fwd),
            "Init_Win_bytes_backward": float(self._init_win_bwd),
            # Forward data-carrying packets
            "act_data_pkt_fwd":    float(self._fwd_act_data_pkts),
            # Minimum IP header length across forward packets
            "min_seg_size_forward": float(self._fwd_min_ip_hdr if self._fwd_min_ip_hdr is not None else 0),
            # Active/Idle period statistics (finalized view)
            **self._active_idle_dict(),
        }
    # ------------------------------------------------------------------
    # Active/Idle private helpers
    # ------------------------------------------------------------------

    def _update_active_idle(self, ts_us: float) -> None:
        """
        Called once per packet with its timestamp in microseconds.

        On the FIRST packet: start the first burst.
        On subsequent packets:
          - Compute gap from the previous packet (flow-level, not directional).
          - If gap >= ACTIVE_IDLE_THRESHOLD_US: the current burst ends.
              * Record active duration = _burst_last_us - _burst_start_us.
              * Record idle gap = gap.
              * Start new burst at current timestamp.
          - Otherwise: extend the current burst (_burst_last_us = ts_us).

        The last open burst is NOT closed here; it is closed in _active_idle_dict()
        when the stats are read (snapshot) or when the flow expires.
        """
        if self._burst_start_us is None:
            # First packet: start the first burst
            self._burst_start_us = ts_us
            self._burst_last_us = ts_us
            return

        gap_us = ts_us - self._burst_last_us
        if gap_us < 0:
            # Non-monotonic timestamp (clock jitter); extend current burst
            self._burst_last_us = max(self._burst_last_us, ts_us)
            return

        if gap_us >= ACTIVE_IDLE_THRESHOLD_US:
            # Current burst ends; record active duration
            active_dur = self._burst_last_us - self._burst_start_us
            self._active_stats.update(active_dur)
            # Record idle gap
            self._idle_stats.update(gap_us)
            # Start new burst
            self._burst_start_us = ts_us
            self._burst_last_us = ts_us
        else:
            # Extend current burst
            self._burst_last_us = ts_us

    def _active_idle_dict(self) -> dict:
        """
        Return Active/Idle statistics including the CURRENT (open) burst.

        The last open burst is included in the active stats but NOT recorded
        permanently (so repeated calls remain consistent).  This matches
        CICFlowMeter behaviour where the final burst is counted when the
        flow is serialized.

        Returns a dict with 8 keys: Active Mean/Std/Max/Min, Idle Mean/Std/Max/Min.
        All values are in microseconds.
        """
        # Include the current (last) open burst
        active = _Welford()
        # Copy internal state from accumulated bursts
        active._n    = self._active_stats._n
        active._mean = self._active_stats._mean
        active._M2   = self._active_stats._M2
        active._min  = self._active_stats._min
        active._max  = self._active_stats._max

        if self._burst_start_us is not None and self._burst_last_us is not None:
            final_active_dur = self._burst_last_us - self._burst_start_us
            active.update(final_active_dur)

        # Idle stats are already complete (each gap is recorded when it occurs)
        idle = self._idle_stats

        return {
            "Active Mean": active.mean,
            "Active Std":  active.std,
            "Active Max":  active.maximum,
            "Active Min":  active.minimum,
            "Idle Mean":   idle.mean,
            "Idle Std":    idle.std,
            "Idle Max":    idle.maximum,
            "Idle Min":    idle.minimum,
        }

