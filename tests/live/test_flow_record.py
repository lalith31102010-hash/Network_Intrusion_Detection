# tests/live/test_flow_record.py

import math
import time
import pytest
import numpy as np
from datetime import datetime, timezone
from src.live.flow_record import FlowRecord, _Welford
from src.live.feature_constants import LIVE_COMPUTABLE_FEATURES


# ---------------------------------------------------------------------------
# _Welford tests
# ---------------------------------------------------------------------------

class TestWelford:
    def test_empty_returns_zeros(self):
        w = _Welford()
        assert w.count == 0
        assert w.mean == 0.0
        assert w.variance == 0.0
        assert w.std == 0.0
        assert w.minimum == 0.0
        assert w.maximum == 0.0
        assert w.total == 0.0

    def test_single_value(self):
        w = _Welford()
        w.update(5.0)
        assert w.count == 1
        assert w.mean == 5.0
        assert w.variance == 0.0
        assert w.std == 0.0
        assert w.minimum == 5.0
        assert w.maximum == 5.0
        assert w.total == 5.0

    def test_mean_matches_numpy(self):
        values = [10.0, 20.0, 30.0, 40.0, 50.0]
        w = _Welford()
        for v in values:
            w.update(v)
        assert abs(w.mean - np.mean(values)) < 1e-9

    def test_std_matches_numpy_population(self):
        values = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
        w = _Welford()
        for v in values:
            w.update(v)
        assert abs(w.std - np.std(values)) < 1e-9

    def test_variance_equals_std_squared(self):
        values = [1.5, 2.5, 3.5, 100.0]
        w = _Welford()
        for v in values:
            w.update(v)
        assert abs(w.variance - w.std ** 2) < 1e-9

    def test_min_max(self):
        w = _Welford()
        for v in [7.0, 3.0, 5.0, 1.0, 9.0]:
            w.update(v)
        assert w.minimum == 1.0
        assert w.maximum == 9.0

    def test_total(self):
        values = [1.0, 2.0, 3.0]
        w = _Welford()
        for v in values:
            w.update(v)
        assert abs(w.total - sum(values)) < 1e-9


# ---------------------------------------------------------------------------
# FlowRecord tests
# ---------------------------------------------------------------------------

BASE_TS = 1_700_000_000.0  # arbitrary fixed Unix timestamp


def _make_record(src_ip="10.0.0.1", src_port=12345, dst_ip="10.0.0.2",
                 dst_port=80, proto=6, ts=BASE_TS):
    start = datetime.fromtimestamp(ts, tz=timezone.utc)
    return FlowRecord(src_ip=src_ip, src_port=src_port, dst_ip=dst_ip,
                      dst_port=dst_port, protocol=proto, start_time=start)


def _update(rec, pkt_len, header_len, flags, is_forward, offset_s=0.0):
    rec.update(pkt_len, header_len, flags, is_forward, BASE_TS + offset_s)


class TestFlowRecordInit:
    def test_initial_state(self):
        rec = _make_record()
        d = rec.to_dict()
        assert d["Total Fwd Packets"] == 0
        assert d["Total Backward Packets"] == 0
        assert d["Flow Duration"] == 0.0

    def test_metadata_fields(self):
        rec = _make_record(src_ip="192.168.1.1", dst_ip="8.8.8.8", dst_port=53)
        d = rec.to_dict()
        assert d["Source IP"] == "192.168.1.1"
        assert d["Destination IP"] == "8.8.8.8"
        assert d["Destination Port"] == 53


class TestDirectionAssignment:
    def test_first_packet_always_forward(self):
        rec = _make_record()
        # update with is_forward=True (first packet)
        _update(rec, 100, 40, 0, True, 0.0)
        d = rec.to_dict()
        assert d["Total Fwd Packets"] == 1
        assert d["Total Backward Packets"] == 0

    def test_backward_packet(self):
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)
        _update(rec, 60, 40, 0, False, 0.1)
        d = rec.to_dict()
        assert d["Total Fwd Packets"] == 1
        assert d["Total Backward Packets"] == 1

    def test_byte_counts_correct(self):
        rec = _make_record()
        _update(rec, 200, 40, 0, True, 0.0)
        _update(rec, 100, 40, 0, True, 0.1)
        _update(rec, 50, 40, 0, False, 0.2)
        d = rec.to_dict()
        assert d["Total Length of Fwd Packets"] == 300.0
        assert d["Total Length of Bwd Packets"] == 50.0


class TestFlowDuration:
    def test_zero_duration_single_packet(self):
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)
        d = rec.to_dict()
        assert d["Flow Duration"] == 0.0

    def test_duration_in_microseconds(self):
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)
        _update(rec, 100, 40, 0, False, 1.0)   # 1 second later
        d = rec.to_dict()
        assert abs(d["Flow Duration"] - 1_000_000.0) < 1.0

    def test_rates_zero_at_zero_duration(self):
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)
        d = rec.to_dict()
        assert d["Flow Bytes/s"] == 0.0
        assert d["Flow Packets/s"] == 0.0
        assert d["Fwd Packets/s"] == 0.0
        assert d["Bwd Packets/s"] == 0.0


class TestRates:
    def test_flow_bytes_per_second(self):
        rec = _make_record()
        _update(rec, 1000, 40, 0, True, 0.0)
        _update(rec, 1000, 40, 0, False, 1.0)   # 2000 bytes over 1 second
        d = rec.to_dict()
        assert abs(d["Flow Bytes/s"] - 2000.0) < 0.1

    def test_fwd_packets_per_second(self):
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)
        _update(rec, 100, 40, 0, True, 0.5)
        _update(rec, 100, 40, 0, False, 1.0)   # 2 fwd pkts over 1 second
        d = rec.to_dict()
        assert abs(d["Fwd Packets/s"] - 2.0) < 0.1

    def test_down_up_ratio_integer_division(self):
        # CICFlowMeter uses integer division: int(bwd_pkts // fwd_pkts)
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)
        _update(rec, 100, 40, 0, True, 0.1)
        _update(rec, 100, 40, 0, False, 0.2)  # 2 fwd 1 bwd -> int(1//2)=0
        d = rec.to_dict()
        assert d["Down/Up Ratio"] == 0.0

    def test_down_up_ratio_exact_integer(self):
        # 2 bwd / 2 fwd = int(2//2) = 1
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)
        _update(rec, 100, 40, 0, True, 0.1)
        _update(rec, 100, 40, 0, False, 0.2)
        _update(rec, 100, 40, 0, False, 0.3)
        d = rec.to_dict()
        assert d["Down/Up Ratio"] == 1.0

    def test_down_up_ratio_no_fwd(self):
        # 1 fwd, 1 bwd = int(1//1) = 1
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)
        _update(rec, 100, 40, 0, False, 0.1)
        d = rec.to_dict()
        assert d["Down/Up Ratio"] == 1.0  # int(1//1) = 1
class TestPacketLengthStats:
    def test_min_max_packet_length(self):
        rec = _make_record()
        for size, fwd in [(50, True), (200, True), (100, False)]:
            _update(rec, size, 40, 0, fwd, 0.0)
        d = rec.to_dict()
        assert d["Min Packet Length"] == 50.0
        assert d["Max Packet Length"] == 200.0

    def test_packet_length_mean_std(self):
        rec = _make_record()
        sizes = [100, 200, 300]
        for i, (s, fwd) in enumerate(zip(sizes, [True, True, False])):
            _update(rec, s, 40, 0, fwd, float(i))
        d = rec.to_dict()
        assert abs(d["Packet Length Mean"] - np.mean(sizes)) < 1e-6
        assert abs(d["Packet Length Std"] - np.std(sizes)) < 1e-6

    def test_packet_length_variance(self):
        rec = _make_record()
        sizes = [100, 200, 300]
        for i, (s, fwd) in enumerate(zip(sizes, [True, True, False])):
            _update(rec, s, 40, 0, fwd, float(i))
        d = rec.to_dict()
        assert abs(d["Packet Length Variance"] - np.var(sizes)) < 1e-6

    def test_average_packet_size_equals_mean(self):
        rec = _make_record()
        for s, fwd in [(100, True), (200, False)]:
            _update(rec, s, 40, 0, fwd, 0.0)
        d = rec.to_dict()
        assert d["Average Packet Size"] == d["Packet Length Mean"]


class TestIAT:
    def test_flow_iat_single_interval(self):
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)
        _update(rec, 100, 40, 0, False, 0.5)  # 500_000 us gap
        d = rec.to_dict()
        assert abs(d["Flow IAT Mean"] - 500_000.0) < 1.0
        assert d["Flow IAT Std"] == 0.0

    def test_fwd_iat(self):
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)
        _update(rec, 100, 40, 0, True, 1.0)   # 1_000_000 us fwd IAT
        _update(rec, 100, 40, 0, True, 1.5)   # 500_000 us fwd IAT
        d = rec.to_dict()
        expected_mean = (1_000_000.0 + 500_000.0) / 2
        assert abs(d["Fwd IAT Mean"] - expected_mean) < 1.0
        assert abs(d["Fwd IAT Total"] - 1_500_000.0) < 1.0

    def test_bwd_iat(self):
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)
        _update(rec, 100, 40, 0, False, 1.0)
        _update(rec, 100, 40, 0, False, 2.0)  # 1_000_000 us bwd IAT
        d = rec.to_dict()
        assert abs(d["Bwd IAT Mean"] - 1_000_000.0) < 1.0

    def test_iat_zero_when_one_packet_direction(self):
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)   # only one fwd packet
        d = rec.to_dict()
        assert d["Fwd IAT Mean"] == 0.0
        assert d["Fwd IAT Total"] == 0.0


class TestTCPFlags:
    def test_syn_flag_count(self):
        rec = _make_record()
        _update(rec, 60, 40, 0x02, True, 0.0)   # SYN
        _update(rec, 60, 40, 0x12, False, 0.1)  # SYN+ACK
        d = rec.to_dict()
        assert d["SYN Flag Count"] == 2

    def test_ack_flag_count(self):
        rec = _make_record()
        _update(rec, 60, 40, 0x10, True, 0.0)
        _update(rec, 60, 40, 0x10, True, 0.1)
        d = rec.to_dict()
        assert d["ACK Flag Count"] == 2

    def test_fwd_psh_flag_count(self):
        rec = _make_record()
        _update(rec, 100, 40, 0x08, True, 0.0)   # PSH forward
        _update(rec, 100, 40, 0x08, False, 0.1)  # PSH backward
        _update(rec, 100, 40, 0x08, True, 0.2)   # PSH forward
        d = rec.to_dict()
        assert d["Fwd PSH Flags"] == 2  # only forward PSH
        assert d["PSH Flag Count"] == 3  # all PSH

    def test_fin_rst_urg_ece_flags(self):
        rec = _make_record()
        _update(rec, 60, 40, 0x01, True, 0.0)  # FIN
        _update(rec, 60, 40, 0x04, True, 0.1)  # RST
        _update(rec, 60, 40, 0x20, True, 0.2)  # URG
        _update(rec, 60, 40, 0x40, True, 0.3)  # ECE
        d = rec.to_dict()
        assert d["FIN Flag Count"] == 1
        assert d["RST Flag Count"] == 1
        assert d["URG Flag Count"] == 1
        assert d["ECE Flag Count"] == 1

    def test_non_tcp_zero_flags(self):
        rec = _make_record(proto=17)  # UDP
        _update(rec, 100, 28, 0, True, 0.0)
        d = rec.to_dict()
        for flag in ["FIN Flag Count", "SYN Flag Count", "ACK Flag Count"]:
            assert d[flag] == 0


class TestHeaderLengths:
    def test_fwd_header_length(self):
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)
        _update(rec, 100, 40, 0, True, 0.1)
        d = rec.to_dict()
        assert d["Fwd Header Length"] == 80.0
        assert d["Fwd Header Length.1"] == 80.0  # CICFlowMeter duplicate col

    def test_bwd_header_length(self):
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)
        _update(rec, 100, 20, 0, False, 0.1)
        _update(rec, 100, 20, 0, False, 0.2)
        d = rec.to_dict()
        assert d["Bwd Header Length"] == 40.0


class TestToDictColumns:
    def test_all_live_computable_present(self):
        rec = _make_record()
        _update(rec, 100, 40, 0x02, True, 0.0)
        _update(rec, 100, 40, 0x10, False, 0.5)
        d = rec.to_dict()
        for col in LIVE_COMPUTABLE_FEATURES:
            assert col in d, f"Missing column: {col}"

    def test_destination_port_present(self):
        rec = _make_record(dst_port=443)
        d = rec.to_dict()
        assert d["Destination Port"] == 443

    def test_source_ip_destination_ip_present(self):
        rec = _make_record(src_ip="192.168.1.100", dst_ip="10.0.0.1")
        d = rec.to_dict()
        assert d["Source IP"] == "192.168.1.100"
        assert d["Destination IP"] == "10.0.0.1"

class TestInitWinBytes:

    def test_init_win_fwd_captured_first_packet(self):
        rec = _make_record()
        rec.update(60, 40, 0x02, True, BASE_TS, ip_hdr_len=20, tcp_window=29200)
        d = rec.to_dict()
        assert d["Init_Win_bytes_forward"] == 29200.0

    def test_init_win_fwd_not_overwritten_by_later_packets(self):
        rec = _make_record()
        rec.update(60, 40, 0x02, True, BASE_TS, ip_hdr_len=20, tcp_window=29200)
        rec.update(60, 40, 0x10, True, BASE_TS + 0.1, ip_hdr_len=20, tcp_window=8192)
        d = rec.to_dict()
        assert d["Init_Win_bytes_forward"] == 29200.0  # first fwd unchanged

    def test_init_win_bwd_captured_first_bwd_packet(self):
        rec = _make_record()
        rec.update(60, 40, 0x02, True, BASE_TS, ip_hdr_len=20, tcp_window=29200)
        rec.update(60, 40, 0x12, False, BASE_TS + 0.1, ip_hdr_len=20, tcp_window=65535)
        d = rec.to_dict()
        assert d["Init_Win_bytes_backward"] == 65535.0

    def test_init_win_non_tcp_returns_minus_one(self):
        rec = _make_record(proto=17)
        rec.update(100, 28, 0, True, BASE_TS, ip_hdr_len=20, tcp_window=-1)
        d = rec.to_dict()
        assert d["Init_Win_bytes_forward"] == -1.0

    def test_init_win_bwd_minus_one_when_no_bwd_packets(self):
        rec = _make_record()
        rec.update(60, 40, 0x02, True, BASE_TS, ip_hdr_len=20, tcp_window=29200)
        d = rec.to_dict()
        assert d["Init_Win_bytes_backward"] == -1.0  # no bwd packet yet


class TestActDataPktFwd:

    def test_counts_fwd_packets_with_payload(self):
        rec = _make_record()
        # pkt_len=100, header_len=40 -> payload=60 (data packet)
        _update(rec, 100, 40, 0, True, 0.0)
        # pkt_len=40, header_len=40 -> payload=0 (pure ACK)
        _update(rec, 40, 40, 0x10, True, 0.1)
        d = rec.to_dict()
        assert d["act_data_pkt_fwd"] == 1.0

    def test_excludes_bwd_packets(self):
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)   # fwd, payload=60
        _update(rec, 100, 40, 0, False, 0.1)  # bwd, not counted
        d = rec.to_dict()
        assert d["act_data_pkt_fwd"] == 1.0

    def test_all_data_packets(self):
        rec = _make_record()
        for i in range(5):
            _update(rec, 100, 40, 0, True, float(i) * 0.1)
        d = rec.to_dict()
        assert d["act_data_pkt_fwd"] == 5.0

    def test_zero_when_all_pure_ack(self):
        rec = _make_record()
        _update(rec, 40, 40, 0x10, True, 0.0)  # payload=0
        _update(rec, 40, 40, 0x10, True, 0.1)  # payload=0
        d = rec.to_dict()
        assert d["act_data_pkt_fwd"] == 0.0


class TestMinSegSizeFwd:

    def test_min_ip_header_length(self):
        rec = _make_record()
        # First fwd: ip_hdr_len=20 (no options)
        rec.update(100, 40, 0, True, BASE_TS, ip_hdr_len=20, tcp_window=-1)
        # Second fwd: ip_hdr_len=24 (1 option word)
        rec.update(100, 44, 0, True, BASE_TS + 0.1, ip_hdr_len=24, tcp_window=-1)
        d = rec.to_dict()
        assert d["min_seg_size_forward"] == 20.0  # minimum is 20

    def test_larger_ip_header_first(self):
        rec = _make_record()
        rec.update(100, 44, 0, True, BASE_TS, ip_hdr_len=24, tcp_window=-1)
        rec.update(100, 40, 0, True, BASE_TS + 0.1, ip_hdr_len=20, tcp_window=-1)
        d = rec.to_dict()
        assert d["min_seg_size_forward"] == 20.0

    def test_excludes_bwd_packets(self):
        rec = _make_record()
        rec.update(100, 40, 0, True, BASE_TS, ip_hdr_len=32, tcp_window=-1)
        rec.update(100, 40, 0, False, BASE_TS + 0.1, ip_hdr_len=20, tcp_window=-1)
        d = rec.to_dict()
        assert d["min_seg_size_forward"] == 32.0  # bwd not counted

    def test_zero_when_no_fwd_packets(self):
        rec = _make_record()
        d = rec.to_dict()
        assert d["min_seg_size_forward"] == 0.0


class TestSubflowAliases:

    def test_subflow_fwd_packets_equals_total_fwd(self):
        rec = _make_record()
        for i in range(3):
            _update(rec, 100, 40, 0, True, float(i))
        d = rec.to_dict()
        assert d["Subflow Fwd Packets"] == d["Total Fwd Packets"]

    def test_subflow_fwd_bytes_equals_total_fwd_len(self):
        rec = _make_record()
        for i in range(3):
            _update(rec, 200, 40, 0, True, float(i))
        d = rec.to_dict()
        assert d["Subflow Fwd Bytes"] == d["Total Length of Fwd Packets"]

    def test_subflow_bwd_packets_equals_total_bwd(self):
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)
        _update(rec, 100, 40, 0, False, 0.1)
        _update(rec, 100, 40, 0, False, 0.2)
        d = rec.to_dict()
        assert d["Subflow Bwd Packets"] == d["Total Backward Packets"]

    def test_subflow_bwd_bytes_equals_total_bwd_len(self):
        rec = _make_record()
        _update(rec, 100, 40, 0, True, 0.0)
        _update(rec, 300, 40, 0, False, 0.1)
        d = rec.to_dict()
        assert d["Subflow Bwd Bytes"] == d["Total Length of Bwd Packets"]
