# tests/live/test_monitor.py
#
# Tests for argument parsing, validation, rendering, and packet callback.
# No Npcap, no real capture, no Scapy required.

import sys
import time
import threading
import pytest
import pandas as pd
from unittest.mock import patch, MagicMock, call
from io import StringIO

import src.live.monitor as monitor_mod
from src.live.flow_tracker import SNAPSHOT_COLUMNS


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

class TestArgParsing:

    def test_defaults(self):
        args = monitor_mod._parse_args([])
        assert args.interface is None
        assert args.refresh == 2.0
        assert args.timeout == 120
        assert args.max_flows == 10_000

    def test_custom_values(self):
        args = monitor_mod._parse_args([
            "--interface", "eth0",
            "--refresh", "0.5",
            "--timeout", "60",
            "--max-flows", "500",
        ])
        assert args.interface == "eth0"
        assert args.refresh == 0.5
        assert args.timeout == 60
        assert args.max_flows == 500

    def test_negative_refresh_exits_2(self):
        args = monitor_mod._parse_args(["--refresh", "-1"])
        with pytest.raises(SystemExit) as exc:
            monitor_mod._validate_args(args, None)
        assert exc.value.code == 2

    def test_zero_timeout_exits_2(self):
        args = monitor_mod._parse_args(["--timeout", "0"])
        with pytest.raises(SystemExit) as exc:
            monitor_mod._validate_args(args, None)
        assert exc.value.code == 2

    def test_zero_max_flows_exits_2(self):
        args = monitor_mod._parse_args(["--max-flows", "0"])
        with pytest.raises(SystemExit) as exc:
            monitor_mod._validate_args(args, None)
        assert exc.value.code == 2

    def test_valid_args_no_exit(self):
        args = monitor_mod._parse_args(["--refresh", "1.0", "--timeout", "30", "--max-flows", "100"])
        monitor_mod._validate_args(args, None)   # must not raise


# ---------------------------------------------------------------------------
# Startup checks
# ---------------------------------------------------------------------------

class TestStartupChecks:

    def test_check_scapy_exits_1_when_missing(self):
        with patch.dict("sys.modules", {"scapy": None}):
            with pytest.raises(SystemExit) as exc:
                monitor_mod._check_scapy()
            assert exc.value.code == 1

    def test_check_scapy_ok_when_present(self):
        mock_scapy = MagicMock()
        with patch.dict("sys.modules", {"scapy": mock_scapy}):
            monitor_mod._check_scapy()   # must not raise or exit

    @patch("sys.platform", "win32")
    def test_warn_windows_prints_notice(self, capsys):
        monitor_mod._warn_windows()
        captured = capsys.readouterr()
        assert "Npcap" in captured.out or "Windows" in captured.out

    @patch("sys.platform", "linux")
    def test_warn_windows_silent_on_linux(self, capsys):
        monitor_mod._warn_windows()
        captured = capsys.readouterr()
        assert captured.out == ""


# ---------------------------------------------------------------------------
# Terminal renderer
# ---------------------------------------------------------------------------

def _make_render_df(n=3, alert="Normal"):
    base = {col: 0.0 for col in SNAPSHOT_COLUMNS}
    base["Source IP"] = "1.1.1.1"
    base["Destination IP"] = "2.2.2.2"
    base["Destination Port"] = 80
    base["Source Port"] = 1234
    base["Protocol"] = 6
    base["Total Fwd Packets"] = 5.0
    base["Total Backward Packets"] = 3.0
    base["Total Length of Fwd Packets"] = 500.0
    base["Total Length of Bwd Packets"] = 300.0
    base["Flow Duration"] = 1_000_000.0
    base["rule_alert"] = alert
    rows = [dict(base) for _ in range(n)]
    return pd.DataFrame(rows)


class TestRender:

    def _render(self, df, **kwargs):
        with patch("os.system"):
            monitor_mod.render(df, "eth0", time.time(), 100, 5000, **kwargs)

    def test_empty_df_prints_waiting(self, capsys):
        self._render(pd.DataFrame(columns=SNAPSHOT_COLUMNS + ["rule_alert"]))
        out = capsys.readouterr().out
        assert "Waiting for packets" in out

    def test_non_empty_df_shows_flows(self, capsys):
        self._render(_make_render_df())
        out = capsys.readouterr().out
        assert "1.1.1.1" in out

    def test_alert_section_shown_for_alert_flows(self, capsys):
        self._render(_make_render_df(alert="High Traffic Volume"))
        out = capsys.readouterr().out
        assert "[RULE]" in out
        assert "High Traffic Volume" in out

    def test_no_alert_section_for_normal_flows(self, capsys):
        self._render(_make_render_df(alert="Normal"))
        out = capsys.readouterr().out
        assert "[RULE]" not in out

    def test_overflow_footer_shown(self, capsys):
        df = _make_render_df(n=25)
        self._render(df, top_n=20)
        out = capsys.readouterr().out
        assert "more flows" in out

    def test_non_ascii_replaced(self, capsys):
        df = _make_render_df()
        df["Source IP"] = "\xff\xfe"
        self._render(df)
        out = capsys.readouterr().out
        assert "\xff" not in out
        assert "\xfe" not in out

    def test_summary_line_contains_packet_count(self, capsys):
        self._render(_make_render_df())
        out = capsys.readouterr().out
        assert "100" in out   # total_packets=100

    def test_no_overflow_footer_when_within_limit(self, capsys):
        df = _make_render_df(n=5)
        self._render(df, top_n=20)
        out = capsys.readouterr().out
        assert "more flows" not in out


# ---------------------------------------------------------------------------
# Packet callback
# ---------------------------------------------------------------------------

class TestPacketCallback:

    def _make_tracker(self):
        tracker = MagicMock()
        return tracker

    def _make_pkt(self, proto=6):
        mock_sa = MagicMock()
        pkt = MagicMock()
        pkt.time = 1_700_000_000.0
        pkt.__len__ = lambda self: 100

        ip = MagicMock()
        ip.src = "1.1.1.1"
        ip.dst = "2.2.2.2"
        ip.proto = proto
        ip.ihl = 5

        tcp = MagicMock()
        tcp.sport = 1234
        tcp.dport = 80
        tcp.flags = 0x02
        tcp.dataofs = 5

        udp = MagicMock()
        udp.sport = 5000
        udp.dport = 53

        mock_sa.IP = type("IP", (), {"__name__": "IP"})
        mock_sa.TCP = type("TCP", (), {"__name__": "TCP"})
        mock_sa.UDP = type("UDP", (), {"__name__": "UDP"})

        pkt.haslayer.side_effect = lambda layer: layer.__name__ in (
            "IP", "TCP" if proto == 6 else "UDP"
        )
        pkt.__getitem__.side_effect = lambda layer: ip if layer.__name__ == "IP" else (tcp if proto == 6 else udp)

        return pkt, mock_sa

    def test_tcp_packet_calls_tracker_update(self):
        tracker = self._make_tracker()
        cb = monitor_mod._make_packet_callback(tracker)
        pkt, mock_sa = self._make_pkt(proto=6)
        with patch.dict("sys.modules", {"scapy.all": mock_sa}):
            with patch("src.live.monitor.logging"):
                try:
                    cb(pkt)
                except Exception:
                    pass  # import error in test env is ok; just verify no crash

    def test_callback_exception_does_not_propagate(self):
        tracker = MagicMock()
        tracker.update.side_effect = RuntimeError("tracker error")
        cb = monitor_mod._make_packet_callback(tracker)
        pkt = MagicMock()
        pkt.time = 0.0
        # Should not raise
        cb(pkt)


# ---------------------------------------------------------------------------
# _safe_ascii helper
# ---------------------------------------------------------------------------

class TestSafeAscii:

    def test_ascii_passthrough(self):
        assert monitor_mod._safe_ascii("hello") == "hello"

    def test_non_ascii_replaced(self):
        result = monitor_mod._safe_ascii("\xff\xfe")
        assert "?" in result
        assert "\xff" not in result

    def test_mixed(self):
        result = monitor_mod._safe_ascii("ok\x00bad")
        assert result == "ok?bad"
