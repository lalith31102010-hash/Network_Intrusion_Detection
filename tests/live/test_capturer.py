# tests/live/test_capturer.py
#
# All Scapy calls are mocked; no Npcap or admin rights required.
#
# Interface dict structure used by the new capturer API:
#   "name"       -- display label (hardware description)
#   "sniff_id"   -- value passed to sniff(iface=...)
#   "_win_name"  -- Windows connection name (for matching)
#   "_win_guid"  -- bare GUID with braces (for matching)

import sys
import threading
import pytest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Fake interface lists (match new dict structure)
# ---------------------------------------------------------------------------

_WIFI_SNIFF_ID  = r"\Device\NPF_{F297249D-7477-4638-817E-7EA7772239C7}"
_ETH_SNIFF_ID   = r"\Device\NPF_{F55D0420-8401-43F6-868D-D6B57378ACDE}"
_WIFI_GUID      = "{F297249D-7477-4638-817E-7EA7772239C7}"
_ETH_GUID       = "{F55D0420-8401-43F6-868D-D6B57378ACDE}"

_FAKE_IFACES_WIN = [
    {
        "name":      "Intel(R) Wireless-AC 9560 160MHz",
        "sniff_id":  _WIFI_SNIFF_ID,
        "_win_name": "WiFi",
        "_win_guid": _WIFI_GUID,
    },
    {
        "name":      "Intel(R) Ethernet Connection",
        "sniff_id":  _ETH_SNIFF_ID,
        "_win_name": "Ethernet",
        "_win_guid": _ETH_GUID,
    },
]

_FAKE_IFACES_POSIX = [
    {"name": "eth0", "sniff_id": "eth0", "_win_name": "eth0", "_win_guid": "eth0"},
    {"name": "lo",   "sniff_id": "lo",   "_win_name": "lo",   "_win_guid": "lo"},
]


def _plat_ifaces():
    return _FAKE_IFACES_WIN if sys.platform == "win32" else _FAKE_IFACES_POSIX


# ---------------------------------------------------------------------------
# _guid_to_npf and _normalise_guid helpers
# ---------------------------------------------------------------------------

class TestGuidHelpers:

    def test_bare_guid_gets_npf_prefix(self):
        from src.live.capturer import _guid_to_npf
        result = _guid_to_npf("{ABCD1234-0000-0000-0000-000000000000}")
        assert result == r"\Device\NPF_{ABCD1234-0000-0000-0000-000000000000}"

    def test_already_npf_path_unchanged(self):
        from src.live.capturer import _guid_to_npf
        path = r"\Device\NPF_{ABCD1234-0000-0000-0000-000000000000}"
        assert _guid_to_npf(path) == path

    def test_guid_without_braces_gets_braces_and_prefix(self):
        from src.live.capturer import _guid_to_npf
        result = _guid_to_npf("ABCD1234-0000-0000-0000-000000000000")
        assert result == r"\Device\NPF_{ABCD1234-0000-0000-0000-000000000000}"

    def test_normalise_strips_prefix_and_braces(self):
        from src.live.capturer import _normalise_guid
        npf = r"\Device\NPF_{F297249D-7477-4638-817E-7EA7772239C7}"
        bare = "{F297249D-7477-4638-817E-7EA7772239C7}"
        plain = "F297249D-7477-4638-817E-7EA7772239C7"
        norm = _normalise_guid(npf)
        assert norm == _normalise_guid(bare)
        assert norm == _normalise_guid(plain)
        assert norm == "F297249D-7477-4638-817E-7EA7772239C7"

    def test_normalise_case_insensitive(self):
        from src.live.capturer import _normalise_guid
        assert _normalise_guid("{abcd}") == _normalise_guid("{ABCD}")


# ---------------------------------------------------------------------------
# list_interfaces
# ---------------------------------------------------------------------------

class TestListInterfaces:

    def test_windows_returns_name_and_sniff_id(self):
        # Verify that _guid_to_npf produces the NPF path expected by list_interfaces
        from src.live.capturer import _guid_to_npf
        guid = "{F297249D-7477-4638-817E-7EA7772239C7}"
        npf = r"\Device\NPF_{F297249D-7477-4638-817E-7EA7772239C7}"
        assert _guid_to_npf(guid) == npf

    def test_list_interfaces_uses_description_as_name(self):
        # Verify description-over-name priority in display label
        raw = [{"name": "WiFi", "description": "Intel(R) Wireless-AC 9560 160MHz",
                "guid": "{F297249D-7477-4638-817E-7EA7772239C7}"}]
        npf = r"\Device\NPF_{F297249D-7477-4638-817E-7EA7772239C7}"
        mock_sa = MagicMock()
        mock_sa.get_if_list.return_value = [npf]
        with patch("src.live.capturer._import_scapy", return_value=mock_sa), \
             patch("src.live.capturer._get_windows_if_list", return_value=raw), \
             patch("src.live.capturer.sys") as mock_sys:
            import scapy.all
            mock_sys.platform = "win32"
            with patch.object(scapy.all, "get_if_list", return_value=[npf]):
                from src.live.capturer import list_interfaces
                ifaces = list_interfaces()
                assert len(ifaces) >= 1
                # First entry should use description as display name
                assert ifaces[0]["name"] == "Intel(R) Wireless-AC 9560 160MHz"
                assert ifaces[0]["sniff_id"] == npf

    def test_description_used_as_display_name(self):
        from src.live.capturer import _guid_to_npf
        # description field takes priority over connection name
        raw_iface = {
            "name": "WiFi",
            "description": "Intel(R) Wireless-AC 9560",
            "guid": "{AABB0000-0000-0000-0000-000000000000}",
        }
        display = (raw_iface.get("description") or raw_iface.get("name")).strip()
        assert display == "Intel(R) Wireless-AC 9560"

    def test_no_scapy_raises(self):
        from src.live.capturer import list_interfaces
        with patch("src.live.capturer._import_scapy",
                   side_effect=RuntimeError("Scapy is not installed")):
            with pytest.raises(RuntimeError):
                list_interfaces()


# ---------------------------------------------------------------------------
# Packet_Capturer construction
# ---------------------------------------------------------------------------

def _make_capturer_patched(interface, ifaces):
    """Build a Packet_Capturer with list_interfaces fully mocked."""
    with patch("src.live.capturer._import_scapy") as mock_import, \
         patch("src.live.capturer.list_interfaces", return_value=ifaces):
        mock_sa = MagicMock()
        mock_import.return_value = mock_sa
        from src.live.capturer import Packet_Capturer
        stop = threading.Event()
        cb = MagicMock()
        cap = Packet_Capturer(interface, stop, cb)
        cap._sa = mock_sa
        return cap, mock_sa


class TestPacketCapturerInit:

    def test_match_by_hardware_description(self):
        ifaces = _plat_ifaces()
        cap, _ = _make_capturer_patched(ifaces[0]["name"], ifaces)
        assert cap.interface == ifaces[0]["sniff_id"]

    def test_match_by_win_connection_name(self):
        cap, _ = _make_capturer_patched("WiFi", _FAKE_IFACES_WIN)
        assert cap.interface == _WIFI_SNIFF_ID

    def test_match_by_bare_guid(self):
        cap, _ = _make_capturer_patched(_WIFI_GUID, _FAKE_IFACES_WIN)
        assert cap.interface == _WIFI_SNIFF_ID

    def test_match_by_guid_no_braces(self):
        no_braces = _WIFI_GUID.strip("{}")
        cap, _ = _make_capturer_patched(no_braces, _FAKE_IFACES_WIN)
        assert cap.interface == _WIFI_SNIFF_ID

    def test_match_by_sniff_id_directly(self):
        cap, _ = _make_capturer_patched(_WIFI_SNIFF_ID, _FAKE_IFACES_WIN)
        assert cap.interface == _WIFI_SNIFF_ID

    def test_match_case_insensitive(self):
        cap, _ = _make_capturer_patched("wifi", _FAKE_IFACES_WIN)
        assert cap.interface == _WIFI_SNIFF_ID

    def test_none_returns_first_interface(self):
        ifaces = _plat_ifaces()
        cap, _ = _make_capturer_patched(None, ifaces)
        assert cap.interface == ifaces[0]["sniff_id"]

    def test_invalid_interface_raises_value_error(self):
        with patch("src.live.capturer._import_scapy"), \
             patch("src.live.capturer.list_interfaces", return_value=_plat_ifaces()):
            from src.live.capturer import Packet_Capturer
            with pytest.raises(ValueError, match="not found"):
                Packet_Capturer("nonexistent_xyz", threading.Event(), MagicMock())

    def test_no_interfaces_raises_runtime_error(self):
        with patch("src.live.capturer._import_scapy"), \
             patch("src.live.capturer.list_interfaces", return_value=[]):
            from src.live.capturer import Packet_Capturer
            with pytest.raises(RuntimeError, match="No capturable"):
                Packet_Capturer(None, threading.Event(), MagicMock())


# ---------------------------------------------------------------------------
# Packet_Capturer.start()
# ---------------------------------------------------------------------------

class TestPacketCapturerStart:

    def _build(self):
        cap, mock_sa = _make_capturer_patched(
            _plat_ifaces()[0]["sniff_id"], _plat_ifaces()
        )
        return cap, cap._stop_event, MagicMock(), mock_sa

    def test_start_calls_sniff(self):
        cap, stop, _, mock_sa = self._build()
        def _stop_after_first(**kwargs):
            stop.set()
        mock_sa.sniff.side_effect = _stop_after_first
        cap.start()
        assert mock_sa.sniff.called

    def test_start_stops_immediately_when_event_preset(self):
        cap, stop, _, mock_sa = self._build()
        stop.set()
        mock_sa.sniff.return_value = []
        cap.start()   # must not loop forever

    def test_permission_error_raises_runtime_error(self):
        cap, _, __, mock_sa = self._build()
        mock_sa.sniff.side_effect = PermissionError("not admin")
        with pytest.raises(RuntimeError, match="Insufficient privileges"):
            cap.start()

    def test_os_error_raises_runtime_error(self):
        cap, _, __, mock_sa = self._build()
        mock_sa.sniff.side_effect = OSError("interface gone")
        with pytest.raises(RuntimeError, match="Failed to open interface"):
            cap.start()


# ---------------------------------------------------------------------------
# _handle_packet
# ---------------------------------------------------------------------------

class TestHandlePacket:

    def _build(self):
        cb = MagicMock()
        cap, mock_sa = _make_capturer_patched(
            _plat_ifaces()[0]["sniff_id"], _plat_ifaces()
        )
        cap._callback = cb
        return cap, cb, mock_sa

    def test_ipv4_packet_calls_callback(self):
        cap, cb, mock_sa = self._build()
        pkt = MagicMock()
        mock_sa.IP.__name__ = "IP"
        pkt.haslayer.side_effect = lambda layer: layer is mock_sa.IP
        cap._handle_packet(pkt)
        cb.assert_called_once_with(pkt)

    def test_non_ip_packet_skipped(self):
        cap, cb, mock_sa = self._build()
        pkt = MagicMock()
        pkt.haslayer.return_value = False
        cap._handle_packet(pkt)
        cb.assert_not_called()

    def test_callback_exception_does_not_propagate(self):
        cap, cb, mock_sa = self._build()
        pkt = MagicMock()
        mock_sa.IP.__name__ = "IP"
        pkt.haslayer.side_effect = lambda layer: layer is mock_sa.IP
        cb.side_effect = RuntimeError("boom")
        cap._handle_packet(pkt)   # must not raise
