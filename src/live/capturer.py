# capturer.py - Live packet capture using Scapy.
#
# INTERFACE RESOLUTION (Windows)
# ================================
# get_windows_if_list() returns dicts with:
#   "name"        -- Windows connection name (e.g. "WiFi", "Ethernet")
#   "description" -- hardware description (e.g. "Intel(R) Wireless-AC 9560 160MHz")
#   "guid"        -- bare GUID with braces (e.g. "{F297249D-...}")
#
# scapy.all.get_if_list() returns NPF device paths:
#   r"\Device\NPF_{F297249D-...}"
#
# sniff(iface=...) accepts the NPF path form.
# The fix: build r"\Device\NPF_<guid>" from each entry's guid field.
#
# list_interfaces() exposes a list of dicts:
#   "name"        -- human-readable display label
#                    (description if available, else connection name)
#   "sniff_id"    -- the string to pass to sniff(iface=...)
#
# Packet_Capturer._resolve_interface() matches user input against both
# "name" and "sniff_id" (case-insensitive) and returns the sniff_id.

import logging
import sys
import threading
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy Scapy import helper
# ---------------------------------------------------------------------------

def _import_scapy():
    """Return scapy.all, raising RuntimeError if Scapy is not installed."""
    try:
        import scapy.all as scapy_all
        return scapy_all
    except ImportError:
        raise RuntimeError(
            "Scapy is not installed. Run: pip install scapy"
        )


def _get_windows_if_list():
    """
    Return raw interface dicts from scapy.arch.windows.get_windows_if_list().
    Falls back to [] if unavailable.
    """
    try:
        from scapy.arch.windows import get_windows_if_list
        return get_windows_if_list()
    except Exception:
        return []


def _guid_to_npf(guid: str) -> str:
    """
    Convert a bare Windows GUID to the NPF device path expected by sniff().

    "{ F297249D-...}" -> Device/NPF_{F297249D-...} (NPF device path)
    Already-formatted paths are returned unchanged.
    """
    g = guid.strip()
    if g.lower().startswith(r"\device\npf_"):
        return g
    # Ensure braces
    if not g.startswith("{"):
        g = "{" + g
    if not g.endswith("}"):
        g = g + "}"
    return r"\Device\NPF_" + g


def _normalise_guid(guid: str) -> str:
    """Return uppercase, brace-stripped GUID for comparison."""
    g = guid.strip().upper()
    # Strip NPF prefix if present
    prefix = r"\DEVICE\NPF_"
    if g.startswith(prefix):
        g = g[len(prefix):]
    # Strip braces
    return g.strip("{}")


# ---------------------------------------------------------------------------
# Public helper: enumerate interfaces
# ---------------------------------------------------------------------------

def list_interfaces() -> List[dict]:
    """
    Return available capture interfaces as a list of dicts, each with:
        "name"      -- human-readable label (description or connection name)
        "sniff_id"  -- string to pass to scapy sniff(iface=...)

    On Windows the sniff_id is the NPF device path.
    On POSIX the sniff_id is the interface name (e.g. "eth0").

    Returns [] if Scapy is not installed or no interfaces are found.

    Raises RuntimeError if Scapy is not installed (via _import_scapy).
    """
    _import_scapy()   # raises RuntimeError if Scapy absent

    if sys.platform == "win32":
        raw = _get_windows_if_list()
        # Build set of valid NPF paths from scapy for validation
        try:
            import scapy.all as sa
            valid_npf = set(sa.get_if_list())
        except Exception:
            valid_npf = set()

        result = []
        for iface in raw:
            guid = iface.get("guid", "")
            if not guid:
                continue
            npf = _guid_to_npf(guid)
            # Only include interfaces Scapy can actually open
            if valid_npf and npf not in valid_npf:
                continue
            # Use hardware description as display name when available
            display = (iface.get("description") or iface.get("name") or guid).strip()
            result.append({
                "name":     display,
                "sniff_id": npf,
                # Keep raw fields for matching by connection name or guid
                "_win_name":  iface.get("name", ""),
                "_win_guid":  guid,
            })
        # Fallback: if validation filtered everything, include all
        if not result:
            for iface in raw:
                guid = iface.get("guid", "")
                if not guid:
                    continue
                display = (iface.get("description") or iface.get("name") or guid).strip()
                result.append({
                    "name":     display,
                    "sniff_id": _guid_to_npf(guid),
                    "_win_name":  iface.get("name", ""),
                    "_win_guid":  guid,
                })
        return result

    else:
        # POSIX: interface names are used directly
        import scapy.all as sa
        return [{"name": n, "sniff_id": n, "_win_name": n, "_win_guid": n}
                for n in sa.get_if_list()]


# ---------------------------------------------------------------------------
# Packet_Capturer
# ---------------------------------------------------------------------------

class Packet_Capturer:
    """
    Captures live IPv4 packets from a network interface using Scapy.

    Parameters:
        interface   -- interface identifier (friendly name, connection name,
                       bare GUID, or NPF path).  Pass None to use the first
                       available interface (prompt is handled in monitor.py).
        stop_event  -- threading.Event; when set, capture stops within ~2 s.
        callback    -- callable(pkt) called for each IPv4 packet.
                       Callback exceptions are logged; capture continues.

    Raises:
        RuntimeError -- Scapy not installed, Npcap missing, or no interfaces.
        ValueError   -- specified interface not found in available list.
    """

    def __init__(
        self,
        interface: Optional[str],
        stop_event: threading.Event,
        callback: Callable,
    ) -> None:
        sa = _import_scapy()
        self._stop_event = stop_event
        self._callback = callback
        self._interface = self._resolve_interface(interface)
        self._sa = sa

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """
        Begin capturing.  Blocks until stop_event is set.

        Raises:
            RuntimeError -- on PermissionError / OSError (insufficient
                            privileges or Npcap not installed).
        """
        logger.info("Packet_Capturer: starting on %s", self._interface)
        try:
            # First sniff call; stop_filter exits when stop_event is set
            self._sa.sniff(
                iface=self._interface,
                prn=self._handle_packet,
                store=False,
                stop_filter=lambda _p: self._stop_event.is_set(),
                timeout=1,
                count=0,
            )
            # Loop so stop_event is checked reliably between timeouts
            while not self._stop_event.is_set():
                self._sa.sniff(
                    iface=self._interface,
                    prn=self._handle_packet,
                    store=False,
                    stop_filter=lambda _p: self._stop_event.is_set(),
                    timeout=1,
                    count=0,
                )
        except PermissionError as exc:
            raise RuntimeError(
                f"Insufficient privileges to capture on '{self._interface}'. "
                "Run as Administrator and verify Npcap is installed "
                "(https://npcap.com)."
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                f"Failed to open interface '{self._interface}': {exc}. "
                "Run as Administrator and verify Npcap is installed "
                "(https://npcap.com)."
            ) from exc
        finally:
            logger.info("Packet_Capturer: stopped on %s", self._interface)

    def stop(self) -> None:
        """Signal the capture loop to stop."""
        self._stop_event.set()

    @property
    def interface(self) -> str:
        """The resolved sniff_id used for capture."""
        return self._interface

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _handle_packet(self, pkt) -> None:
        """Deliver IPv4 packets to callback; log and discard callback errors."""
        try:
            if not pkt.haslayer(self._sa.IP):
                return
            self._callback(pkt)
        except Exception as exc:
            logger.warning(
                "Packet_Capturer: callback raised %s: %s", type(exc).__name__, exc
            )

    def _resolve_interface(self, interface: Optional[str]) -> str:
        """
        Return the sniff_id for the requested interface.

        Matching order (case-insensitive):
          1. hardware description  ("name" in list_interfaces())
          2. Windows connection name ("_win_name")
          3. bare GUID             ("_win_guid", with/without braces)
          4. sniff_id / NPF path   ("sniff_id")

        Returns the sniff_id of the matched entry.

        Raises:
            RuntimeError -- no interfaces available at all.
            ValueError   -- interface string not matched.
        """
        available = list_interfaces()
        if not available:
            raise RuntimeError(
                "No capturable network interfaces were found. "
                "Ensure Npcap is installed and run as Administrator."
            )

        if interface is None:
            return available[0]["sniff_id"]

        needle = interface.strip()
        needle_lower = needle.lower()
        needle_norm_guid = _normalise_guid(needle)

        for entry in available:
            if entry["name"].lower() == needle_lower:
                return entry["sniff_id"]
            if entry.get("_win_name", "").lower() == needle_lower:
                return entry["sniff_id"]
            if _normalise_guid(entry.get("_win_guid", "")) == needle_norm_guid:
                return entry["sniff_id"]
            if entry["sniff_id"].lower() == needle_lower:
                return entry["sniff_id"]

        # Build a useful error listing
        lines = [
            f"  [{i+1}] {e['name']}  (sniff_id: {e['sniff_id']})"
            for i, e in enumerate(available)
        ]
        raise ValueError(
            f"Interface '{interface}' not found.\n"
            "Available interfaces:\n" + "\n".join(lines)
        )
