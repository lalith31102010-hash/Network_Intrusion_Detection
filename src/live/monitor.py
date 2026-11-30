# monitor.py - Live monitoring orchestrator and terminal renderer.
#
# Entry point: python -m src.live.monitor [options]
#
# Architecture:
#   Main thread  -- render loop (snapshot -> rule engine -> display)
#   Capture thread -- Packet_Capturer.start() -> Flow_Tracker.update()
#
# The capture thread runs until stop_event is set (Ctrl+C or unhandled error).
# The main thread calls snapshot() + analyze() every --refresh seconds and
# renders results to the terminal.

import argparse
import os
import sys
import threading
import time
import logging
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ML cumulative session statistics
# ---------------------------------------------------------------------------

class _SessionStats:
    """
    Cumulative counters across the entire monitoring session.
    One instance is created at startup and updated every render cycle.
    Per-cycle values are stored separately for the current-cycle status line.
    """
    __slots__ = (
        # Cumulative (whole session)
        'total_inference_calls',   # times predict_batch was invoked
        'total_predictions',       # total Prediction objects produced
        'new_accepted',            # predictions NOT suppressed by store
        'benign_total',            # cumulative BENIGN count (accepted only)
        'attack_total',            # cumulative attack count (accepted only)
        'suppressed_total',        # cumulative suppressed count
        'error_total',             # cumulative error count
        # Latest cycle (overwritten each cycle)
        'cycle_snapshot_flows',
        'cycle_eligible_flows',
        'cycle_new',
        'cycle_benign',
        'cycle_attack',
        'cycle_suppressed',
        'cycle_errors',
        # Recent predictions list (most recent N, all classes)
        'recent_predictions',
    )

    def __init__(self):
        self.total_inference_calls = 0
        self.total_predictions     = 0
        self.new_accepted          = 0
        self.benign_total          = 0
        self.attack_total          = 0
        self.suppressed_total      = 0
        self.error_total           = 0
        self.cycle_snapshot_flows  = 0
        self.cycle_eligible_flows  = 0
        self.cycle_new             = 0
        self.cycle_benign          = 0
        self.cycle_attack          = 0
        self.cycle_suppressed      = 0
        self.cycle_errors          = 0
        self.recent_predictions    = []  # list of Prediction, capped at 20

    def update_cycle(self, snapshot_flows, eligible_flows,
                     all_preds, new_preds, errors=0):
        """Called once per render cycle with this cycle's inference results."""
        self.total_inference_calls += 1
        self.total_predictions     += len(all_preds)
        suppressed = len(all_preds) - len(new_preds)
        new_benign  = sum(1 for p in new_preds if not p.is_attack)
        new_attack  = sum(1 for p in new_preds if p.is_attack)

        self.new_accepted      += len(new_preds)
        self.benign_total      += new_benign
        self.attack_total      += new_attack
        self.suppressed_total  += suppressed
        self.error_total       += errors

        self.cycle_snapshot_flows = snapshot_flows
        self.cycle_eligible_flows = eligible_flows
        self.cycle_new            = len(new_preds)
        self.cycle_benign         = new_benign
        self.cycle_attack         = new_attack
        self.cycle_suppressed     = suppressed
        self.cycle_errors         = errors

        # Keep the 20 most recent accepted predictions (all labels)
        self.recent_predictions.extend(new_preds)
        if len(self.recent_predictions) > 20:
            self.recent_predictions = self.recent_predictions[-20:]

# ---------------------------------------------------------------------------
# Startup dependency checks (run before any other local import)
# ---------------------------------------------------------------------------

def _check_scapy() -> None:
    """Exit with code 1 if Scapy is not importable."""
    try:
        import scapy  # noqa: F401
    except ImportError:
        print("Scapy is not installed. Run: pip install scapy", file=sys.stderr)
        sys.exit(1)


def _warn_windows() -> None:
    """Print a one-time Npcap/admin notice on Windows."""
    if sys.platform == "win32":
        print(
            "Windows detected. Npcap must be installed (https://npcap.com) "
            "and this script should be run as Administrator for packet capture."
        )


# ---------------------------------------------------------------------------
# Interface selection (interactive prompt)
# ---------------------------------------------------------------------------

def _prompt_interface() -> str:
    """
    List available interfaces and prompt the user to pick one.
    Returns the GUID of the selected interface.
    Exits with code 1 if no interfaces are available.
    """
    from src.live.capturer import list_interfaces
    ifaces = list_interfaces()
    if not ifaces:
        print(
            "No capturable network interfaces found. "
            "Ensure Npcap is installed and run as Administrator.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("\nAvailable network interfaces:")
    for i, iface in enumerate(ifaces, start=1):
        print(f"  [{i}] {iface['name']}  ({iface['sniff_id']})")

    while True:
        try:
            choice = input(f"\nSelect interface [1-{len(ifaces)}]: ").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(ifaces):
                return ifaces[idx]["sniff_id"]
        except (ValueError, EOFError):
            pass
        print(f"Please enter a number between 1 and {len(ifaces)}.")


# ---------------------------------------------------------------------------
# Terminal renderer
# ---------------------------------------------------------------------------

_PROTO_MAP = {6: "TCP", 17: "UDP", 1: "ICMP"}


def _safe_ascii(value: str) -> str:
    """Replace non-printable-ASCII characters with '?'."""
    return "".join(c if 32 <= ord(c) <= 126 else "?" for c in str(value))


def render(
    df,
    interface: str,
    start_time: float,
    total_packets: int,
    total_bytes: int,
    top_n: int = 20,
    ml_predictions=None,
    ml_stats=None,   # _SessionStats instance or None
) -> None:
    """
    Clear the terminal and render the current flow snapshot.

    Parameters:
        df            -- DataFrame from Live_Rule_Engine.analyze() (may be empty)
        interface     -- display name of the capture interface
        start_time    -- Unix timestamp when capture started
        total_packets -- total packets processed so far
        total_bytes   -- total bytes processed so far
        top_n         -- max rows to show in the flow table
    """
    os.system("cls" if sys.platform == "win32" else "clear")

    elapsed = int(time.time() - start_time)
    iface_display = _safe_ascii(interface)

    print(f"=== NIDS Live Monitor | Interface: {iface_display} | Elapsed: {elapsed}s ===")
    print(
        f"Active flows: {len(df)}  |  "
        f"Packets: {total_packets}  |  "
        f"Bytes: {total_bytes}"
    )
    if ml_stats is not None:
        s = ml_stats
        print(
            f"ML [session] "
            f"calls={s.total_inference_calls}  "
            f"generated={s.total_predictions}  "
            f"new={s.new_accepted}  "
            f"BENIGN={s.benign_total}  "
            f"attacks={s.attack_total}  "
            f"dupes={s.suppressed_total}  "
            f"errors={s.error_total}"
        )
        print(
            f"ML [cycle]   "
            f"flows={s.cycle_snapshot_flows}  "
            f"eligible={s.cycle_eligible_flows}  "
            f"new={s.cycle_new}  "
            f"BENIGN={s.cycle_benign}  "
            f"attacks={s.cycle_attack}  "
            f"dupes={s.cycle_suppressed}  "
            f"errors={s.cycle_errors}"
        )
    print()

    if df is None or len(df) == 0:
        print(f"Waiting for packets on interface {iface_display}...")
        return

    # Sort by total packets descending
    total_col = "Total Fwd Packets"
    if total_col in df.columns:
        display_df = df.sort_values(total_col, ascending=False).head(top_n)
    else:
        display_df = df.head(top_n)

    # Header
    print(f"{'Flow':50s}  {'Pkts':>6}  {'Bytes':>9}  {'Duration':>8}  {'Alert':20s}")
    print("-" * 100)

    alerts = []
    for _, row in display_df.iterrows():
        src_ip = _safe_ascii(row.get("Source IP", "?"))
        dst_ip = _safe_ascii(row.get("Destination IP", "?"))
        src_port = int(row.get("Source Port", 0))
        dst_port = int(row.get("Destination Port", 0))
        proto_num = int(row.get("Protocol", 0))
        proto = _PROTO_MAP.get(proto_num, str(proto_num))

        fwd_pkts = int(row.get("Total Fwd Packets", 0))
        bwd_pkts = int(row.get("Total Backward Packets", 0))
        total_pkt = fwd_pkts + bwd_pkts

        total_b = int(row.get("Total Length of Fwd Packets", 0)) + int(row.get("Total Length of Bwd Packets", 0))
        duration_us = float(row.get("Flow Duration", 0))
        duration_s = duration_us / 1_000_000

        rule_alert = _safe_ascii(row.get("rule_alert", "Normal"))

        flow_str = f"{src_ip}:{src_port} -> {dst_ip}:{dst_port}/{proto}"
        print(
            f"{flow_str[:50]:50s}  {total_pkt:>6}  {total_b:>9}  {duration_s:>7.1f}s  {rule_alert:20s}"
        )

        if rule_alert != "Normal":
            alerts.append((flow_str, total_pkt, total_b, duration_s, rule_alert))

    total_flows = len(df)
    if total_flows > top_n:
        print(f"... and {total_flows - top_n} more flows")

    if alerts:
        print()
        print("=== RULE ALERTS ===")
        for flow_str, pkts, bts, dur, alert in alerts:
            print(f"[RULE]  {alert:25s}  {flow_str[:50]:50s}  pkts={pkts}  bytes={bts}  dur={dur:.1f}s")

    # ML section: show attacks prominently, then recent BENIGN predictions
    if ml_predictions:
        print()
        print("=== ML DETECTIONS (ATTACK) ===")
        for pred in ml_predictions:
            src_ip, dst_ip, sport, dport, proto = pred.flow_key
            proto_str = _PROTO_MAP.get(proto, str(proto))
            flow_str = f"{src_ip}:{sport} -> {dst_ip}:{dport}/{proto_str}"
            print(f"[ML/{pred.model_name[:2].upper()}] {pred.label:20s}  {_safe_ascii(flow_str)[:50]}")

    if ml_stats is not None and ml_stats.recent_predictions:
        # Show up to 5 most recent predictions of any class (newest last -> show last 5)
        recent = ml_stats.recent_predictions[-5:]
        print()
        print("=== ML RECENT CLASSIFICATIONS ===")
        for pred in recent:
            src_ip, dst_ip, sport, dport, proto = pred.flow_key
            proto_str = _PROTO_MAP.get(proto, str(proto))
            flow_str = f"{src_ip}:{sport} -> {dst_ip}:{dport}/{proto_str}"
            tag = "ATTACK" if pred.is_attack else "benign"
            print(f"[ML/{pred.model_name[:2].upper()}:{tag}] {pred.label:12s}  {_safe_ascii(flow_str)[:50]}")


# ---------------------------------------------------------------------------
# Packet callback: extracts fields and feeds Flow_Tracker
# ---------------------------------------------------------------------------

def _make_packet_callback(tracker):
    """Return a callback closure that feeds packets into tracker."""
    def _callback(pkt) -> None:
        try:
            import scapy.all as sa
            ip = pkt[sa.IP]
            src_ip = ip.src
            dst_ip = ip.dst
            proto = ip.proto
            pkt_len = len(pkt)

            # IP header length in bytes (ip.ihl is in 32-bit words)
            ip_hlen = (ip.ihl * 4) if (hasattr(ip, "ihl") and ip.ihl) else 20
            tcp_flags = 0
            transport_hlen = 0
            tcp_window = -1  # -1 = non-TCP

            if proto == 6 and pkt.haslayer(sa.TCP):
                tcp = pkt[sa.TCP]
                src_port = tcp.sport
                dst_port = tcp.dport
                tcp_flags = int(tcp.flags)
                transport_hlen = (tcp.dataofs * 4) if (hasattr(tcp, "dataofs") and tcp.dataofs) else 20
                # TCP window size for Init_Win_bytes tracking
                tcp_window = int(tcp.window) if hasattr(tcp, "window") else -1
            elif proto == 17 and pkt.haslayer(sa.UDP):
                udp = pkt[sa.UDP]
                src_port = udp.sport
                dst_port = udp.dport
                transport_hlen = 8
            else:
                src_port = 0
                dst_port = 0
                transport_hlen = 0

            header_len = ip_hlen + transport_hlen
            timestamp = float(pkt.time)

            tracker.update(
                src_ip, dst_ip, src_port, dst_port, proto,
                pkt_len, header_len, tcp_flags, timestamp,
                ip_hdr_len=ip_hlen,
                tcp_window=tcp_window,
            )
        except Exception as exc:
            logger.debug("Packet callback error: %s", exc)

    return _callback


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m src.live.monitor",
        description="NIDS Live Monitor - captures packets and applies rule-based detection.",
    )
    parser.add_argument("--interface", type=str, default=None,
                        help="Network interface name or GUID")
    parser.add_argument("--refresh", type=float, default=2.0,
                        help="Render refresh interval in seconds (default: 2.0)")
    parser.add_argument("--timeout", type=int, default=120,
                        help="Flow expiry timeout in seconds (default: 120)")
    parser.add_argument("--max-flows", type=int, default=10_000,
                        help="Maximum active flows in memory (default: 10000)")
    parser.add_argument("--ml", action="store_true", default=False,
                        help="Enable live ML inference (Random Forest + Decision Tree)")
    parser.add_argument("--ml-min-packets", type=int, default=5,
                        help="Minimum packets before ML classifies a flow (default: 5)")
    parser.add_argument("--db-path", type=str, default=None,
                        help="SQLite database path (default: reports_friday/live_detections.db)")
    return parser.parse_args(argv)


def _validate_args(args, parser) -> None:
    """Exit with code 2 on invalid argument values."""
    errors = []
    if args.refresh <= 0:
        errors.append(f"--refresh must be > 0, got {args.refresh}")
    if args.timeout <= 0:
        errors.append(f"--timeout must be > 0, got {args.timeout}")
    if args.max_flows <= 0:
        errors.append(f"--max-flows must be > 0, got {args.max_flows}")
    if errors:
        for e in errors:
            print(f"Error: {e}", file=sys.stderr)
        sys.exit(2)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(argv=None) -> None:
    """Run the live monitor.  Intended to be called as __main__."""
    _check_scapy()
    _warn_windows()

    args = _parse_args(argv)
    _validate_args(args, None)

    # Resolve interface
    interface: str
    if args.interface:
        # Validate via capturer; raises ValueError for unknown interface
        from src.live.capturer import Packet_Capturer
        interface = args.interface
    else:
        interface = _prompt_interface()

    # Print startup banner
    import scapy
    print(
        f"\nStarting NIDS Live Monitor\n"
        f"  Interface : {interface}\n"
        f"  Python    : {sys.version.split()[0]}\n"
        f"  Scapy     : {scapy.__version__}\n"
        f"  Refresh   : {args.refresh}s  |  Timeout: {args.timeout}s  |  Max flows: {args.max_flows}\n"
    )
    if sys.platform == "win32":
        print("NOTE: Npcap must be installed and this process must run as Administrator.\n")

    # Initialise components
    from src.live.flow_tracker import Flow_Tracker
    from src.live.live_rule_engine import Live_Rule_Engine
    from src.live.capturer import Packet_Capturer

    tracker = Flow_Tracker(max_flows=args.max_flows, flow_timeout=args.timeout)
    rule_engine = Live_Rule_Engine()
    stop_event = threading.Event()

    # Optional ML inference (--ml flag)
    inferencer = None
    pred_store = None
    session_stats = None
    if args.ml:
        try:
            from src.live.inference import Live_Inferencer
            from src.live.prediction_store import Prediction_Store
            inferencer = Live_Inferencer(min_packets=args.ml_min_packets)
            pred_store = Prediction_Store()
            session_stats = _SessionStats()
            print("ML inference enabled:", inferencer.loaded_algorithms)
            print("Classes:", inferencer.class_names)
        except Exception as exc:
            print(f"WARNING: ML inference unavailable: {exc}", file=sys.stderr)
            inferencer = None

    # Detection history (unified ML + rule events; always created when --ml is used)
    detection_history = None
    if args.ml:
        from src.live.live_config import DETECTION_HISTORY_MAX
        from src.live.detection_history import Detection_History
        import src.live.detection_history as _dh_mod
        detection_history = Detection_History(max_events=DETECTION_HISTORY_MAX)
        _dh_mod._singleton = detection_history   # expose as singleton for future dashboard

    # SQLite event store (always initialised; writes happen only when --ml is active
    # for ML events, but rule events are written regardless of --ml flag)
    event_store = None
    try:
        from src.live.event_store import Live_Event_Store
        event_store = Live_Event_Store(db_path=args.db_path)
        event_store.initialize()
        print(f"Detection database: {event_store._db_path}")
    except Exception as exc:
        print(f"WARNING: SQLite store unavailable: {exc}", file=sys.stderr)
        event_store = None

    callback = _make_packet_callback(tracker)
    capturer = Packet_Capturer(interface, stop_event, callback)

    start_time = time.time()
    capture_exception: list = []   # mutable container for thread exception

    def _capture_thread():
        try:
            capturer.start()
        except Exception as exc:
            capture_exception.append(exc)
            stop_event.set()

    thread = threading.Thread(target=_capture_thread, daemon=True, name="capture")
    thread.start()

    try:
        while not stop_event.is_set():
            snapshot = tracker.snapshot()
            ml_attack_predictions = []

            if not snapshot.empty:
                try:
                    snapshot = rule_engine.analyze(snapshot)
                    # Emit rule-based detection events (non-Normal only)
                    if "rule_alert" in snapshot.columns:
                        from src.live.detection_history import event_from_rule
                        for _, row in snapshot.iterrows():
                            lbl = str(row.get("rule_alert", "Normal"))
                            if lbl != "Normal":
                                evt = event_from_rule(lbl, row.to_dict())
                                if evt is not None:
                                    if detection_history is not None:
                                        detection_history.append(evt)
                                    if event_store is not None:
                                        event_store.write_event(evt)
                except Exception as exc:
                    logger.warning("Rule engine error: %s", exc)

                if inferencer is not None and pred_store is not None:
                    # Drain flows that just became finalized (expired or evicted)
                    # and run ML inference only on them -- avoids repeated inference
                    # on unchanged active flows.
                    finalized_rows = tracker.drain_finalized()
                    eligible = len([
                        r for r in finalized_rows
                        if (r.get('Total Fwd Packets', 0) + r.get('Total Backward Packets', 0))
                        >= inferencer._min_packets
                    ])
                    errors = 0
                    all_preds = []
                    new_preds = []
                    if finalized_rows:
                        try:
                            all_preds = inferencer.predict_rows(finalized_rows)
                            new_preds = pred_store.filter_new(all_preds)
                            ml_attack_predictions = [p for p in new_preds if p.is_attack]
                            # Emit ML attack detection events into unified history
                            if detection_history is not None and ml_attack_predictions:
                                from src.live.detection_history import event_from_ml
                                row_by_key = {}
                                for row in finalized_rows:
                                    src = row.get("Source IP", "?")
                                    dst = row.get("Destination IP", "?")
                                    sp = int(row.get("Source Port", 0))
                                    dp = int(row.get("Destination Port", 0))
                                    pr = int(row.get("Protocol", 0))
                                    row_by_key[(src, dst, sp, dp, pr)] = row
                                for pred in ml_attack_predictions:
                                    row = row_by_key.get(pred.flow_key, {})
                                    evt = event_from_ml(pred, row)
                                    if evt is not None:
                                        if detection_history is not None:
                                            detection_history.append(evt)
                                        if event_store is not None:
                                            event_store.write_event(evt)
                        except Exception as exc:
                            errors = 1
                            logger.warning("ML inference error (finalized): %s", exc)
                            print(f"ML inference error: {exc}", file=sys.stderr)
                    session_stats.update_cycle(
                        snapshot_flows=len(snapshot),
                        eligible_flows=eligible,
                        all_preds=all_preds,
                        new_preds=new_preds,
                        errors=errors,
                    )

            render(
                snapshot,
                interface,
                start_time,
                tracker.total_packets,
                tracker.total_bytes,
                ml_predictions=ml_attack_predictions,
                ml_stats=session_stats,
            )
            # Update capture status in SQLite
            if event_store is not None:
                try:
                    event_store.update_status(
                        interface=interface,
                        total_packets=tracker.total_packets,
                        total_bytes=tracker.total_bytes,
                        active_flows=tracker.active_flow_count(),
                        is_running=True,
                    )
                except Exception as exc:
                    logger.debug("Status update failed: %s", exc)

            # Sleep in short increments so Ctrl+C is responsive
            deadline = time.time() + args.refresh
            while time.time() < deadline and not stop_event.is_set():
                time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nStopping capture...")
    finally:
        stop_event.set()
        thread.join(timeout=5)

    # Flush remaining active flows and run final ML inference on them
    if inferencer is not None and pred_store is not None and session_stats is not None:
        try:
            final_rows = tracker.flush_all()
            if final_rows:
                final_preds = inferencer.predict_rows(final_rows)
                final_new = pred_store.filter_new(final_preds)
                session_stats.update_cycle(
                    snapshot_flows=len(final_rows),
                    eligible_flows=len(final_rows),
                    all_preds=final_preds,
                    new_preds=final_new,
                )
                final_attacks = [p for p in final_new if p.is_attack]
                if final_attacks:
                    print("\nFinal ML detections on shutdown:")
                    for p in final_attacks:
                        print(f"  [ML/{p.model_name[:2].upper()}] {p.label}  {p.flow_key}")
                    if detection_history is not None:
                        from src.live.detection_history import event_from_ml
                        row_by_key = {}
                        for row in final_rows:
                            src = row.get("Source IP","?")
                            dst = row.get("Destination IP","?")
                            sp = int(row.get("Source Port",0))
                            dp = int(row.get("Destination Port",0))
                            pr = int(row.get("Protocol",0))
                            row_by_key[(src,dst,sp,dp,pr)] = row
                        for pred in final_attacks:
                            row = row_by_key.get(pred.flow_key, {})
                            evt = event_from_ml(pred, row)
                            if evt is not None:
                                detection_history.append(evt)
                print(f"Shutdown flush: {len(final_rows)} flows finalized, "
                      f"{len(final_preds)} predictions, "
                      f"{len(final_new)} new.")
        except Exception as exc:
            logger.warning("Shutdown flush error: %s", exc)

    # Mark monitor as stopped in SQLite (clean shutdown)
    if event_store is not None:
        try:
            event_store.mark_stopped()
        except Exception as exc:
            logger.debug("mark_stopped failed: %s", exc)

    # Check for capture thread exception
    if capture_exception:
        print(f"\nCapture error: {capture_exception[0]}", file=sys.stderr)
        sys.exit(1)

    elapsed = int(time.time() - start_time)
    print(
        f"\nDone. Captured {tracker.total_packets} packets across "
        f"{tracker.active_flow_count()} remaining flows in {elapsed}s."
    )
    sys.exit(0)


if __name__ == "__main__":
    main()
