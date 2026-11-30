# tests/live/test_detection_history.py
#
# Tests for Detection_Event, Detection_History, factory functions and singleton.

import threading
import time
import pytest
from datetime import datetime, timezone, timedelta

from src.live.detection_history import (
    Detection_Event,
    Detection_History,
    assign_severity,
    event_from_ml,
    event_from_rule,
    get_detection_history,
    reset_singleton,
    SEVERITY_HIGH,
    SEVERITY_MEDIUM,
    SEVERITY_LOW,
    SEVERITY_NONE,
)
from src.live.inference import Prediction


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_NOW = datetime.now(timezone.utc)
_KEY = ("1.1.1.1", "2.2.2.2", 1000, 80, 6)

def _make_prediction(label="DDoS", is_attack=True, model="random_forest", key=None):
    return Prediction(
        flow_key=key or _KEY,
        model_name=model,
        label=label,
        class_code=2 if label == "DDoS" else 0,
        is_attack=is_attack,
        predicted_at=_NOW,
    )

def _make_flow_row(src_ip="1.1.1.1", dst_ip="2.2.2.2", src_port=1000,
                   dst_port=80, proto=6, fwd_pkts=10, bwd_pkts=5,
                   duration=1_000_000.0):
    return {
        "Source IP": src_ip, "Destination IP": dst_ip,
        "Source Port": src_port, "Destination Port": dst_port,
        "Protocol": proto, "Total Fwd Packets": fwd_pkts,
        "Total Backward Packets": bwd_pkts, "Flow Duration": duration,
    }

def _make_event(label="DDoS", source="ml", severity=SEVERITY_HIGH,
                model="random_forest", key=None):
    return Detection_Event(
        source=source, model_name=model, label=label,
        is_attack=True, severity=severity,
        flow_key=key or _KEY, detected_at=_NOW,
        source_ip="1.1.1.1", destination_ip="2.2.2.2",
        destination_port=80, protocol=6,
        total_packets=15, flow_duration_us=1_000_000.0,
    )


# ---------------------------------------------------------------------------
# assign_severity
# ---------------------------------------------------------------------------

class TestAssignSeverity:

    def test_ddos_is_high(self):
        assert assign_severity("DDoS") == SEVERITY_HIGH

    def test_bot_is_high(self):
        assert assign_severity("Bot") == SEVERITY_HIGH

    def test_potential_syn_scan_is_high(self):
        assert assign_severity("Potential SYN Scan") == SEVERITY_HIGH

    def test_portscan_is_medium(self):
        assert assign_severity("PortScan") == SEVERITY_MEDIUM

    def test_high_traffic_volume_is_medium(self):
        assert assign_severity("High Traffic Volume") == SEVERITY_MEDIUM

    def test_high_packet_rate_is_medium(self):
        assert assign_severity("High Packet Rate") == SEVERITY_MEDIUM

    def test_anomalous_duration_is_medium(self):
        assert assign_severity("Anomalous Duration") == SEVERITY_MEDIUM

    def test_sensitive_port_access_is_low(self):
        assert assign_severity("Sensitive Port Access") == SEVERITY_LOW

    def test_benign_is_none(self):
        assert assign_severity("BENIGN") == SEVERITY_NONE

    def test_normal_is_none(self):
        assert assign_severity("Normal") == SEVERITY_NONE

    def test_unknown_label_is_low(self):
        assert assign_severity("SomeNewAttack") == SEVERITY_LOW


# ---------------------------------------------------------------------------
# event_from_ml
# ---------------------------------------------------------------------------

class TestEventFromMl:

    def test_attack_creates_event(self):
        pred = _make_prediction("DDoS", is_attack=True)
        row = _make_flow_row()
        evt = event_from_ml(pred, row)
        assert evt is not None
        assert evt.source == "ml"
        assert evt.label == "DDoS"
        assert evt.is_attack is True

    def test_benign_returns_none(self):
        pred = _make_prediction("BENIGN", is_attack=False)
        row = _make_flow_row()
        assert event_from_ml(pred, row) is None

    def test_severity_assigned_correctly(self):
        pred = _make_prediction("DDoS", is_attack=True)
        evt = event_from_ml(pred, _make_flow_row())
        assert evt.severity == SEVERITY_HIGH

    def test_portscan_severity_medium(self):
        pred = _make_prediction("PortScan", is_attack=True)
        evt = event_from_ml(pred, _make_flow_row())
        assert evt.severity == SEVERITY_MEDIUM

    def test_flow_metadata_preserved(self):
        pred = _make_prediction(key=("10.0.0.1","8.8.8.8",54321,443,6))
        row = _make_flow_row("10.0.0.1","8.8.8.8",54321,443,6,20,10,2_000_000.0)
        evt = event_from_ml(pred, row)
        assert evt.source_ip == "10.0.0.1"
        assert evt.destination_ip == "8.8.8.8"
        assert evt.destination_port == 443
        assert evt.total_packets == 30
        assert evt.flow_duration_us == 2_000_000.0

    def test_model_name_preserved(self):
        pred = _make_prediction(model="decision_tree")
        evt = event_from_ml(pred, _make_flow_row())
        assert evt.model_name == "decision_tree"

    def test_class_code_preserved(self):
        pred = _make_prediction("DDoS", is_attack=True)
        evt = event_from_ml(pred, _make_flow_row())
        assert evt.class_code == 2

    def test_rule_name_is_none_for_ml(self):
        pred = _make_prediction("DDoS", is_attack=True)
        evt = event_from_ml(pred, _make_flow_row())
        assert evt.rule_name is None


# ---------------------------------------------------------------------------
# event_from_rule
# ---------------------------------------------------------------------------

class TestEventFromRule:

    def test_attack_rule_creates_event(self):
        row = _make_flow_row()
        evt = event_from_rule("High Traffic Volume", row)
        assert evt is not None
        assert evt.source == "rule"
        assert evt.model_name == "rule_engine"
        assert evt.label == "High Traffic Volume"
        assert evt.is_attack is True

    def test_normal_returns_none(self):
        assert event_from_rule("Normal", _make_flow_row()) is None

    def test_severity_assigned_correctly(self):
        evt = event_from_rule("Potential SYN Scan", _make_flow_row())
        assert evt.severity == SEVERITY_HIGH

    def test_sensitive_port_severity_low(self):
        evt = event_from_rule("Sensitive Port Access", _make_flow_row())
        assert evt.severity == SEVERITY_LOW

    def test_flow_metadata_preserved(self):
        row = _make_flow_row("192.168.1.5","10.0.0.1",60000,22,6,5,0,500_000.0)
        evt = event_from_rule("Sensitive Port Access", row)
        assert evt.source_ip == "192.168.1.5"
        assert evt.destination_port == 22
        assert evt.total_packets == 5

    def test_class_code_is_none_for_rule(self):
        evt = event_from_rule("High Packet Rate", _make_flow_row())
        assert evt.class_code is None

    def test_rule_name_set(self):
        evt = event_from_rule("High Traffic Volume", _make_flow_row())
        assert evt.rule_name == "High Traffic Volume"


# ---------------------------------------------------------------------------
# Detection_History
# ---------------------------------------------------------------------------

class TestDetectionHistory:

    def test_empty_at_start(self):
        h = Detection_History()
        assert h.total_count() == 0
        assert h.all_events() == []

    def test_append_attack_stored(self):
        h = Detection_History()
        h.append(_make_event())
        assert h.total_count() == 1

    def test_append_benign_silently_discarded(self):
        h = Detection_History()
        benign = Detection_Event(
            source="ml", model_name="random_forest", label="BENIGN",
            is_attack=False, severity=SEVERITY_NONE,
            flow_key=_KEY, detected_at=_NOW,
            source_ip="1.1.1.1", destination_ip="2.2.2.2",
            destination_port=80, protocol=6,
            total_packets=5, flow_duration_us=100_000.0,
        )
        h.append(benign)
        assert h.total_count() == 0

    def test_max_events_capacity(self):
        h = Detection_History(max_events=5)
        for i in range(10):
            h.append(_make_event(key=("1.1.1.1","2.2.2.2",i,80,6)))
        assert h.total_count() == 5

    def test_oldest_dropped_when_full(self):
        h = Detection_History(max_events=3)
        for i in range(5):
            h.append(_make_event(label=str(i), key=("1.1.1.1","2.2.2.2",i,80,6)))
        events = h.all_events()
        # Only last 3 kept
        assert len(events) == 3
        assert events[0].label == "2"   # 0,1 dropped

    def test_recent_returns_last_n(self):
        h = Detection_History()
        for i in range(10):
            h.append(_make_event(key=("1.1.1.1","2.2.2.2",i,80,6)))
        recent = h.recent(3)
        assert len(recent) == 3

    def test_since_filters_by_time(self):
        h = Detection_History()
        old_time = datetime.now(timezone.utc) - timedelta(hours=1)
        old_evt = Detection_Event(
            source="rule", model_name="rule_engine", label="DDoS",
            is_attack=True, severity=SEVERITY_HIGH,
            flow_key=_KEY, detected_at=old_time,
            source_ip="1.1.1.1", destination_ip="2.2.2.2",
            destination_port=80, protocol=6,
            total_packets=5, flow_duration_us=100_000.0,
        )
        new_evt = _make_event()   # detected_at = now
        h.append(old_evt)
        h.append(new_evt)
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=30)
        since = h.since(cutoff)
        assert len(since) == 1
        assert since[0].label == new_evt.label

    def test_by_source_ml(self):
        h = Detection_History()
        h.append(_make_event(source="ml", model="random_forest"))
        h.append(_make_event(source="rule", model="rule_engine"))
        ml_events = h.by_source("ml")
        assert len(ml_events) == 1

    def test_by_source_rule(self):
        h = Detection_History()
        h.append(_make_event(source="ml"))
        h.append(_make_event(source="rule", model="rule_engine"))
        rule_events = h.by_source("rule")
        assert len(rule_events) == 1

    def test_by_severity_high(self):
        h = Detection_History()
        h.append(_make_event(severity=SEVERITY_HIGH))
        h.append(_make_event(severity=SEVERITY_MEDIUM))
        h.append(_make_event(severity=SEVERITY_LOW))
        assert len(h.by_severity(SEVERITY_HIGH)) == 1

    def test_clear(self):
        h = Detection_History()
        for i in range(5):
            h.append(_make_event(key=("1.1.1.1","2.2.2.2",i,80,6)))
        h.clear()
        assert h.total_count() == 0

    def test_rf_and_dt_same_flow_stored_separately(self):
        # RF and DT for the same flow must NOT be deduplicated by detection_history
        h = Detection_History()
        pred_rf = _make_prediction(model="random_forest")
        pred_dt = _make_prediction(model="decision_tree")
        row = _make_flow_row()
        h.append(event_from_ml(pred_rf, row))
        h.append(event_from_ml(pred_dt, row))
        events = h.all_events()
        assert len(events) == 2
        models = {e.model_name for e in events}
        assert models == {"random_forest", "decision_tree"}

    def test_invalid_max_events_raises(self):
        with pytest.raises(ValueError):
            Detection_History(max_events=0)


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------

class TestConcurrency:

    def test_concurrent_appends_no_errors(self):
        h = Detection_History(max_events=500)
        errors = []

        def writer(offset):
            for i in range(100):
                try:
                    h.append(_make_event(key=("1.1.1.1","2.2.2.2",offset+i,80,6)))
                except Exception as e:
                    errors.append(e)

        threads = [threading.Thread(target=writer, args=(i*100,)) for i in range(5)]
        for t in threads: t.start()
        for t in threads: t.join(timeout=5)

        assert errors == []
        assert h.total_count() == 500   # capped at max_events

    def test_concurrent_reads_during_writes(self):
        h = Detection_History(max_events=1000)
        results = []
        errors = []

        def writer():
            for i in range(200):
                h.append(_make_event(key=("1.1.1.1","2.2.2.2",i,80,6)))
                time.sleep(0.001)

        def reader():
            for _ in range(50):
                try:
                    r = h.recent(10)
                    results.append(len(r))
                except Exception as e:
                    errors.append(e)
                time.sleep(0.002)

        threads = [threading.Thread(target=writer),
                   threading.Thread(target=reader),
                   threading.Thread(target=reader)]
        for t in threads: t.start()
        for t in threads: t.join(timeout=10)

        assert errors == []


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

class TestSingleton:

    def setup_method(self):
        reset_singleton()

    def teardown_method(self):
        reset_singleton()

    def test_get_returns_same_instance(self):
        h1 = get_detection_history()
        h2 = get_detection_history()
        assert h1 is h2

    def test_reset_creates_new_instance(self):
        h1 = get_detection_history()
        reset_singleton()
        h2 = get_detection_history()
        assert h1 is not h2

    def test_singleton_stores_events(self):
        h = get_detection_history()
        h.append(_make_event())
        assert get_detection_history().total_count() == 1
