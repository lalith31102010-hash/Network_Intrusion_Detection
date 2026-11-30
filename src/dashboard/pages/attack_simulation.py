# attack_simulation.py - Attack Simulation Panel for NIDS demonstration.
# Passes synthetic flows through the REAL rule engine and event store.
# No real network traffic is generated.
import streamlit as st
from datetime import timezone

st.title("🎯 Attack Simulation Panel")
st.caption(
    "Demonstrates all five rule-based detection scenarios. "
    "Each button injects a **synthetic flow** (TEST-NET addresses, RFC 5737) "
    "through the **actual rule engine and SQLite event store**. "
    "No real packets are sent."
)

try:
    from src.live.attack_simulator import (
        simulate_port_scan,
        simulate_sensitive_port,
        simulate_high_traffic,
        simulate_high_packet_rate,
        simulate_anomalous_duration,
    )
    _ok = True
except Exception as _e:
    st.error(f"Cannot load attack simulator: {_e}")
    _ok = False

SCENARIOS = [
    ("sim_port_scan",     "🔍 Simulate Port Scan",         simulate_port_scan      if _ok else None,
     "SYN Flag Count > 5  AND  Flow Duration < 0.5 s",   "Potential SYN Scan",    "high"),
    ("sim_sensitive",     "🔑 Simulate Sensitive Port Access", simulate_sensitive_port if _ok else None,
     "Destination Port ∈ {22, 23, 445, 3389}",           "Sensitive Port Access", "low"),
    ("sim_high_traffic",  "📈 Simulate High Traffic Volume",  simulate_high_traffic   if _ok else None,
     "Flow Bytes/s > 1,000,000  (~1 MB/s)",              "High Traffic Volume",   "medium"),
    ("sim_high_pkt",      "⚡ Simulate High Packet Rate",     simulate_high_packet_rate if _ok else None,
     "Fwd Packets/s > 10,000",                           "High Packet Rate",      "medium"),
    ("sim_anomalous",     "⏱️ Simulate Anomalous Duration",   simulate_anomalous_duration if _ok else None,
     "Flow Duration > 120 s",                            "Anomalous Duration",    "medium"),
]

SEV_COLOUR = {"high": "🔴", "medium": "🟠", "low": "🟡"}

st.divider()

for key, label, fn, condition, expected_label, expected_sev in SCENARIOS:
    with st.expander(label, expanded=False):
        st.markdown(f"**Rule condition:** `{condition}`")
        st.markdown(f"**Expected alert:** `{expected_label}` &nbsp; {SEV_COLOUR.get(expected_sev,'')} `{expected_sev}`")
        st.caption("Source: 192.0.2.100  →  Destination: 192.0.2.1  (TEST-NET RFC 5737, synthetic only)")

        col_btn, col_clear = st.columns([2, 1])
        run   = col_btn.button(f"▶ Run {expected_label}", key=f"btn_{key}")
        clear = col_clear.button("✕ Clear", key=f"clr_{key}")

        if clear:
            st.session_state.pop(key, None)

        if run and _ok:
            with st.spinner("Running simulation…"):
                res = fn()
            st.session_state[key] = res

        result = st.session_state.get(key)
        if result is None:
            st.info("Click the button above to run this simulation.")
            continue

        if not result.success:
            st.error(f"❌ Simulation did not fire: {result.error or result.alert_label}")
            continue

        evt = result.event
        st.success(f"✅ **SIMULATED DETECTION** — `{result.alert_label}`")

        ts_str = evt.detected_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        rows = [
            ("Label",             f"`{evt.label}`"),
            ("Severity",          f"{SEV_COLOUR.get(evt.severity,'')} `{evt.severity}`"),
            ("Source IP",         f"`{evt.source_ip}`  *(TEST-NET)*"),
            ("Destination IP",    f"`{evt.destination_ip}`  *(TEST-NET)*"),
            ("Destination Port",  f"`{evt.destination_port}`"),
            ("Total Packets",     f"`{evt.total_packets}`"),
            ("Flow Duration",     f"`{evt.flow_duration_us:,.0f} µs`"),
            ("Detected at",       f"`{ts_str}`"),
            ("SQLite row ID",     f"`{result.sqlite_id}`"),
        ]
        for field, value in rows:
            st.markdown(f"&nbsp;&nbsp;**{field}:** {value}")

        st.caption("⚠️ SIMULATED event — not from live network capture.")


st.divider()
st.header("🤖 ML Model Simulation")
st.markdown(
    "Uses **genuine held-out test-set examples** (80/20 stratified split, "
    "RANDOM_STATE=42) passed through the existing scaler, Random Forest and "
    "Decision Tree.  "
    "**This is an offline dataset simulation — not live captured traffic.**"
)

try:
    from src.live.ml_simulator import simulate_ml_class, _last_written as _ml_dedup
    _ml_ok = True
except Exception as _mle:
    st.error(f"Cannot load ML simulator: {_mle}")
    _ml_ok = False

ML_CLASSES = [
    ("ml_benign",   "🟢 Simulate BENIGN Traffic",   "BENIGN"),
    ("ml_ddos",     "🔴 Simulate DDoS Traffic",     "DDoS"),
    ("ml_portscan", "🟠 Simulate PortScan Traffic",  "PortScan"),
    ("ml_bot",      "🟡 Simulate Bot Traffic",       "Bot"),
]

SEV_ICON  = {"high": "🔴", "medium": "🟠", "low": "🟡"}
PRED_ICON = {"BENIGN": "🟢", "DDoS": "🔴", "PortScan": "🟠", "Bot": "🟡"}

for key, label, cls in ML_CLASSES:
    with st.expander(label, expanded=False):
        st.caption(f"Ground-truth class: **{cls}** — held-out test set, orig split RANDOM_STATE=42")

        col_btn, col_clr = st.columns([2, 1])
        run_ml   = col_btn.button(f"▶ Run {cls}", key=f"btn_{key}")
        clear_ml = col_clr.button("✕ Clear", key=f"clr_{key}")

        if clear_ml:
            st.session_state.pop(key, None)

        if run_ml and _ml_ok:
            with st.spinner("Loading sample and running inference…"):
                res = simulate_ml_class(cls)
            st.session_state[key] = res

        ml_res = st.session_state.get(key)
        if ml_res is None:
            st.info("Click the button above to run this ML simulation.")
            continue

        if not ml_res.success:
            st.error(f"❌ {ml_res.error}")
            continue

        # Agreement badge
        agree_txt = "✅ Both models agree" if ml_res.agree else "⚠️ Models disagree"
        st.success(f"**HELD-OUT DATASET SIMULATION** — {agree_txt}")

        # Side-by-side model results
        col_rf, col_dt = st.columns(2)
        with col_rf:
            icon = PRED_ICON.get(ml_res.rf_prediction, "⬜")
            st.metric("Random Forest", f"{icon} {ml_res.rf_prediction}")
            if ml_res.rf_probabilities:
                st.caption("RF probabilities:")
                for lbl, prob in sorted(ml_res.rf_probabilities.items(),
                                        key=lambda x: -x[1]):
                    bar = "█" * int(prob * 20)
                    st.caption(f"  {lbl:<12} {prob:.3f}  {bar}")

        with col_dt:
            icon = PRED_ICON.get(ml_res.dt_prediction, "⬜")
            st.metric("Decision Tree", f"{icon} {ml_res.dt_prediction}")
            if ml_res.dt_probabilities:
                st.caption("DT probabilities:")
                for lbl, prob in sorted(ml_res.dt_probabilities.items(),
                                        key=lambda x: -x[1]):
                    bar = "█" * int(prob * 20)
                    st.caption(f"  {lbl:<12} {prob:.3f}  {bar}")

        st.divider()
        st.markdown(
            f"**Ground-truth label:** `{ml_res.true_label}`  "
            f"| **Dataset row:** `{ml_res.orig_dataset_index}`"
        )

        if ml_res.persisted:
            st.info(
                f"💾 Attack prediction written to SQLite as row **{ml_res.sqlite_id}** "
                f"with `source='ml_sim'` — distinguishable from live detections."
            )
        elif cls == "BENIGN":
            st.caption("ℹ️ BENIGN predictions are never stored as attack events.")
        else:
            st.caption("ℹ️ No new SQLite row (models predicted BENIGN or write was skipped).")

        st.caption("⚠️ HELD-OUT DATASET SIMULATION — not from live network capture.")

st.divider()
st.markdown("### How this works")
st.markdown(
    "Each button constructs a synthetic flow dictionary satisfying the rule condition, "
    "passes it through `Live_Rule_Engine.analyze()`, creates a `Detection_Event` via "
    "`event_from_rule()`, and writes it to SQLite via `Live_Event_Store.write_event()`. "
    "The same pipeline path as live packet capture — no shortcuts."
)
