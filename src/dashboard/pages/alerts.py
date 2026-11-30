"""
Security Alerts page for the NIDS dashboard (Task 12.1).

All data-loading, filtering, and chart-building logic lives in
src.dashboard.utils.alerts_utils so it can be unit-tested independently.
This module contains only Streamlit rendering calls.

Requirements covered: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7
"""

import streamlit as st

from src.dashboard.utils.alerts_utils import (
    MSG_NO_ALERTS,
    MSG_NO_MATCH,
    load_alerts,
    get_distinct_values,
    apply_filters,
    build_severity_pie,
    build_attack_type_bar,
)

st.header("Security Alerts")

# ---------------------------------------------------------------------------
# Step 1: Load alerts (Requirement 8.7)
# ---------------------------------------------------------------------------
df_full, error = load_alerts()

if error is not None:
    st.info(error)
    st.stop()

# df_full is guaranteed non-None and non-empty past this point

# ---------------------------------------------------------------------------
# Step 2: Multiselect filter controls (Requirements 8.2, 8.5)
# Pre-select all distinct values so all records are shown on first load.
# ---------------------------------------------------------------------------
all_severities   = get_distinct_values(df_full, "severity")
all_attack_types = get_distinct_values(df_full, "attack_type")

col_sev, col_att = st.columns(2)

selected_severities = col_sev.multiselect(
    "Severity",
    options=all_severities,
    default=all_severities,
    key="filter_severity",
)
selected_attack_types = col_att.multiselect(
    "Attack Type",
    options=all_attack_types,
    default=all_attack_types,
    key="filter_attack_type",
)

# ---------------------------------------------------------------------------
# Step 3: Apply filters (Requirement 8.5)
# ---------------------------------------------------------------------------
df_filtered = apply_filters(df_full, selected_severities, selected_attack_types)

# ---------------------------------------------------------------------------
# Step 4: Empty-filter case (Requirement 8.6)
# ---------------------------------------------------------------------------
if df_filtered.empty:
    st.warning(MSG_NO_MATCH)
    st.stop()

# ---------------------------------------------------------------------------
# Step 5: Alert table (Requirement 8.1)
# ---------------------------------------------------------------------------
st.dataframe(df_filtered, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Step 6: Charts (Requirements 8.3, 8.4)
# ---------------------------------------------------------------------------
chart_col1, chart_col2 = st.columns(2)

chart_col1.plotly_chart(
    build_severity_pie(df_filtered),
    use_container_width=True,
)
chart_col2.plotly_chart(
    build_attack_type_bar(df_filtered),
    use_container_width=True,
)
