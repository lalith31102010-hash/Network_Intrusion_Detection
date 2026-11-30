"""
Dashboard entry-point for the NIDS pipeline.

Launch with:
    streamlit run src/dashboard/app.py

Architecture (design.md):
  - Three pages wired via st.navigation / st.Page (Streamlit >= 1.31).
  - The sidebar is rendered here (common across all pages) and holds:
      * the data-source radio button (Requirement 6.1)
      * the page navigation widget
  - Data-source selection is stored in st.session_state so that each page
    module can read it without duplicating sidebar logic.

Shared state keys written by app.py:
    st.session_state["data_source"]  : str  — "Use Preprocessed Data" or
                                              "Upload CSV File"
    st.session_state["uploaded_file"]: UploadedFile | None  — set only when
                                       "Upload CSV File" is selected; None
                                       otherwise.

Page modules (implemented separately) read these keys and handle all
data-loading, validation, and display logic themselves.
"""

import os
import streamlit as st

# ---------------------------------------------------------------------------
# Page configuration — must be the first Streamlit call in the script
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NIDS Dashboard",
    page_icon="🛡️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Define the three pages (Requirement 6.1 / design.md navigation table)
# ---------------------------------------------------------------------------
_pages_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pages")

page_traffic   = st.Page(
    os.path.join(_pages_dir, "traffic_overview.py"),
    title="Traffic Overview",
    icon="📊",
)
page_model     = st.Page(
    os.path.join(_pages_dir, "model_performance.py"),
    title="Model Performance",
    icon="🤖",
)
page_alerts    = st.Page(
    os.path.join(_pages_dir, "alerts.py"),
    title="Security Alerts",
    icon="🚨",
)
page_live      = st.Page(
    os.path.join(_pages_dir, "live_monitoring.py"),
    title="Live Monitoring",
    icon="🔴",
)
page_sim       = st.Page(
    os.path.join(_pages_dir, "attack_simulation.py"),
    title="Attack Simulation",
    icon="🎯",
)

# ---------------------------------------------------------------------------
# Sidebar — data-source selector (Requirement 6.1)
# Rendered before st.navigation so it is visible on every page.
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🛡️ NIDS Dashboard")
    st.divider()

    data_source: str = st.radio(
        "Data source",
        options=["Use Preprocessed Data", "Upload CSV File"],
        key="data_source",
    )

    # Render the file-uploader only when "Upload CSV File" is selected.
    # Store the uploaded file (or None) so page modules can access it.
    if data_source == "Upload CSV File":
        uploaded_file = st.file_uploader(
            "Upload a CSV file",
            type=["csv"],
            key="uploaded_file",
        )
    else:
        # Clear any stale uploaded file when the user switches away
        st.session_state["uploaded_file"] = None

    st.divider()

# ---------------------------------------------------------------------------
# Navigation — renders the page navigation widget and runs the selected page
# ---------------------------------------------------------------------------
pg = st.navigation(
    pages=[page_traffic, page_model, page_alerts, page_live, page_sim],
    position="sidebar",
)
pg.run()
