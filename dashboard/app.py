"""AI TrafficGuard - Main Streamlit Application Hub."""

import os
import sys
from pathlib import Path
import streamlit as st

# Add workspace root to sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKSPACE_ROOT))

from database.connection import init_db, load_observations_dataframe
from dashboard.vehicle_dashboard import render_vehicle_monitoring_dashboard

# Configure page settings
st.set_page_config(
    page_title="AI TrafficGuard - Traffic Monitoring & Violation Management",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom styling
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E88E5;
        margin-bottom: 0.2rem;
    }
    .status-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 4px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize database
init_db()


def main():
    # Sidebar navigation
    st.sidebar.image("https://img.icons8.com/fluency/96/traffic-light.png", width=64)
    st.sidebar.title("AI TrafficGuard")
    st.sidebar.caption("Intelligent Traffic Monitoring & Violation Management")
    st.sidebar.markdown("---")

    navigation_options = [
        "🚗 Dashboard 1: Vehicle Monitoring",
        "🚨 Dashboard 2: Overspeeding & Cases",
        "💳 Dashboard 3: Fine & Payment Ledger",
        "⚙️ Camera Calibration & Settings",
    ]

    selected_page = st.sidebar.radio("Navigation", navigation_options, index=0)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**System Health & Metadata**")
    
    # Query database stats for sidebar
    df = load_observations_dataframe()
    total_obs = len(df)
    st.sidebar.write(f"- **Active Camera:** `CAM-HWY-01`")
    st.sidebar.write(f"- **Database:** SQLite (`trafficguard.db`)")
    st.sidebar.write(f"- **Total Observations:** `{total_obs}`")
    st.sidebar.write(f"- **Core Pipeline:** OpenCV + YOLOv8 + ByteTrack")

    st.sidebar.markdown("---")
    st.sidebar.caption("AI TrafficGuard v0.1.0 • Authorized Law Enforcement & Road Safety")

    # Route navigation
    if selected_page == "🚗 Dashboard 1: Vehicle Monitoring":
        render_vehicle_monitoring_dashboard()

    elif selected_page == "🚨 Dashboard 2: Overspeeding & Cases":
        st.title("🚨 Dashboard 2: Overspeeding Cases & Complaint Preparation")
        st.info("Dashboard 2 is scheduled for implementation in Phase 7.")
        st.markdown(
            "This workflow organizes vehicles exceeding configured road speed limits, "
            "reviews calibration profiles, requests authorized vehicle registry lookups, "
            "and prepares official ReportLab complaint PDF drafts for officer review."
        )

    elif selected_page == "💳 Dashboard 3: Fine & Payment Ledger":
        st.title("💳 Dashboard 3: Fine & Payment Reconciliation")
        st.info("Dashboard 3 is scheduled for implementation in Phase 9.")
        st.markdown(
            "This ledger records issued notices, tracking status across "
            "`paid`, `pending`, `overdue`, `disputed`, and `cancelled`, "
            "with authoritative payment source reconciliation."
        )

    elif selected_page == "⚙️ Camera Calibration & Settings":
        st.title("⚙️ Camera Calibration & Geometric Setup")
        st.markdown("Inspect and manage planar homography calibration profiles for connected roadside cameras.")
        calib_file = "storage/calibration/camera_highway_01.json"
        if os.path.exists(calib_file):
            with open(calib_file, "r") as f:
                st.json(f.read())
        else:
            st.warning("No calibration profiles registered.")


if __name__ == "__main__":
    main()
