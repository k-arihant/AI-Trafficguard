"""Dashboard 1: Vehicle Monitoring & Observation Ledger (Streamlit)."""

import os
from pathlib import Path
import streamlit as st
import pandas as pd

from database.connection import (
    load_observations_dataframe,
    update_observation_review,
)


def render_vehicle_monitoring_dashboard():
    """Render the primary Vehicle Monitoring Dashboard (Dashboard 1)."""
    st.title("🚗 Dashboard 1: Vehicle Monitoring Ledger")
    st.markdown(
        "*Real-time, searchable record of all vehicles observed passing through monitored road segments, "
        "including detected category, plate readings, speed estimates, and image evidence.*"
    )

    # 1. Load Data
    df = load_observations_dataframe()

    if df.empty:
        st.warning("No vehicle observations found in the database. Run the pipeline to populate records.")
        return

    # 2. Top Summary KPI Cards
    col1, col2, col3, col4 = st.columns(4)

    total_obs = len(df)
    unique_tracks = df["track_id"].nunique()
    
    # Calculate average speed on valid records
    speed_col = df["estimated_speed_kmph"].dropna()
    avg_speed = speed_col.mean() if not speed_col.empty else 0.0

    # Uncertain / Unreviewed plates
    uncertain_count = len(df[df["review_status"] == "uncertain"])
    verified_count = len(df[df["review_status"] == "verified"])

    col1.metric("Total Vehicles Observed", f"{total_obs}", f"{unique_tracks} tracks")
    col2.metric("Average Speed", f"{avg_speed:.1f} km/h", "Calibrated")
    col3.metric("Verified Plates", f"{verified_count}", "Official")
    col4.metric("Uncertain / Needs Review", f"{uncertain_count}", "Pending Review", delta_color="inverse")

    st.markdown("---")

    # 3. Two-Column Layout: Video Player & Filters/Ledger
    left_col, right_col = st.columns([1, 1.2])

    with left_col:
        st.subheader("📹 Monitored Camera Feed")
        video_options = {
            "Speed & Calibration Overlay": "storage/sample_videos/speed_estimated_traffic_sample.mp4",
            "Multi-Object Tracking (ByteTrack)": "storage/sample_videos/tracked_traffic_sample.mp4",
            "Plate Recognition & Badges": "storage/sample_videos/ocr_traffic_sample.mp4",
            "Detection Baseline (YOLOv8)": "storage/sample_videos/detected_traffic_sample.mp4",
        }

        selected_video_label = st.selectbox("Select Video Feed Layer:", list(video_options.keys()))
        selected_video_path = video_options[selected_video_label]

        if os.path.exists(selected_video_path):
            st.video(selected_video_path)
        else:
            st.info(f"Video file not found at {selected_video_path}. Showing default.")

        st.subheader("📊 Vehicle Category Distribution")
        class_counts = df["vehicle_class"].value_counts()
        st.bar_chart(class_counts)

    with right_col:
        st.subheader("🔍 Search & Filter Observations")
        f_col1, f_col2, f_col3 = st.columns(3)

        search_query = f_col1.text_input("Search Plate / ID:", placeholder="e.g. OBS or CAR")
        classes = ["All"] + sorted(df["vehicle_class"].unique().tolist())
        selected_class = f_col2.selectbox("Vehicle Class:", classes)
        statuses = ["All", "unreviewed", "verified", "uncertain", "rejected"]
        selected_status = f_col3.selectbox("Review Status:", statuses)

        # Apply filters
        filtered_df = load_observations_dataframe(
            search_query=search_query,
            class_filter=selected_class,
            status_filter=selected_status,
        )

        st.write(f"Showing **{len(filtered_df)}** matching observations:")

        # Display table
        display_columns = [
            "id",
            "track_id",
            "vehicle_class",
            "plate_clean_text",
            "plate_confidence",
            "estimated_speed_kmph",
            "review_status",
            "first_seen",
        ]
        available_cols = [c for c in display_columns if c in filtered_df.columns]
        st.dataframe(filtered_df[available_cols], use_container_width=True, height=280)

        # Export CSV Button
        csv_data = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Filtered Ledger (CSV)",
            data=csv_data,
            file_name="ai_trafficguard_observations.csv",
            mime="text/csv",
        )

    st.markdown("---")

    # 4. Evidence Inspection & Reviewer Drawer
    st.subheader("🔎 Evidence Inspection & Officer Verification")
    st.markdown(
        "*Authorized officers can inspect the original vehicle and plate crops, and verify or correct "
        "uncertain OCR readings with an immutable audit trail.*"
    )

    obs_list = filtered_df["id"].tolist() if not filtered_df.empty else df["id"].tolist()
    selected_obs_id = st.selectbox("Select Observation to Inspect:", obs_list)

    if selected_obs_id:
        obs_row = df[df["id"] == selected_obs_id].iloc[0]

        d_col1, d_col2, d_col3 = st.columns([1, 1, 1.2])

        with d_col1:
            st.markdown("**Vehicle Evidence Crop:**")
            veh_crop_path = obs_row.get("evidence_image_path")
            if veh_crop_path and os.path.exists(veh_crop_path):
                st.image(veh_crop_path, caption=f"Vehicle Crop - {obs_row['vehicle_class']}", use_column_width=True)
            else:
                st.info("No vehicle image crop file available.")

        with d_col2:
            st.markdown("**Plate Close-Up Crop:**")
            plate_crop_path = obs_row.get("plate_crop_path")
            if plate_crop_path and os.path.exists(plate_crop_path):
                st.image(plate_crop_path, caption="License Plate Candidate", use_column_width=True)
            else:
                st.info("No plate crop file available.")

        with d_col3:
            st.markdown("**Observation Audit Details:**")
            st.write(f"- **Observation ID:** `{obs_row['id']}`")
            st.write(f"- **Track ID:** `#{obs_row['track_id']}`")
            st.write(f"- **Detected Class:** `{obs_row['vehicle_class']}`")
            st.write(f"- **Raw OCR Text:** `{obs_row['plate_raw_text']}`")
            st.write(f"- **Candidate Text:** `{obs_row['plate_clean_text']}`")
            st.write(f"- **OCR Confidence:** `{obs_row['plate_confidence']:.2f}`")
            speed_val = obs_row.get("estimated_speed_kmph")
            speed_str = f"{speed_val:.1f} km/h" if pd.notna(speed_val) else "Calibrating"
            st.write(f"- **Measured Speed:** `{speed_str}`")
            st.write(f"- **Current Review Status:** `{obs_row['review_status'].upper()}`")

            # Human Review Correction Form
            st.markdown("---")
            st.markdown("**Officer Review Action:**")
            rev_input = st.text_input(
                "Verify / Correct Number Plate:",
                value=obs_row["plate_reviewed_text"] or obs_row["plate_clean_text"],
                key=f"rev_{obs_row['id']}",
            )
            
            b_col1, b_col2 = st.columns(2)
            if b_col1.button("✅ Confirm & Verify", key=f"btn_v_{obs_row['id']}"):
                update_observation_review(obs_row["id"], reviewed_plate=rev_input, new_status="verified")
                st.success(f"Observation {obs_row['id']} verified as '{rev_input}'!")
                st.rerun()

            if b_col2.button("❌ Reject Plate", key=f"btn_r_{obs_row['id']}"):
                update_observation_review(obs_row["id"], reviewed_plate="", new_status="rejected")
                st.warning(f"Observation {obs_row['id']} marked as rejected.")
                st.rerun()
