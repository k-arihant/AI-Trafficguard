"""Dashboard 2: Overspeeding Cases & Complaint Preparation (Streamlit)."""

import os
import streamlit as st
import pandas as pd

from database.connection import (
    load_violations_dataframe,
    update_violation_review,
    get_violation_audit_logs,
    sync_violations_from_observations,
    perform_registry_lookup,
    get_violation_registry_lookups,
    generate_violation_complaint_draft,
    approve_violation_notice_draft,
)
from trafficguard.rules import SpeedLimitRule, SpeedRuleEngine


def _render_rule_sync_expander() -> None:
    """Allow authorized operators to evaluate observations against configured speed limits."""
    with st.expander("⚙️ Speed-Limit Rules & Observation Evaluation", expanded=False):
        st.caption(
            "Evaluate calibrated vehicle observations against road/class speed limits and evidentiary "
            "quality gates (`QualityGate`) to create potential violation cases for review."
        )
        c1, c2, c3, c4 = st.columns(4)
        car_limit = c1.number_input("Car Limit (km/h)", min_value=5.0, max_value=150.0, value=60.0, step=5.0)
        moto_limit = c2.number_input("Motorcycle Limit (km/h)", min_value=5.0, max_value=150.0, value=50.0, step=5.0)
        heavy_limit = c3.number_input("Bus / Truck Limit (km/h)", min_value=5.0, max_value=150.0, value=40.0, step=5.0)
        auto_limit = c4.number_input("Auto-Rickshaw Limit (km/h)", min_value=5.0, max_value=150.0, value=40.0, step=5.0)

        if st.button("🔄 Evaluate Observations Against Rules", key="btn_sync_violations"):
            engine = SpeedRuleEngine()
            engine.register_rule(
                SpeedLimitRule(
                    camera_id="CAM-HWY-01",
                    location_label="Highway KM-42 North",
                    default_limit_kmph=50.0,
                    class_limits={
                        "car": float(car_limit),
                        "motorcycle": float(moto_limit),
                        "bus": float(heavy_limit),
                        "truck": float(heavy_limit),
                        "auto-rickshaw": float(auto_limit),
                    },
                )
            )
            created = sync_violations_from_observations(speed_rule_engine=engine)
            if created > 0:
                st.success(f"Created {created} new potential violation case(s) for officer review.")
                st.rerun()
            else:
                st.info("No new overspeeding cases qualified under current speed limits and quality gates.")


def _render_kpis(df: pd.DataFrame) -> None:
    """Render top-level summary metrics for Dashboard 2."""
    total_cases = len(df)
    pending_count = int((df["review_status"] == "pending_review").sum())
    verified_count = int((df["review_status"] == "verified").sum())
    remeasure_or_rejected = int(df["review_status"].isin(["needs_remeasurement", "rejected"]).sum())
    max_excess = float(df["excess_speed_kmph"].max()) if total_cases > 0 else 0.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Flagged Cases", f"{total_cases}")
    col2.metric("Pending Officer Review", f"{pending_count}", "Action Required", delta_color="inverse")
    col3.metric("Verified Violations", f"{verified_count}", f"{remeasure_or_rejected} rejected / re-measure")
    col4.metric("Peak Excess Speed", f"+{max_excess:.1f} km/h", "Above Limit")


def _render_case_inspector(df: pd.DataFrame, filtered_df: pd.DataFrame) -> None:
    """Render evidence inspection, officer review controls, and audit log history."""
    st.subheader("🔎 Case Evidence Inspection & Officer Review")
    st.markdown(
        "*Review source evidence crops, calibration metadata, and OCR confidence before approving, "
        "requesting re-measurement, or rejecting a potential violation.*"
    )

    case_ids = filtered_df["id"].tolist() if not filtered_df.empty else df["id"].tolist()
    selected_id = st.selectbox("Select Violation Case:", case_ids, key="viol_case_select")
    if not selected_id:
        return

    row = df[df["id"] == selected_id].iloc[0]

    col_img1, col_img2, col_details = st.columns([1, 1, 1.3])

    with col_img1:
        st.markdown("**Vehicle Evidence Frame / Crop:**")
        veh_path = row.get("evidence_path")
        if veh_path and os.path.exists(veh_path):
            st.image(veh_path, caption=f"{row['vehicle_class']} • {row['speed_kmph']} km/h", width="stretch")
        else:
            st.info("No vehicle evidence image available.")

    with col_img2:
        st.markdown("**License Plate Crop:**")
        plate_path = row.get("plate_crop_path")
        if plate_path and os.path.exists(plate_path):
            st.image(plate_path, caption=f"Plate: {row['plate_text']}", width="stretch")
        else:
            st.info("No plate crop image available.")

    with col_details:
        st.markdown("**Case & Calibration Details:**")
        st.write(f"- **Violation ID:** `{row['id']}` (Obs: `{row['observation_id']}`)")
        st.write(f"- **Camera / Segment:** `{row['camera_id']}` — {row['location_label']}")
        st.write(f"- **Calibration Profile:** `{row['calibration_profile_id']}` (`{row['measurement_quality']}`)")
        st.write(
            f"- **Speed Measurement:** `{row['speed_kmph']} km/h` vs limit `{row['speed_limit_kmph']} km/h` "
            f"(**+{row['excess_speed_kmph']} km/h**)"
        )
        conf = float(row.get("plate_confidence") or 0.0)
        raw_plate = row.get("plate_raw_text") or "N/A"
        st.write(f"- **Plate Text:** `{row['plate_text']}` (raw OCR: `{raw_plate}`, conf: `{conf:.2f}`)")
        if conf < 0.70 or row["plate_text"] == "UNREADABLE":
            st.warning("Low OCR confidence or unreadable plate — verify against the crop before approving.")
        st.write(f"- **Review Status:** `{row['review_status'].upper()}` (by `{row['reviewed_by']}`)")
        st.write(f"- **Department Registry API:** `{row['api_lookup_status']}` ({row['registered_owner']})")
        st.write(f"- **Complaint Notice Status:** `{row['notice_status'].upper()}`")

        st.markdown("---")
        st.markdown("**Officer Decision & Audit Entry:**")
        officer_id = st.text_input("Officer / Reviewer ID:", value="OFFICER-01", key=f"off_{selected_id}")
        plate_default = "" if row["plate_text"] == "UNREADABLE" else str(row["plate_text"])
        corrected_plate = st.text_input(
            "Correct Plate Reading (optional, preserves raw OCR):",
            value=plate_default,
            key=f"plate_{selected_id}",
        )
        review_notes = st.text_area(
            "Review Rationale / Notes:",
            value=row.get("review_notes") or "",
            placeholder="Document visual confirmation, calibration check, or reason for rejection...",
            key=f"notes_{selected_id}",
        )

        b1, b2, b3 = st.columns(3)
        if b1.button("✅ Verify Case", key=f"verify_{selected_id}", use_container_width=True):
            update_violation_review(
                violation_id=selected_id,
                new_status="verified",
                reviewed_by=officer_id.strip() or "OFFICER-01",
                review_notes=review_notes.strip() or "Verified by reviewing officer.",
                corrected_plate=corrected_plate if corrected_plate != plate_default else None,
            )
            st.success(f"Case {selected_id} marked VERIFIED.")
            st.rerun()

        if b2.button("🔄 Re-measure", key=f"remeasure_{selected_id}", use_container_width=True):
            update_violation_review(
                violation_id=selected_id,
                new_status="needs_remeasurement",
                reviewed_by=officer_id.strip() or "OFFICER-01",
                review_notes=review_notes.strip() or "Flagged for calibration / speed re-measurement.",
                corrected_plate=corrected_plate if corrected_plate != plate_default else None,
            )
            st.warning(f"Case {selected_id} flagged for re-measurement.")
            st.rerun()

        if b3.button("❌ Reject Case", key=f"reject_{selected_id}", use_container_width=True):
            update_violation_review(
                violation_id=selected_id,
                new_status="rejected",
                reviewed_by=officer_id.strip() or "OFFICER-01",
                review_notes=review_notes.strip() or "Rejected by reviewing officer.",
            )
            st.error(f"Case {selected_id} REJECTED.")
            st.rerun()

    st.markdown("---")
    _render_phase8_registry_and_pdf(row, selected_id, officer_id.strip() or "OFFICER-01")

    st.markdown("#### 📜 Case Audit Trail")
    logs = get_violation_audit_logs(selected_id)
    if logs:
        logs_df = pd.DataFrame(logs)[["created_at", "entity_type", "action", "performed_by", "old_value", "new_value", "notes"]]
        st.dataframe(logs_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No audit log events recorded for this case yet.")


def _render_phase8_registry_and_pdf(row: pd.Series, violation_id: str, actor_id: str) -> None:
    """Render Phase 8 authorized registry lookup and ReportLab complaint PDF draft controls."""
    st.markdown("#### 🏛️ Authorized Registry Lookup & Complaint PDF Draft")
    is_verified = row["review_status"] == "verified"

    r_col1, r_col2 = st.columns([1, 1])

    with r_col1:
        st.markdown("**1. Department Vehicle Registry Lookup**")
        actor_role = st.selectbox(
            "Acting Role (RBAC Enforced):",
            ["officer", "admin", "reviewer", "read_only"],
            key=f"role_{violation_id}",
        )
        adapter_choice = st.selectbox(
            "Registry Provider Mode:",
            [
                "Disabled (Official API Not Configured)",
                "Synthetic Demo Adapter (Simulation Only)",
            ],
            key=f"adapter_{violation_id}",
        )
        adapter_mode = "synthetic" if "Synthetic" in adapter_choice else "disabled"

        if not is_verified:
            st.info("Verify the violation above before requesting a registry lookup or complaint draft.")

        if st.button(
            "🔍 Request Registry Lookup",
            key=f"lookup_{violation_id}",
            disabled=not is_verified,
            use_container_width=True,
        ):
            res = perform_registry_lookup(
                violation_id=violation_id,
                requesting_user_id=actor_id,
                requesting_role=actor_role,
                adapter_mode=adapter_mode,
            )
            if res["status"] == "successful":
                st.success(f"Lookup successful ({res['provider_name']}): {res['registered_owner_name']}")
                st.rerun()
            elif res["status"] == "denied":
                st.error(res["detail"])
            else:
                st.warning(res["detail"])

    with r_col2:
        st.markdown("**2. Complaint / Evidence PDF Draft (ReportLab)**")
        pdf_path = row.get("complaint_pdf_path")
        notice_status = row.get("notice_status", "draft")
        st.write(f"- **Current Notice Status:** `{str(notice_status).upper()}`")
        st.write(f"- **Draft PDF Path:** `{pdf_path or 'Not generated yet'}`")

        p1, p2 = st.columns(2)
        if p1.button(
            "📄 Generate Draft PDF",
            key=f"gen_pdf_{violation_id}",
            disabled=not is_verified,
            use_container_width=True,
        ):
            pdf_res = generate_violation_complaint_draft(
                violation_id=violation_id,
                generated_by=actor_id,
                requesting_role=actor_role,
            )
            if pdf_res["status"] == "ok":
                st.success(f"Generated draft PDF: {pdf_res['pdf_path']}")
                st.rerun()
            else:
                st.error(pdf_res["detail"])

        if p2.button(
            "✅ Approve Draft",
            key=f"approve_pdf_{violation_id}",
            disabled=not (is_verified and pdf_path and os.path.exists(str(pdf_path))),
            use_container_width=True,
        ):
            app_res = approve_violation_notice_draft(
                violation_id=violation_id,
                approved_by=actor_id,
                requesting_role=actor_role,
            )
            if app_res["status"] == "ok":
                st.success("Draft approved for official department dispatch.")
                st.rerun()
            else:
                st.error(app_res["detail"])

        if pdf_path and os.path.exists(str(pdf_path)):
            with open(str(pdf_path), "rb") as pdf_file:
                st.download_button(
                    label="📥 Download Complaint PDF Draft",
                    data=pdf_file.read(),
                    file_name=os.path.basename(str(pdf_path)),
                    mime="application/pdf",
                    key=f"dl_pdf_{violation_id}",
                    use_container_width=True,
                )

    lookups = get_violation_registry_lookups(violation_id)
    if lookups:
        st.markdown("**Registry Lookup Audit Records:**")
        lookups_df = pd.DataFrame(lookups)[
            [
                "request_timestamp",
                "requesting_user_id",
                "provider_name",
                "response_status",
                "registered_owner_name",
                "access_audit_reference",
                "is_simulation",
            ]
        ]
        st.dataframe(lookups_df, use_container_width=True, hide_index=True)


def render_violation_dashboard() -> None:
    """Render Dashboard 2: Overspeeding Cases & Complaint Preparation."""
    st.title("🚨 Dashboard 2: Overspeeding Cases & Review Workflow")
    st.markdown(
        "*Potential overspeeding events that pass camera calibration and evidentiary quality gates. "
        "Every case requires authorized human verification before department registry lookup or notice drafting.*"
    )

    _render_rule_sync_expander()

    df = load_violations_dataframe()
    if df.empty:
        st.info(
            "No overspeeding violation cases are currently in the ledger. "
            "Observations within configured road limits or failing quality checks are excluded from violations. "
            "Use **Speed-Limit Rules & Observation Evaluation** above to evaluate observations against custom thresholds."
        )
        return

    _render_kpis(df)
    st.markdown("---")

    st.subheader("🔍 Filter & Search Violation Cases")
    f1, f2, f3, f4 = st.columns([1.4, 1, 1, 1])
    search_query = f1.text_input("Search Violation ID / Plate / Obs ID:", placeholder="e.g. VIOL or DL99")
    status_options = ["All", "pending_review", "verified", "needs_remeasurement", "rejected"]
    selected_status = f2.selectbox("Review Status:", status_options)
    class_options = ["All"] + sorted(df["vehicle_class"].dropna().unique().tolist())
    selected_class = f3.selectbox("Vehicle Class:", class_options)
    min_excess = f4.number_input("Min Excess Speed (km/h):", min_value=0.0, max_value=150.0, value=0.0, step=5.0)

    filtered_df = load_violations_dataframe(
        search_query=search_query,
        status_filter=selected_status,
        class_filter=selected_class,
        min_excess_speed=float(min_excess),
    )

    st.write(f"Showing **{len(filtered_df)}** matching violation case(s):")

    display_cols = [
        "id",
        "observation_id",
        "vehicle_class",
        "plate_text",
        "plate_confidence",
        "speed_kmph",
        "speed_limit_kmph",
        "excess_speed_kmph",
        "measurement_quality",
        "review_status",
        "api_lookup_status",
        "notice_status",
    ]
    available_cols = [c for c in display_cols if c in filtered_df.columns]
    if filtered_df.empty:
        st.warning("No violation cases match the active filters.")
    else:
        st.dataframe(filtered_df[available_cols], use_container_width=True, height=260, hide_index=True)
        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Violation Ledger (CSV)",
            data=csv_bytes,
            file_name="ai_trafficguard_violations.csv",
            mime="text/csv",
        )

    st.markdown("---")
    _render_case_inspector(df, filtered_df)
