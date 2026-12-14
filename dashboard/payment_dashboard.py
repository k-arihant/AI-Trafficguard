"""Dashboard 3: Fine & Payment Tracking Ledger (Streamlit)."""

import streamlit as st
import pandas as pd

from database.connection import (
    compute_fines_summary,
    get_notice_payments,
    issue_official_notice,
    load_fines_ledger_dataframe,
    load_issuable_violations_dataframe,
    reconcile_notice_payment,
)


def _render_summary_kpis() -> None:
    """Render authoritative Dashboard 3 KPI metrics."""
    summary = compute_fines_summary()

    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("Total Notices Issued", f"{summary['total_notices']}")
    r1c2.metric("Confirmed Paid", f"{summary['paid_notices']}", "Authoritative")
    r1c3.metric(
        "Pending / Overdue",
        f"{summary['pending_notices']} / {summary['overdue_notices']}",
        f"{summary['unverified_manual_notices']} unverified manual",
    )
    r1c4.metric("Disputed / Cancelled", f"{summary['disputed_cancelled_notices']}")

    r2c1, r2c2, r2c3 = st.columns(3)
    r2c1.metric("Total Amount Issued", f"INR {summary['total_issued_amount']:,.2f}")
    r2c2.metric("Confirmed Received", f"INR {summary['total_confirmed_received']:,.2f}", "Verified Sources Only")
    r2c3.metric("Outstanding Balance", f"INR {summary['outstanding_balance']:,.2f}", delta_color="inverse")


def _render_issue_notice_expander() -> None:
    """Allow authorized officers to issue an official notice from an approved Dashboard 2 draft."""
    with st.expander("📨 Issue Official Notice (From Approved Drafts)", expanded=False):
        issuable = load_issuable_violations_dataframe()
        if issuable.empty:
            st.info(
                "No verified, draft-approved violation cases are awaiting notice issuance. "
                "Verify a case and approve its draft in Dashboard 2 first."
            )
            return

        c1, c2, c3, c4 = st.columns([1.2, 1.2, 0.8, 0.8])
        selected_viol = c1.selectbox("Approved Violation:", issuable["violation_id"].tolist(), key="issue_viol_select")
        default_ref = f"GOV-NTC-{selected_viol.replace('VIOL-', '')}"
        notice_number = c2.text_input("Official Notice Number:", value=default_ref, key="issue_notice_num")
        fine_amount = c3.number_input("Fine Amount (INR):", min_value=100.0, max_value=50000.0, value=2000.0, step=100.0)
        due_days = c4.number_input("Due In (Days):", min_value=1, max_value=180, value=30, step=5)

        a1, a2 = st.columns([1, 1])
        issuer_id = a1.text_input("Issuing Officer ID:", value="OFFICER-01", key="issuer_id")
        issuer_role = a2.selectbox("Acting Role:", ["officer", "admin", "reviewer", "read_only"], key="issuer_role")

        if st.button("📨 Record Official Notice Issuance", key="btn_issue_notice"):
            res = issue_official_notice(
                violation_id=selected_viol,
                official_notice_number=notice_number,
                amount=float(fine_amount),
                issued_by=issuer_id.strip() or "OFFICER-01",
                requesting_role=issuer_role,
                due_days=int(due_days),
            )
            if res["status"] == "ok":
                st.success(f"Issued notice {res['notice_id']} (Ref: {res['official_notice_number']}).")
                st.rerun()
            else:
                st.error(res["detail"])


def _render_reconciliation_drawer(df: pd.DataFrame, filtered_df: pd.DataFrame) -> None:
    """Render authoritative payment reconciliation and status controls for a selected notice."""
    st.subheader("💳 Payment Reconciliation & Notice Status")
    st.caption(
        "Unverified manual entries are labelled **Manually Recorded — Awaiting Verification** and do NOT "
        "mark a notice as paid or reduce the authoritative outstanding balance."
    )

    notice_ids = filtered_df["id"].tolist() if not filtered_df.empty else df["id"].tolist()
    selected_id = st.selectbox("Select Notice Record:", notice_ids, key="notice_select")
    if not selected_id:
        return

    row = df[df["id"] == selected_id].iloc[0]

    info_col, form_col = st.columns([1, 1.3])
    with info_col:
        st.markdown("**Notice Summary:**")
        st.write(f"- **Notice ID:** `{row['id']}` (Violation: `{row['violation_id']}`)")
        st.write(f"- **Official Notice #:** `{row['official_notice_number']}`")
        st.write(f"- **Vehicle / Plate:** `{row['vehicle_class']}` — `{row['plate_text']}`")
        st.write(f"- **Issued / Due Date:** `{row['issue_date']}` → `{row['due_date']}`")
        st.write(f"- **Issued Amount:** `{row['currency']} {row['amount']:,.2f}`")
        st.write(f"- **Confirmed Paid:** `{row['currency']} {row['confirmed_paid']:,.2f}`")
        st.write(f"- **Outstanding Balance:** `{row['currency']} {row['outstanding_balance']:,.2f}`")
        if float(row.get("unverified_amount") or 0.0) > 0:
            st.warning(
                f"Manually Recorded — Awaiting Verification: {row['currency']} {row['unverified_amount']:,.2f} "
                "(excluded from confirmed received total)."
            )
        st.write(f"- **Payment Status:** `{str(row['payment_status']).upper()}`")
        st.write(f"- **Last Reconciliation:** `{row['last_checked']}` (`{row['reconciliation_source']}`)")

    with form_col:
        st.markdown("**Record Payment / Update Status:**")
        actor_c1, actor_c2 = st.columns(2)
        actor_id = actor_c1.text_input("Actor / Officer ID:", value="OFFICER-01", key=f"pay_actor_{selected_id}")
        actor_role = actor_c2.selectbox(
            "Acting Role (RBAC):",
            ["officer", "admin", "reviewer", "read_only"],
            key=f"pay_role_{selected_id}",
        )

        src_c1, src_c2 = st.columns(2)
        source_map = {
            "Unverified Manual Entry (Awaiting Verification)": "unverified_manual",
            "Department Treasury Record (Authoritative)": "department_record",
            "Official Payment Gateway API (Authoritative)": "official_payment_api",
            "Authorized Manual Confirmation (Authoritative)": "authorized_manual_confirmation",
        }
        source_label = src_c1.selectbox("Reconciliation Source:", list(source_map.keys()), key=f"pay_src_{selected_id}")
        reconciliation_source = source_map[source_label]

        target_status = src_c2.selectbox(
            "Action / Target Status:",
            ["paid", "partially_paid", "disputed", "cancelled", "overdue"],
            key=f"pay_status_{selected_id}",
        )

        amt_c1, amt_c2 = st.columns(2)
        default_amt = float(row["outstanding_balance"]) if float(row["outstanding_balance"]) > 0 else float(row["amount"])
        submitted_amount = amt_c1.number_input(
            "Amount (INR):",
            min_value=0.0,
            max_value=100000.0,
            value=default_amt,
            step=100.0,
            key=f"pay_amt_{selected_id}",
        )
        payment_ref = amt_c2.text_input(
            "Official Transaction / Reference ID:",
            placeholder="Required for authoritative reconciliation",
            key=f"pay_ref_{selected_id}",
        )
        notes = st.text_input(
            "Reconciliation Notes:",
            placeholder="Receipt/callback reference or dispute rationale...",
            key=f"pay_notes_{selected_id}",
        )

        if st.button("💾 Submit Reconciliation Update", key=f"btn_pay_{selected_id}", use_container_width=True):
            res = reconcile_notice_payment(
                notice_id=selected_id,
                submitted_amount=float(submitted_amount),
                requested_status=target_status,
                reconciliation_source=reconciliation_source,
                payment_reference=payment_ref,
                actor_id=actor_id.strip() or "OFFICER-01",
                actor_role=actor_role,
                notes=notes.strip() or None,
            )
            if res["status"] == "ok":
                if res["is_authoritative"]:
                    st.success(res["detail"])
                else:
                    st.warning(res["detail"])
                st.rerun()
            else:
                st.error(res["detail"])

    st.markdown("#### 🧾 Notice Payment & Reconciliation History")
    payments = get_notice_payments(selected_id)
    if payments:
        pay_df = pd.DataFrame(payments)[
            [
                "id",
                "amount",
                "payment_status",
                "reconciliation_source",
                "is_authoritative",
                "payment_reference",
                "reconciled_at",
                "recorded_by",
                "notes",
            ]
        ]
        st.dataframe(pay_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No payment or reconciliation transactions recorded for this notice yet.")


def render_payment_dashboard() -> None:
    """Render Dashboard 3: Fine & Payment Tracking Ledger."""
    st.title("💳 Dashboard 3: Fine & Payment Ledger")
    st.markdown(
        "*Authoritative ledger of officially issued notices and their reconciled payment status "
        "(`pending`, `paid`, `partially_paid`, `overdue`, `disputed`, `cancelled`, and `manually_recorded_unverified`).*"
    )

    _render_summary_kpis()
    st.markdown("---")
    _render_issue_notice_expander()

    df = load_fines_ledger_dataframe()
    if df.empty:
        st.info(
            "No official notices have been issued yet. Approve a complaint draft in Dashboard 2 "
            "and record notice issuance above to begin payment tracking."
        )
        return

    st.markdown("---")
    st.subheader("🔍 Search & Filter Issued Notices")
    f1, f2 = st.columns([1.6, 1])
    search_query = f1.text_input("Search Notice ID / Official # / Violation ID / Plate:", placeholder="e.g. NTC or GOV-NTC")
    status_options = [
        "All",
        "pending",
        "paid",
        "partially_paid",
        "overdue",
        "disputed",
        "cancelled",
        "manually_recorded_unverified",
    ]
    selected_status = f2.selectbox("Payment Status:", status_options)

    filtered_df = load_fines_ledger_dataframe(search_query=search_query, status_filter=selected_status)
    st.write(f"Showing **{len(filtered_df)}** notice record(s):")

    display_cols = [
        "id",
        "official_notice_number",
        "violation_id",
        "plate_text",
        "amount",
        "confirmed_paid",
        "outstanding_balance",
        "payment_status",
        "issue_date",
        "due_date",
        "reconciliation_source",
    ]
    available_cols = [c for c in display_cols if c in filtered_df.columns]
    if filtered_df.empty:
        st.warning("No notices match the active filters.")
    else:
        st.dataframe(filtered_df[available_cols], use_container_width=True, height=250, hide_index=True)
        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Export Fine & Payment Ledger (CSV)",
            data=csv_bytes,
            file_name="ai_trafficguard_fines_ledger.csv",
            mime="text/csv",
        )

    st.markdown("---")
    _render_reconciliation_drawer(df, filtered_df)
