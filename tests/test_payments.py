"""Unit tests for Phase 9: Authoritative fine notices and payment reconciliation."""

from datetime import datetime, timedelta, timezone
import sys
from pathlib import Path
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

import database.connection as db_conn
from database.models import Camera, Notice, VehicleObservation, Video, Violation
from trafficguard.payments import (
    PaymentReconciliationRequest,
    PaymentReconciliationService,
    compute_authoritative_balance,
)


@pytest.fixture()
def isolated_db(tmp_path, monkeypatch):
    """Provide an isolated temporary SQLite database for Phase 9 tests."""
    db_file = tmp_path / "test_phase9.db"
    test_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    test_session_local = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    monkeypatch.setattr(db_conn, "DB_PATH", db_file)
    monkeypatch.setattr(db_conn, "DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setattr(db_conn, "engine", test_engine)
    monkeypatch.setattr(db_conn, "SessionLocal", test_session_local)

    db_conn.init_db()
    yield test_session_local
    test_engine.dispose()


def _seed_approved_violation(session_factory):
    with session_factory() as db:
        db.add(Camera(id="CAM-HWY-01", camera_name="Cam 1"))
        db.add(
            Video(
                id="VID-01",
                camera_id="CAM-HWY-01",
                filename="clip.mp4",
                storage_path="storage/sample_videos/clip.mp4",
                file_hash="sha256-sample",
                fps=10.0,
                frame_width=840,
                frame_height=480,
                frame_count=30,
                duration_seconds=3.0,
            )
        )
        db.add(
            VehicleObservation(
                id="OBS-VID-01-0001",
                video_id="VID-01",
                camera_id="CAM-HWY-01",
                track_id=1,
                vehicle_class="car",
                first_seen_timestamp=0.2,
                last_seen_timestamp=1.4,
                plate_raw_text="DL01AB1234",
                plate_clean_text="DL01AB1234",
                plate_confidence=0.92,
                estimated_speed_kmph=82.0,
                speed_quality_status="valid",
                calibration_profile_id="CALIB-CAM-01-V1",
            )
        )
        db.add(
            Violation(
                id="VIOL-0001",
                observation_id="OBS-VID-01-0001",
                speed_kmph=82.0,
                speed_limit_kmph=60.0,
                excess_speed_kmph=22.0,
                event_timestamp=0.2,
                calibration_profile_id="CALIB-CAM-01-V1",
                measurement_quality="valid",
                review_status="verified",
                reviewed_by="OFFICER-01",
                notice_status="approved",
                complaint_pdf_path="storage/reports/complaint_viol-0001.pdf",
            )
        )
        db.commit()


def test_unverified_manual_entry_never_marks_paid():
    """Unverified manual payments must stay awaiting verification with zero authoritative delta."""
    service = PaymentReconciliationService()
    res = service.reconcile(
        PaymentReconciliationRequest(
            notice_id="NTC-0001",
            notice_amount=2000.0,
            already_confirmed_paid=0.0,
            submitted_amount=2000.0,
            requested_status="paid",
            reconciliation_source="unverified_manual",
            payment_reference=None,
            payment_provider="MANUAL_ENTRY",
            actor_id="OFFICER-01",
            actor_role="officer",
        )
    )
    assert res.accepted is True
    assert res.is_authoritative is False
    assert res.resulting_payment_status == "manually_recorded_unverified"
    assert res.confirmed_amount_delta == 0.0

    confirmed, outstanding = compute_authoritative_balance(
        2000.0,
        [
            {"amount": 2000.0, "payment_status": "manually_recorded_unverified", "is_authoritative": False},
        ],
    )
    assert confirmed == 0.0
    assert outstanding == 2000.0


def test_reconciliation_requires_rbac_and_reference_id():
    """RBAC and official reference requirements must be enforced on authoritative updates."""
    service = PaymentReconciliationService()

    denied = service.reconcile(
        PaymentReconciliationRequest(
            notice_id="NTC-0001",
            notice_amount=2000.0,
            already_confirmed_paid=0.0,
            submitted_amount=2000.0,
            requested_status="paid",
            reconciliation_source="department_record",
            payment_reference="TXN-999",
            payment_provider="TREASURY",
            actor_id="VIEWER-01",
            actor_role="read_only",
        )
    )
    assert denied.accepted is False
    assert denied.resulting_payment_status == "denied"

    missing_ref = service.reconcile(
        PaymentReconciliationRequest(
            notice_id="NTC-0001",
            notice_amount=2000.0,
            already_confirmed_paid=0.0,
            submitted_amount=2000.0,
            requested_status="paid",
            reconciliation_source="official_payment_api",
            payment_reference="",
            payment_provider="GOV_PAY",
            actor_id="OFFICER-01",
            actor_role="officer",
        )
    )
    assert missing_ref.accepted is False
    assert missing_ref.resulting_payment_status == "invalid"


def test_db_notice_issuance_partial_and_full_reconciliation(isolated_db):
    """Verify end-to-end notice issuance, unverified vs authoritative reconciliation, and KPI summary."""
    _seed_approved_violation(isolated_db)

    issuable = db_conn.load_issuable_violations_dataframe()
    assert len(issuable) == 1

    # Unauthorized role cannot issue
    denied_issue = db_conn.issue_official_notice(
        violation_id="VIOL-0001",
        official_notice_number="GOV-2026-0001",
        amount=2000.0,
        issued_by="VIEWER-01",
        requesting_role="read_only",
    )
    assert denied_issue["status"] == "denied"

    issued = db_conn.issue_official_notice(
        violation_id="VIOL-0001",
        official_notice_number="GOV-2026-0001",
        amount=2000.0,
        issued_by="OFFICER-01",
        requesting_role="officer",
    )
    assert issued["status"] == "ok"
    notice_id = issued["notice_id"]

    # Unverified manual entry leaves outstanding balance at 2000.0
    manual_res = db_conn.reconcile_notice_payment(
        notice_id=notice_id,
        submitted_amount=2000.0,
        requested_status="paid",
        reconciliation_source="unverified_manual",
        payment_reference=None,
        actor_id="OFFICER-01",
        actor_role="officer",
    )
    assert manual_res["status"] == "ok"
    assert manual_res["payment_status"] == "manually_recorded_unverified"
    assert manual_res["is_authoritative"] is False

    summary_after_manual = db_conn.compute_fines_summary()
    assert summary_after_manual["total_confirmed_received"] == 0.0
    assert summary_after_manual["outstanding_balance"] == 2000.0
    assert summary_after_manual["unverified_manual_notices"] == 1

    # Partial authoritative payment (500.0)
    part_res = db_conn.reconcile_notice_payment(
        notice_id=notice_id,
        submitted_amount=500.0,
        requested_status="partially_paid",
        reconciliation_source="department_record",
        payment_reference="TREASURY-PART-01",
        actor_id="OFFICER-01",
        actor_role="officer",
    )
    assert part_res["payment_status"] == "partially_paid"
    assert part_res["is_authoritative"] is True

    # Remaining authoritative payment (1500.0) settles notice as paid
    full_res = db_conn.reconcile_notice_payment(
        notice_id=notice_id,
        submitted_amount=1500.0,
        requested_status="paid",
        reconciliation_source="official_payment_api",
        payment_reference="GOVPAY-FULL-02",
        actor_id="OFFICER-01",
        actor_role="officer",
    )
    assert full_res["payment_status"] == "paid"
    assert full_res["is_authoritative"] is True

    summary_paid = db_conn.compute_fines_summary()
    assert summary_paid["paid_notices"] == 1
    assert summary_paid["total_confirmed_received"] == 2000.0
    assert summary_paid["outstanding_balance"] == 0.0
    assert len(db_conn.get_notice_payments(notice_id)) == 3


def test_overdue_and_dispute_transitions(isolated_db):
    """Verify overdue detection from past due_at and disputed notice status."""
    _seed_approved_violation(isolated_db)
    issued = db_conn.issue_official_notice(
        violation_id="VIOL-0001",
        official_notice_number="GOV-2026-0002",
        amount=1500.0,
        issued_by="OFFICER-01",
        requesting_role="officer",
    )
    notice_id = issued["notice_id"]

    # Force due_at into the past to verify overdue detection
    with isolated_db() as db:
        notice = db.query(Notice).filter(Notice.id == notice_id).first()
        notice.due_at = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=5)
        db.commit()

    df_overdue = db_conn.load_fines_ledger_dataframe(status_filter="overdue")
    assert len(df_overdue) == 1

    disp_res = db_conn.reconcile_notice_payment(
        notice_id=notice_id,
        submitted_amount=0.0,
        requested_status="disputed",
        reconciliation_source="department_record",
        payment_reference="DISP-2026-01",
        actor_id="OFFICER-01",
        actor_role="officer",
        notes="Vehicle owner contested speed reading.",
    )
    assert disp_res["status"] == "ok"
    assert disp_res["payment_status"] == "disputed"

    df_disp = db_conn.load_fines_ledger_dataframe(status_filter="disputed")
    assert len(df_disp) == 1
    assert df_disp.iloc[0]["notice_status"] == "disputed"
