"""End-to-end Phase 10 integration tests across FastAPI, RBAC, DB, PDF drafts, and payments."""

import sys
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

import database.connection as db_conn
from database.models import Camera, VehicleObservation, Video
from backend.main import app


@pytest.fixture()
def e2e_client(tmp_path, monkeypatch):
    """Provide an isolated DB and FastAPI TestClient seeded with calibrated observations."""
    db_file = tmp_path / "test_e2e.db"
    test_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    test_session_local = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    monkeypatch.setattr(db_conn, "DB_PATH", db_file)
    monkeypatch.setattr(db_conn, "DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setattr(db_conn, "engine", test_engine)
    monkeypatch.setattr(db_conn, "SessionLocal", test_session_local)

    db_conn.init_db()

    veh_crop = tmp_path / "veh_crop.jpg"
    plate_crop = tmp_path / "plate_crop.jpg"
    Image.new("RGB", (140, 90), color=(30, 80, 140)).save(veh_crop)
    Image.new("RGB", (100, 35), color=(240, 240, 240)).save(plate_crop)

    with test_session_local() as db:
        db.add(Camera(id="CAM-HWY-01", camera_name="Highway Cam 01"))
        db.add(
            Video(
                id="VID-E2E-01",
                camera_id="CAM-HWY-01",
                filename="e2e_sample.mp4",
                storage_path="storage/sample_videos/e2e_sample.mp4",
                file_hash="hash-e2e-001",
                fps=10.0,
                frame_width=840,
                frame_height=480,
                frame_count=30,
                duration_seconds=3.0,
            )
        )
        # Valid overspeeding car
        db.add(
            VehicleObservation(
                id="OBS-E2E-0001",
                video_id="VID-E2E-01",
                camera_id="CAM-HWY-01",
                track_id=1,
                vehicle_class="car",
                first_seen_timestamp=0.3,
                last_seen_timestamp=1.6,
                plate_raw_text="DL01AB1234",
                plate_clean_text="DL01AB1234",
                plate_confidence=0.64,
                estimated_speed_kmph=84.5,
                speed_quality_status="valid",
                calibration_profile_id="CALIB-CAM-01-V1",
                evidence_image_path=str(veh_crop),
                plate_crop_path=str(plate_crop),
                review_status="uncertain",
            )
        )
        # Compliant speed car (must not become a violation)
        db.add(
            VehicleObservation(
                id="OBS-E2E-0002",
                video_id="VID-E2E-01",
                camera_id="CAM-HWY-01",
                track_id=2,
                vehicle_class="car",
                first_seen_timestamp=0.3,
                last_seen_timestamp=1.6,
                plate_raw_text="DL02CD5678",
                plate_clean_text="DL02CD5678",
                plate_confidence=0.95,
                estimated_speed_kmph=52.0,
                speed_quality_status="valid",
                calibration_profile_id="CALIB-CAM-01-V1",
                review_status="verified",
            )
        )
        db.commit()

    created = db_conn.sync_violations_from_observations()
    assert created == 1

    with TestClient(app) as client:
        yield client, tmp_path

    test_engine.dispose()


def test_api_authentication_and_rbac_enforcement(e2e_client):
    """Verify missing auth, invalid role, owner redaction, and role restrictions."""
    client, _ = e2e_client

    assert client.get("/health").status_code == 200
    assert client.get("/api/observations").status_code == 401
    assert client.get("/api/observations", headers={"X-User-Id": "u1", "X-User-Role": "invalid"}).status_code == 403

    ro_headers = {"X-User-Id": "VIEWER-1", "X-User-Role": "read_only"}
    rev_headers = {"X-User-Id": "REV-1", "X-User-Role": "reviewer"}

    # read_only cannot review or run registry lookup
    r_rev = client.post(
        "/api/violations/VIOL-E2E-0001/review",
        headers=ro_headers,
        json={"new_status": "verified"},
    )
    assert r_rev.status_code == 403

    r_lookup = client.post(
        "/api/violations/VIOL-E2E-0001/registry-lookup",
        headers=rev_headers,
        json={"adapter_mode": "synthetic"},
    )
    assert r_lookup.status_code == 403

    # Non-officer roles receive redacted registered_owner field
    viols = client.get("/api/violations", headers=ro_headers).json()
    assert viols["count"] == 1
    assert "RESTRICTED" in viols["items"][0]["registered_owner"]


def test_full_end_to_end_case_lifecycle(e2e_client):
    """Walk one overspeeding case from observation through review, lookup, PDF draft, notice, and payment."""
    client, tmp_path = e2e_client
    officer = {"X-User-Id": "OFFICER-07", "X-User-Role": "officer"}
    reviewer = {"X-User-Id": "REVIEWER-02", "X-User-Role": "reviewer"}

    # 1. Dashboard 1 observations visible
    obs_res = client.get("/api/observations", headers=reviewer)
    assert obs_res.status_code == 200
    assert obs_res.json()["count"] == 2

    # 2. Reviewer verifies violation & corrects plate (preserving raw OCR)
    rev_res = client.post(
        "/api/violations/VIOL-E2E-0001/review",
        headers=reviewer,
        json={
            "new_status": "verified",
            "review_notes": "Verified plate and calibrated speed.",
            "corrected_plate": "DL01AB1234",
        },
    )
    assert rev_res.status_code == 200

    # 3. Official adapter remains unavailable when unconfigured
    off_lookup = client.post(
        "/api/violations/VIOL-E2E-0001/registry-lookup",
        headers=officer,
        json={"adapter_mode": "disabled"},
    )
    assert off_lookup.status_code == 200
    assert off_lookup.json()["status"] == "unavailable"

    # 4. Synthetic demo adapter returns labelled simulation owner
    syn_lookup = client.post(
        "/api/violations/VIOL-E2E-0001/registry-lookup",
        headers=officer,
        json={"adapter_mode": "synthetic"},
    )
    assert syn_lookup.status_code == 200
    assert syn_lookup.json()["status"] == "successful"
    assert "[SYNTHETIC DEMO]" in syn_lookup.json()["registered_owner_name"]

    # 5. Generate ReportLab PDF draft & approve
    pdf_res = client.post(
        "/api/violations/VIOL-E2E-0001/complaint-draft",
        headers=officer,
        json={"output_dir": str(tmp_path / "reports")},
    )
    assert pdf_res.status_code == 200
    assert Path(pdf_res.json()["pdf_path"]).read_bytes().startswith(b"%PDF-")

    app_res = client.post("/api/violations/VIOL-E2E-0001/approve-draft", headers=officer)
    assert app_res.status_code == 200
    assert app_res.json()["notice_status"] == "approved"

    # 6. Issue official notice
    issue_res = client.post(
        "/api/notices/VIOL-E2E-0001/issue",
        headers=officer,
        json={"official_notice_number": "GOV-E2E-2026-01", "amount": 2000.0, "due_days": 30},
    )
    assert issue_res.status_code == 200
    notice_id = issue_res.json()["notice_id"]

    # 7. Unverified manual entry must NOT reduce authoritative balance
    unverified_pay = client.post(
        "/api/payments/reconcile",
        headers=officer,
        json={
            "notice_id": notice_id,
            "submitted_amount": 2000.0,
            "requested_status": "paid",
            "reconciliation_source": "unverified_manual",
            "notes": "Driver uploaded unverified screenshot",
        },
    )
    assert unverified_pay.status_code == 200
    assert unverified_pay.json()["payment_status"] == "manually_recorded_unverified"
    assert unverified_pay.json()["is_authoritative"] is False

    summary_mid = client.get("/api/dashboard/summary", headers=officer).json()
    assert summary_mid["fines"]["total_confirmed_received"] == 0.0
    assert summary_mid["fines"]["outstanding_balance"] == 2000.0

    # 8. Authoritative payment settles notice
    auth_pay = client.post(
        "/api/payments/reconcile",
        headers=officer,
        json={
            "notice_id": notice_id,
            "submitted_amount": 2000.0,
            "requested_status": "paid",
            "reconciliation_source": "official_payment_api",
            "payment_reference": "GOVPAY-E2E-9988",
        },
    )
    assert auth_pay.status_code == 200
    assert auth_pay.json()["payment_status"] == "paid"
    assert auth_pay.json()["is_authoritative"] is True

    summary_end = client.get("/api/dashboard/summary", headers=officer).json()
    assert summary_end["observations"]["total"] == 2
    assert summary_end["violations"]["verified"] == 1
    assert summary_end["fines"]["paid_notices"] == 1
    assert summary_end["fines"]["total_confirmed_received"] == 2000.0
    assert summary_end["fines"]["outstanding_balance"] == 0.0

    # 9. Audit trail captured all critical transitions
    audit_res = client.get("/api/audit-logs/VIOL-E2E-0001", headers=officer)
    assert audit_res.status_code == 200
    actions = {item["action"] for item in audit_res.json()["items"]}
    assert {"STATUS_CHANGE", "PLATE_CORRECTION", "REGISTRY_LOOKUP", "PDF_DRAFT_GENERATED", "NOTICE_DRAFT_APPROVED"} <= actions
