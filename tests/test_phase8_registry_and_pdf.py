"""Unit tests for Phase 8: Authorized registry adapter, RBAC, and ReportLab PDF drafts."""

import sys
from pathlib import Path
from PIL import Image
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

import database.connection as db_conn
from database.models import Camera, VehicleObservation, Video, Violation
from trafficguard.registry import (
    OfficialDepartmentRegistryAdapter,
    RegistryLookupRequest,
    RegistryService,
    SyntheticMockRegistryAdapter,
)
from trafficguard.reports import ComplaintReportContext, generate_complaint_pdf_draft


@pytest.fixture()
def isolated_db(tmp_path, monkeypatch):
    """Provide an isolated temporary SQLite database for Phase 8 tests."""
    db_file = tmp_path / "test_phase8.db"
    test_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    test_session_local = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    monkeypatch.setattr(db_conn, "DB_PATH", db_file)
    monkeypatch.setattr(db_conn, "DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setattr(db_conn, "engine", test_engine)
    monkeypatch.setattr(db_conn, "SessionLocal", test_session_local)

    db_conn.init_db()
    yield test_session_local
    test_engine.dispose()


def test_official_adapter_disabled_without_credentials(monkeypatch):
    """Official registry adapter must remain disabled unless authorized and configured."""
    monkeypatch.delenv("TRAFFICGUARD_REGISTRY_AUTHORIZED", raising=False)
    monkeypatch.delenv("TRAFFICGUARD_REGISTRY_URL", raising=False)
    monkeypatch.delenv("TRAFFICGUARD_REGISTRY_TOKEN", raising=False)

    adapter = OfficialDepartmentRegistryAdapter()
    assert adapter.is_configured() is False

    service = RegistryService(adapter=adapter)
    result = service.execute_lookup(
        RegistryLookupRequest(
            violation_id="VIOL-0001",
            plate_number="DL01AB1234",
            requesting_user_id="OFFICER-01",
            requesting_role="officer",
            violation_review_status="verified",
        )
    )
    assert result.response_status == "unavailable"
    assert result.registered_owner_name is None
    assert result.is_simulation is False


def test_registry_service_enforces_rbac_and_verification_gate():
    """RegistryService denies unauthorized roles and unverified violations."""
    service = RegistryService(adapter=SyntheticMockRegistryAdapter())

    denied_role = service.execute_lookup(
        RegistryLookupRequest(
            violation_id="VIOL-0001",
            plate_number="DL01AB1234",
            requesting_user_id="VIEWER-01",
            requesting_role="read_only",
            violation_review_status="verified",
        )
    )
    assert denied_role.response_status == "denied"
    assert denied_role.registered_owner_name is None

    denied_unverified = service.execute_lookup(
        RegistryLookupRequest(
            violation_id="VIOL-0001",
            plate_number="DL01AB1234",
            requesting_user_id="OFFICER-01",
            requesting_role="officer",
            violation_review_status="pending_review",
        )
    )
    assert denied_unverified.response_status == "denied"

    allowed = service.execute_lookup(
        RegistryLookupRequest(
            violation_id="VIOL-0001",
            plate_number="DL01AB1234",
            requesting_user_id="OFFICER-01",
            requesting_role="officer",
            violation_review_status="verified",
        )
    )
    assert allowed.succeeded is True
    assert allowed.is_simulation is True
    assert "[SYNTHETIC DEMO]" in (allowed.registered_owner_name or "")


def test_synthetic_adapter_rejects_unreadable_plate():
    """Synthetic adapter must not fabricate an owner for UNREADABLE plates."""
    adapter = SyntheticMockRegistryAdapter()
    res = adapter.lookup("UNREADABLE", violation_id="VIOL-0002", audit_ref="AUD-TEST")
    assert res.response_status == "failed"
    assert res.registered_owner_name is None


def test_generate_complaint_pdf_draft_with_crops(tmp_path):
    """ReportLab generator builds a valid PDF draft with and without image crops."""
    veh_img_path = tmp_path / "veh.jpg"
    plate_img_path = tmp_path / "plate.jpg"
    Image.new("RGB", (160, 100), color=(40, 90, 160)).save(veh_img_path)
    Image.new("RGB", (120, 40), color=(230, 230, 230)).save(plate_img_path)

    pdf_out = tmp_path / "complaint_viol_0001.pdf"
    ctx = ComplaintReportContext(
        violation_id="VIOL-0001",
        observation_id="OBS-VID-01-0001",
        camera_id="CAM-HWY-01",
        location_label="Highway KM-42 North",
        road_segment="Segment A",
        event_timestamp_sec=1.25,
        vehicle_class="car",
        plate_text="DL01AB1234",
        plate_raw_text="DL01AB1234",
        plate_confidence=0.91,
        observation_review_status="verified",
        speed_kmph=82.4,
        speed_limit_kmph=60.0,
        excess_speed_kmph=22.4,
        calibration_profile_id="CALIB-CAM-01-V1",
        measurement_quality="valid",
        violation_review_status="verified",
        reviewed_by="OFFICER-01",
        reviewed_at="2026-12-14 23:40:00",
        review_notes="Confirmed against calibrated crop.",
        video_filename="traffic_sample.mp4",
        video_file_hash="deadbeef1234",
        evidence_image_path=str(veh_img_path),
        plate_crop_path=str(plate_img_path),
        api_lookup_status="successful",
        registered_owner_name="Demo Owner A [SYNTHETIC DEMO]",
        registry_provider_name="SYNTHETIC_DEMO_ADAPTER",
        registry_provider_reference="SIM-REF-1234",
        registry_lookup_timestamp="2026-12-14 23:41:00",
        registry_is_simulation=True,
        notice_status="draft",
    )
    out = generate_complaint_pdf_draft(ctx, output_path=str(pdf_out))
    assert Path(out).exists()
    raw_bytes = Path(out).read_bytes()
    assert raw_bytes.startswith(b"%PDF-")
    assert len(raw_bytes) > 1500


def test_db_registry_lookup_and_pdf_draft_workflow(isolated_db, tmp_path):
    """Verify end-to-end DB registry lookup, audit trail, ReportLab draft generation, and approval."""
    with isolated_db() as db:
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
                plate_raw_text="DL99XX9999",
                plate_clean_text="DL99XX9999",
                plate_confidence=0.88,
                estimated_speed_kmph=84.0,
                speed_quality_status="valid",
                calibration_profile_id="CALIB-CAM-01-V1",
            )
        )
        db.add(
            Violation(
                id="VIOL-0001",
                observation_id="OBS-VID-01-0001",
                speed_kmph=84.0,
                speed_limit_kmph=60.0,
                excess_speed_kmph=24.0,
                event_timestamp=0.2,
                calibration_profile_id="CALIB-CAM-01-V1",
                measurement_quality="valid",
                review_status="verified",
                reviewed_by="OFFICER-01",
            )
        )
        db.commit()

    # Unauthorized role denied and audited
    denied = db_conn.perform_registry_lookup(
        violation_id="VIOL-0001",
        requesting_user_id="AUDITOR-01",
        requesting_role="read_only",
        adapter_mode="synthetic",
    )
    assert denied["status"] == "denied"

    # Authorized officer lookup succeeds with synthetic adapter
    res = db_conn.perform_registry_lookup(
        violation_id="VIOL-0001",
        requesting_user_id="OFFICER-01",
        requesting_role="officer",
        adapter_mode="synthetic",
    )
    assert res["status"] == "successful"
    assert "[SYNTHETIC DEMO]" in res["registered_owner_name"]

    lookups = db_conn.get_violation_registry_lookups("VIOL-0001")
    assert len(lookups) == 2

    # Generate PDF draft
    pdf_res = db_conn.generate_violation_complaint_draft(
        violation_id="VIOL-0001",
        generated_by="OFFICER-01",
        requesting_role="officer",
        output_dir=str(tmp_path / "reports"),
    )
    assert pdf_res["status"] == "ok"
    assert Path(pdf_res["pdf_path"]).read_bytes().startswith(b"%PDF-")

    # Approve notice draft
    app_res = db_conn.approve_violation_notice_draft(
        violation_id="VIOL-0001",
        approved_by="OFFICER-01",
        requesting_role="officer",
    )
    assert app_res == {"status": "ok", "notice_status": "approved"}

    logs = db_conn.get_violation_audit_logs("VIOL-0001")
    actions = {entry["action"] for entry in logs}
    assert {"REGISTRY_LOOKUP", "PDF_DRAFT_GENERATED", "NOTICE_DRAFT_APPROVED"} <= actions
