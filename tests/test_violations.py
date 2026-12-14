"""Unit tests for Phase 7: Speed-limit rules, quality gates, and violation review workflow."""

import sys
from pathlib import Path
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Ensure workspace root and src/ are on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "src"))

import database.connection as db_conn
from database.models import Base, Camera, Video, VehicleObservation, Violation
from trafficguard.rules import SpeedLimitRule, QualityGate, SpeedRuleEngine
from trafficguard.speed.schema import SpeedEstimate


@pytest.fixture()
def isolated_db(tmp_path, monkeypatch):
    """Provide an isolated temporary SQLite database for violation workflow tests."""
    db_file = tmp_path / "test_trafficguard.db"
    test_engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    test_session_local = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    monkeypatch.setattr(db_conn, "DB_PATH", db_file)
    monkeypatch.setattr(db_conn, "DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setattr(db_conn, "engine", test_engine)
    monkeypatch.setattr(db_conn, "SessionLocal", test_session_local)

    db_conn.init_db()
    yield test_session_local
    test_engine.dispose()


def _make_estimate(**overrides) -> SpeedEstimate:
    defaults = {
        "track_id": 7,
        "class_name": "car",
        "speed_kmph": 78.5,
        "speed_mps": 78.5 / 3.6,
        "distance_m": 25.0,
        "duration_sec": 1.15,
        "quality_status": "valid",
        "calibration_profile_id": "CALIB-CAM-01-V1",
        "window_frames": 12,
    }
    defaults.update(overrides)
    return SpeedEstimate(**defaults)


def test_speed_limit_rule_resolution():
    """Verify class-specific speed limits and default fallback."""
    rule = SpeedLimitRule(camera_id="CAM-HWY-01", default_limit_kmph=50.0)
    assert rule.get_limit("car") == 60.0
    assert rule.get_limit("BUS") == 40.0
    assert rule.get_limit("unknown_type") == 50.0


def test_quality_gate_rejects_uncalibrated_and_unstable_tracks():
    """Verify QualityGate enforces calibration, frame count, duration, quality_status, and bounds."""
    gate = QualityGate(min_track_frames=5, min_duration_sec=0.2, min_speed_kmph=5.0, max_speed_kmph=200.0)

    ok, status, _ = gate.evaluate(_make_estimate(), calibration_valid=True)
    assert ok is True
    assert status == "valid"

    ok, status, _ = gate.evaluate(_make_estimate(calibration_profile_id=""), calibration_valid=True)
    assert ok is False
    assert status == "uncalibrated_camera"

    ok, status, _ = gate.evaluate(_make_estimate(), calibration_valid=False)
    assert ok is False
    assert status == "uncalibrated_camera"

    ok, status, _ = gate.evaluate(_make_estimate(quality_status="needs_review"), calibration_valid=True)
    assert ok is False
    assert status == "needs_review"

    ok, status, _ = gate.evaluate(_make_estimate(window_frames=3), calibration_valid=True)
    assert ok is False
    assert status == "insufficient_track_length"

    ok, status, _ = gate.evaluate(_make_estimate(duration_sec=0.1), calibration_valid=True)
    assert ok is False
    assert status == "insufficient_duration"

    ok, status, _ = gate.evaluate(_make_estimate(speed_kmph=2.5), calibration_valid=True)
    assert ok is False
    assert status == "stationary_or_negligible"

    ok, status, _ = gate.evaluate(_make_estimate(speed_kmph=250.0), calibration_valid=True)
    assert ok is False
    assert status == "implausible_outlier"


def test_speed_rule_engine_assessment():
    """Verify SpeedRuleEngine flags overspeeding and excludes legal speeds."""
    engine = SpeedRuleEngine()
    engine.register_rule(SpeedLimitRule(camera_id="CAM-01", class_limits={"car": 60.0, "truck": 40.0}))

    is_viol, data, _ = engine.assess_violation(
        speed_estimate=_make_estimate(class_name="car", speed_kmph=75.0),
        camera_id="CAM-01",
        observation_id="OBS-0001",
        event_timestamp=1.5,
        evidence_path="storage/evidence/veh.jpg",
    )
    assert is_viol is True
    assert data is not None
    assert data["speed_limit_kmph"] == 60.0
    assert data["excess_speed_kmph"] == 15.0
    assert data["review_status"] == "pending_review"
    assert data["notice_status"] == "draft"

    is_viol_ok, data_ok, _ = engine.assess_violation(
        speed_estimate=_make_estimate(class_name="car", speed_kmph=58.0),
        camera_id="CAM-01",
        observation_id="OBS-0002",
        event_timestamp=2.0,
    )
    assert is_viol_ok is False
    assert data_ok is None


def test_sync_review_and_audit_trail(isolated_db):
    """Verify end-to-end DB violation sync, filtering, officer review, plate correction, and audit logs."""
    with isolated_db() as db:
        db.add(Camera(id="CAM-HWY-01", camera_name="Cam 1"))
        db.add(
            Video(
                id="VID-01",
                camera_id="CAM-HWY-01",
                filename="clip.mp4",
                storage_path="storage/sample_videos/clip.mp4",
                file_hash="abc123",
                fps=10.0,
                frame_width=840,
                frame_height=480,
                frame_count=30,
                duration_seconds=3.0,
            )
        )
        # Qualifying overspeeding car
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
                plate_confidence=0.62,
                estimated_speed_kmph=82.0,
                speed_quality_status="valid",
                calibration_profile_id="CALIB-CAM-01-V1",
            )
        )
        # Uncalibrated observation (must NOT generate a violation even if speed is high)
        db.add(
            VehicleObservation(
                id="OBS-VID-01-0002",
                video_id="VID-01",
                camera_id="CAM-HWY-01",
                track_id=2,
                vehicle_class="car",
                first_seen_timestamp=0.2,
                last_seen_timestamp=1.4,
                estimated_speed_kmph=95.0,
                speed_quality_status="valid",
                calibration_profile_id=None,
            )
        )
        db.commit()

    created = db_conn.sync_violations_from_observations()
    assert created == 1

    # Idempotent re-sync should not duplicate
    assert db_conn.sync_violations_from_observations() == 0

    df = db_conn.load_violations_dataframe()
    assert len(df) == 1
    viol_id = df.iloc[0]["id"]
    assert df.iloc[0]["excess_speed_kmph"] == 22.0
    assert df.iloc[0]["review_status"] == "pending_review"

    # Officer verifies and corrects plate
    updated = db_conn.update_violation_review(
        violation_id=viol_id,
        new_status="verified",
        reviewed_by="OFFICER-42",
        review_notes="Confirmed against crop",
        corrected_plate="DL01AB1239",
    )
    assert updated is True

    verified_df = db_conn.load_violations_dataframe(status_filter="verified", min_excess_speed=10.0)
    assert len(verified_df) == 1
    assert verified_df.iloc[0]["plate_text"] == "DL01AB1239"
    assert verified_df.iloc[0]["plate_raw_text"] == "DL01AB1234"  # raw OCR preserved
    assert verified_df.iloc[0]["reviewed_by"] == "OFFICER-42"

    logs = db_conn.get_violation_audit_logs(viol_id)
    actions = {entry["action"] for entry in logs}
    assert {"STATUS_CHANGE", "PLATE_CORRECTION"} <= actions
