"""Database connection and ingestion utilities using SQLAlchemy."""

import os
import sys
import json
from pathlib import Path
from typing import Generator, List, Dict, Any, Optional
from datetime import datetime, timedelta, timezone
import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, Session

# Ensure src/ is importable
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from .models import (
    Base,
    Camera,
    Video,
    VehicleObservation,
    Violation,
    AuditLog,
    VehicleRegistryLookup,
    Notice,
    Payment,
)

DB_PATH = Path(__file__).resolve().parent / "trafficguard.db"
DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _ensure_schema_migrations():
    """Apply additive column migrations on existing SQLite databases."""
    inspector = inspect(engine)
    if "violations" not in inspector.get_table_names():
        return

    existing_cols = {col["name"] for col in inspector.get_columns("violations")}
    migrations = {
        "api_lookup_status": "VARCHAR(50) DEFAULT 'not_requested'",
        "registered_owner": "VARCHAR(255)",
        "complaint_pdf_path": "VARCHAR(500)",
        "notice_status": "VARCHAR(50) DEFAULT 'draft'",
    }
    with engine.begin() as conn:
        for col_name, col_def in migrations.items():
            if col_name not in existing_cols:
                conn.execute(text(f"ALTER TABLE violations ADD COLUMN {col_name} {col_def}"))


def init_db():
    """Create all database tables if they do not exist and apply additive migrations."""
    Base.metadata.create_all(bind=engine)
    _ensure_schema_migrations()


def get_db() -> Generator[Session, None, None]:
    """Provide a transactional database session."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def seed_camera(camera_id: str = "CAM-HWY-01", camera_name: str = "Highway 01 Speed Cam") -> Camera:
    """Ensure standard camera record exists in database."""
    init_db()
    with SessionLocal() as db:
        cam = db.query(Camera).filter(Camera.id == camera_id).first()
        if not cam:
            cam = Camera(
                id=camera_id,
                camera_name=camera_name,
                location_label="Highway KM-42 North",
                road_segment="Segment A (Calibrated 30m)",
                camera_type="fixed",
                is_active=True,
            )
            db.add(cam)
            db.commit()
            db.refresh(cam)
        return cam


def sync_pipeline_results_to_db(
    meta_dict: Dict[str, Any],
    plate_obs_file: str = "storage/evidence/plate_observations.json",
    speed_file: str = "storage/evidence/speed_summary.json",
) -> int:
    """Ingest pipeline execution outputs into the SQLite database.

    Args:
        meta_dict: Video metadata dictionary.
        plate_obs_file: JSON path of plate observations.
        speed_file: JSON path of speed estimates.

    Returns:
        Number of observations synchronized.
    """
    init_db()
    camera_id = meta_dict.get("camera_id", "CAM-HWY-01")
    seed_camera(camera_id=camera_id)

    # Load JSON files
    plate_data = {}
    if os.path.exists(plate_obs_file):
        with open(plate_obs_file, "r", encoding="utf-8") as f:
            plate_data = json.load(f)

    speed_data = {}
    if os.path.exists(speed_file):
        with open(speed_file, "r", encoding="utf-8") as f:
            speed_data = json.load(f)

    # Map speeds by track_id
    speed_by_track = {
        s["track_id"]: s for s in speed_data.get("estimates", [])
    }

    with SessionLocal() as db:
        # 1. Sync Video record
        vid_id = meta_dict.get("video_id", "VID-001")
        video = db.query(Video).filter(Video.id == vid_id).first()
        if not video:
            video = Video(
                id=vid_id,
                camera_id=camera_id,
                filename=meta_dict.get("filename", "traffic_sample.mp4"),
                storage_path=meta_dict.get("file_path", ""),
                file_hash=meta_dict.get("file_hash", "none"),
                fps=meta_dict.get("fps", 10.0),
                frame_width=meta_dict.get("frame_width", 840),
                frame_height=meta_dict.get("frame_height", 482),
                frame_count=meta_dict.get("frame_count", 30),
                duration_seconds=meta_dict.get("duration_seconds", 3.0),
                processing_status="processed",
            )
            db.add(video)
            db.commit()

        # 2. Sync Vehicle Observations
        observations_list = plate_data.get("observations", [])
        inserted_count = 0

        for obs in observations_list:
            t_id = obs["track_id"]
            obs_id = f"OBS-{vid_id[-6:]}-{t_id:04d}"

            existing = db.query(VehicleObservation).filter(VehicleObservation.id == obs_id).first()
            speed_rec = speed_by_track.get(t_id, {})

            if not existing:
                new_obs = VehicleObservation(
                    id=obs_id,
                    video_id=vid_id,
                    camera_id=camera_id,
                    track_id=t_id,
                    vehicle_class=obs["vehicle_class"],
                    first_seen_timestamp=obs["timestamp"],
                    last_seen_timestamp=obs["timestamp"] + 1.5,
                    plate_raw_text=obs.get("plate_raw_text"),
                    plate_clean_text=obs.get("plate_clean_text"),
                    plate_confidence=obs.get("plate_confidence"),
                    estimated_speed_kmph=speed_rec.get("speed_kmph"),
                    speed_quality_status=speed_rec.get("quality_status", "valid"),
                    calibration_profile_id=speed_data.get("calibration_profile_id"),
                    evidence_image_path=obs.get("evidence_image_path"),
                    plate_crop_path=obs.get("plate_crop_path"),
                    review_status=obs.get("review_status", "unreviewed"),
                )
                db.add(new_obs)
                inserted_count += 1
            else:
                # Update speed if updated
                if speed_rec.get("speed_kmph"):
                    existing.estimated_speed_kmph = speed_rec.get("speed_kmph")
                    existing.speed_quality_status = speed_rec.get("quality_status", "valid")

        db.commit()

        # 3. Sync Violations
        violation_records = speed_data.get("violation_records", [])
        for v in violation_records:
            v_id = f"VIOL-{vid_id[-6:]}-{len(db.query(Violation).all())+1:04d}"
            # Find matching observation
            obs_match = db.query(VehicleObservation).filter(
                VehicleObservation.video_id == vid_id,
                VehicleObservation.track_id == int(v["observation_id"].split("-")[-1])
            ).first()

            if obs_match:
                existing_v = db.query(Violation).filter(Violation.observation_id == obs_match.id).first()
                if not existing_v:
                    viol = Violation(
                        id=v_id,
                        observation_id=obs_match.id,
                        speed_kmph=v["speed_kmph"],
                        speed_limit_kmph=v["speed_limit_kmph"],
                        excess_speed_kmph=v["excess_speed_kmph"],
                        event_timestamp=v["event_timestamp"],
                        evidence_path=obs_match.evidence_image_path,
                        calibration_profile_id=v["calibration_profile_id"],
                        measurement_quality=v["measurement_quality"],
                        review_status="pending_review",
                    )
                    db.add(viol)
        db.commit()

        return inserted_count


def load_observations_dataframe(
    search_query: Optional[str] = None,
    class_filter: Optional[str] = None,
    status_filter: Optional[str] = None,
) -> pd.DataFrame:
    """Query observations with optional filtering for Dashboard 1."""
    init_db()
    with SessionLocal() as db:
        query = db.query(VehicleObservation)

        if class_filter and class_filter.lower() != "all":
            query = query.filter(VehicleObservation.vehicle_class == class_filter.lower())

        if status_filter and status_filter.lower() != "all":
            query = query.filter(VehicleObservation.review_status == status_filter.lower())

        results = query.all()
        data = [r.to_dict() for r in results]

    df = pd.DataFrame(data)
    if not df.empty and search_query:
        sq = search_query.strip().upper()
        df = df[
            df["id"].str.upper().str.contains(sq, na=False)
            | df["plate_clean_text"].str.upper().str.contains(sq, na=False)
            | df["vehicle_class"].str.upper().str.contains(sq, na=False)
        ]

    return df


def update_observation_review(
    observation_id: str,
    reviewed_plate: str,
    new_status: str = "verified",
    performed_by: str = "OFFICER-DEFAULT",
) -> bool:
    """Allow human reviewer to verify/correct a license plate reading with audit trail."""
    init_db()
    with SessionLocal() as db:
        obs = db.query(VehicleObservation).filter(VehicleObservation.id == observation_id).first()
        if not obs:
            return False

        old_plate = obs.plate_reviewed_text or obs.plate_clean_text
        old_status = obs.review_status
        new_plate = reviewed_plate.strip().upper()

        obs.plate_reviewed_text = new_plate
        obs.review_status = new_status

        # Create audit entry
        audit = AuditLog(
            entity_type="observation",
            entity_id=observation_id,
            action="PLATE_CORRECTION",
            performed_by=performed_by,
            old_value=f"status={old_status}, plate={old_plate}",
            new_value=f"status={new_status}, plate={new_plate}",
            notes="Plate verified/corrected via officer console",
        )
        db.add(audit)
        db.commit()
        return True


def load_violations_dataframe(
    search_query: Optional[str] = None,
    status_filter: Optional[str] = None,
    class_filter: Optional[str] = None,
    min_excess_speed: float = 0.0,
) -> pd.DataFrame:
    """Load joined violation records matching Dashboard 2 requirements.

    Returns DataFrame with columns:
        id, observation_id, camera_id, location_label, vehicle_class,
        plate_text, plate_confidence, speed_kmph, speed_limit_kmph,
        excess_speed_kmph, event_timestamp, calibration_profile_id,
        measurement_quality, review_status, reviewed_by, reviewed_at,
        review_notes, evidence_path, plate_crop_path, api_lookup_status,
        registered_owner, complaint_pdf_path, notice_status
    """
    init_db()
    with SessionLocal() as db:
        query = (
            db.query(Violation, VehicleObservation, Camera)
            .join(VehicleObservation, Violation.observation_id == VehicleObservation.id)
            .join(Camera, VehicleObservation.camera_id == Camera.id)
        )

        if status_filter and status_filter.lower() != "all":
            query = query.filter(Violation.review_status == status_filter.lower())

        if class_filter and class_filter.lower() != "all":
            query = query.filter(VehicleObservation.vehicle_class == class_filter.lower())

        if min_excess_speed > 0:
            query = query.filter(Violation.excess_speed_kmph >= min_excess_speed)

        rows = query.all()
        records = []
        for viol, obs, cam in rows:
            plate_display = obs.plate_reviewed_text or obs.plate_clean_text or "UNREADABLE"
            records.append({
                "id": viol.id,
                "observation_id": viol.observation_id,
                "camera_id": cam.id,
                "location_label": cam.location_label,
                "road_segment": cam.road_segment,
                "vehicle_class": obs.vehicle_class,
                "plate_text": plate_display,
                "plate_raw_text": obs.plate_raw_text,
                "plate_confidence": round(obs.plate_confidence, 2) if obs.plate_confidence else 0.0,
                "speed_kmph": round(viol.speed_kmph, 1),
                "speed_limit_kmph": round(viol.speed_limit_kmph, 1),
                "excess_speed_kmph": round(viol.excess_speed_kmph, 1),
                "event_timestamp": round(viol.event_timestamp, 2),
                "calibration_profile_id": viol.calibration_profile_id,
                "measurement_quality": viol.measurement_quality,
                "review_status": viol.review_status,
                "reviewed_by": viol.reviewed_by or "Unassigned",
                "reviewed_at": viol.reviewed_at.strftime("%Y-%m-%d %H:%M:%S") if viol.reviewed_at else None,
                "review_notes": viol.review_notes or "",
                "evidence_path": viol.evidence_path or obs.evidence_image_path,
                "plate_crop_path": obs.plate_crop_path,
                "api_lookup_status": viol.api_lookup_status,
                "registered_owner": viol.registered_owner or "Unavailable (Requires Authorized Lookup)",
                "complaint_pdf_path": viol.complaint_pdf_path,
                "notice_status": viol.notice_status,
            })

    df = pd.DataFrame(records)
    if not df.empty and search_query:
        sq = search_query.strip().upper()
        df = df[
            df["id"].str.upper().str.contains(sq, na=False)
            | df["observation_id"].str.upper().str.contains(sq, na=False)
            | df["plate_text"].str.upper().str.contains(sq, na=False)
            | df["vehicle_class"].str.upper().str.contains(sq, na=False)
        ]

    return df


def update_violation_review(
    violation_id: str,
    new_status: str,
    reviewed_by: str,
    review_notes: Optional[str] = None,
    corrected_plate: Optional[str] = None,
) -> bool:
    """Apply officer review decision to a violation with audit logging.
    
    Args:
        violation_id: ID of the violation case (e.g. VIOL-0001).
        new_status: One of 'verified', 'rejected', 'needs_remeasurement'.
        reviewed_by: Officer username / badge identifier.
        review_notes: Officer rationale or remarks.
        corrected_plate: Optional corrected license plate text if OCR was uncertain.
    """
    init_db()
    with SessionLocal() as db:
        viol = db.query(Violation).filter(Violation.id == violation_id).first()
        if not viol:
            return False

        old_status = viol.review_status
        viol.review_status = new_status
        viol.reviewed_by = reviewed_by
        viol.reviewed_at = datetime.utcnow()
        viol.review_notes = review_notes

        # Log status change in audit log
        audit = AuditLog(
            entity_type="violation",
            entity_id=violation_id,
            action="STATUS_CHANGE",
            performed_by=reviewed_by,
            old_value=old_status,
            new_value=new_status,
            notes=review_notes,
        )
        db.add(audit)

        # Handle plate correction if supplied
        if corrected_plate and corrected_plate.strip():
            clean_plate = corrected_plate.strip().upper()
            obs = db.query(VehicleObservation).filter(VehicleObservation.id == viol.observation_id).first()
            if obs:
                old_plate = obs.plate_reviewed_text or obs.plate_clean_text
                obs.plate_reviewed_text = clean_plate
                obs.review_status = "verified"
                plate_audit = AuditLog(
                    entity_type="observation",
                    entity_id=obs.id,
                    action="PLATE_CORRECTION",
                    performed_by=reviewed_by,
                    old_value=old_plate,
                    new_value=clean_plate,
                    notes=f"Corrected during violation {violation_id} review",
                )
                db.add(plate_audit)

        db.commit()
        return True


def get_violation_audit_logs(violation_id: str) -> List[Dict[str, Any]]:
    """Retrieve audit history for a specific violation and its linked observation."""
    init_db()
    with SessionLocal() as db:
        viol = db.query(Violation).filter(Violation.id == violation_id).first()
        target_ids = [violation_id]
        if viol:
            target_ids.append(viol.observation_id)

        logs = (
            db.query(AuditLog)
            .filter(AuditLog.entity_id.in_(target_ids))
            .order_by(AuditLog.created_at.desc())
            .all()
        )
        return [l.to_dict() for l in logs]


def sync_violations_from_observations(
    speed_rule_engine: Optional[Any] = None,
) -> int:
    """Evaluate all observations against speed rules and quality gates to populate violations."""
    from trafficguard.rules.speed_rules import SpeedRuleEngine, SpeedLimitRule
    from trafficguard.speed.schema import SpeedEstimate

    if speed_rule_engine is None:
        speed_rule_engine = SpeedRuleEngine()
        # Default rule for CAM-HWY-01: car:60, bus:40, truck:40
        speed_rule_engine.register_rule(
            SpeedLimitRule(
                camera_id="CAM-HWY-01",
                location_label="Highway KM-42 North",
                default_limit_kmph=50.0,
                class_limits={"car": 60.0, "motorcycle": 50.0, "bus": 40.0, "truck": 40.0},
            )
        )

    init_db()
    created_count = 0
    with SessionLocal() as db:
        observations = db.query(VehicleObservation).all()
        for obs in observations:
            if not obs.estimated_speed_kmph:
                continue

            # Check if violation already exists for this observation
            existing = db.query(Violation).filter(Violation.observation_id == obs.id).first()
            if existing:
                continue

            duration = max(0.3, obs.last_seen_timestamp - obs.first_seen_timestamp)
            quality_status = obs.speed_quality_status or "valid"
            calib_id = obs.calibration_profile_id or ""
            calibration_valid = bool(calib_id) and quality_status == "valid"

            estimate = SpeedEstimate(
                track_id=obs.track_id,
                class_name=obs.vehicle_class,
                speed_kmph=obs.estimated_speed_kmph,
                speed_mps=obs.estimated_speed_kmph / 3.6,
                distance_m=(obs.estimated_speed_kmph / 3.6) * duration,
                duration_sec=duration,
                quality_status=quality_status,
                calibration_profile_id=calib_id,
                window_frames=max(5, int(round(duration * 10))),
            )

            is_viol, viol_data, rationale = speed_rule_engine.assess_violation(
                speed_estimate=estimate,
                camera_id=obs.camera_id,
                observation_id=obs.id,
                event_timestamp=obs.first_seen_timestamp,
                evidence_path=obs.evidence_image_path,
                calibration_valid=calibration_valid,
            )

            if is_viol and viol_data:
                viol_id = f"VIOL-{obs.id.replace('OBS-', '')}"
                new_viol = Violation(
                    id=viol_id,
                    observation_id=viol_data["observation_id"],
                    speed_kmph=viol_data["speed_kmph"],
                    speed_limit_kmph=viol_data["speed_limit_kmph"],
                    excess_speed_kmph=viol_data["excess_speed_kmph"],
                    event_timestamp=viol_data["event_timestamp"],
                    evidence_path=viol_data["evidence_path"],
                    calibration_profile_id=viol_data["calibration_profile_id"],
                    measurement_quality=viol_data["measurement_quality"],
                    review_status=viol_data["review_status"],
                    api_lookup_status=viol_data["api_lookup_status"],
                    registered_owner=viol_data["registered_owner"],
                    complaint_pdf_path=viol_data["complaint_pdf_path"],
                    notice_status=viol_data["notice_status"],
                )
                db.add(new_viol)
                created_count += 1

        db.commit()
    return created_count


def perform_registry_lookup(
    violation_id: str,
    requesting_user_id: str,
    requesting_role: str = "officer",
    adapter_mode: str = "disabled",
) -> Dict[str, Any]:
    """Execute an RBAC-checked vehicle registry lookup for a verified violation.

    Args:
        violation_id: Violation identifier (e.g., VIOL-0001).
        requesting_user_id: User/officer identifier recorded in the audit log.
        requesting_role: Role name ('officer', 'admin', 'reviewer', 'read_only').
        adapter_mode: 'disabled' (official API unconfigured) or 'synthetic' (demo only).
    """
    from trafficguard.registry import (
        OfficialDepartmentRegistryAdapter,
        RegistryLookupRequest,
        RegistryService,
        SyntheticMockRegistryAdapter,
    )

    init_db()
    adapter = (
        SyntheticMockRegistryAdapter()
        if (adapter_mode or "").strip().lower() == "synthetic"
        else OfficialDepartmentRegistryAdapter()
    )
    service = RegistryService(adapter=adapter)

    with SessionLocal() as db:
        viol = db.query(Violation).filter(Violation.id == violation_id).first()
        if not viol:
            return {"status": "failed", "detail": f"Violation {violation_id} not found."}

        obs = db.query(VehicleObservation).filter(VehicleObservation.id == viol.observation_id).first()
        plate = (obs.plate_reviewed_text or obs.plate_clean_text or "UNREADABLE") if obs else "UNREADABLE"

        request = RegistryLookupRequest(
            violation_id=violation_id,
            plate_number=plate,
            requesting_user_id=requesting_user_id,
            requesting_role=requesting_role,
            violation_review_status=viol.review_status,
        )
        result = service.execute_lookup(request)

        lookup_row = VehicleRegistryLookup(
            violation_id=violation_id,
            plate_submitted=result.plate_submitted,
            requesting_user_id=requesting_user_id,
            provider_name=result.provider_name,
            provider_reference=result.provider_reference,
            request_timestamp=result.request_timestamp.replace(tzinfo=None),
            response_timestamp=result.response_timestamp.replace(tzinfo=None),
            response_status=result.response_status,
            registered_owner_name=result.registered_owner_name,
            permitted_vehicle_fields=json.dumps(result.permitted_vehicle_fields),
            access_audit_reference=result.access_audit_reference,
            is_simulation=result.is_simulation,
        )
        db.add(lookup_row)

        old_lookup_status = viol.api_lookup_status
        if result.succeeded:
            viol.api_lookup_status = "successful"
            viol.registered_owner = result.registered_owner_name
        elif result.response_status == "unavailable":
            viol.api_lookup_status = "unavailable"
        elif result.response_status == "failed":
            viol.api_lookup_status = "failed"

        db.add(
            AuditLog(
                entity_type="violation",
                entity_id=violation_id,
                action="REGISTRY_LOOKUP",
                performed_by=f"{requesting_user_id} ({requesting_role})",
                old_value=old_lookup_status,
                new_value=result.response_status,
                notes=(
                    f"provider={result.provider_name}, sim={result.is_simulation}, "
                    f"ref={result.access_audit_reference}"
                    + (f", detail={result.error_detail}" if result.error_detail else "")
                ),
            )
        )
        db.commit()

        return {
            "status": result.response_status,
            "provider_name": result.provider_name,
            "provider_reference": result.provider_reference,
            "registered_owner_name": result.registered_owner_name,
            "access_audit_reference": result.access_audit_reference,
            "is_simulation": result.is_simulation,
            "detail": result.error_detail or "Lookup completed.",
        }


def get_violation_registry_lookups(violation_id: str) -> List[Dict[str, Any]]:
    """Retrieve all registry lookup audit records for a violation."""
    init_db()
    with SessionLocal() as db:
        rows = (
            db.query(VehicleRegistryLookup)
            .filter(VehicleRegistryLookup.violation_id == violation_id)
            .order_by(VehicleRegistryLookup.request_timestamp.desc())
            .all()
        )
        return [r.to_dict() for r in rows]


def generate_violation_complaint_draft(
    violation_id: str,
    generated_by: str,
    requesting_role: str = "officer",
    output_dir: str = "storage/reports",
) -> Dict[str, Any]:
    """Generate a ReportLab complaint PDF draft for a verified violation."""
    from trafficguard.registry.schema import ALLOWED_REGISTRY_ROLES
    from trafficguard.reports import ComplaintReportContext, generate_complaint_pdf_draft

    init_db()
    if (requesting_role or "").strip().lower() not in ALLOWED_REGISTRY_ROLES:
        return {
            "status": "denied",
            "detail": f"Role '{requesting_role}' is not authorized to generate complaint drafts.",
        }

    with SessionLocal() as db:
        viol = db.query(Violation).filter(Violation.id == violation_id).first()
        if not viol:
            return {"status": "failed", "detail": f"Violation {violation_id} not found."}

        if viol.review_status != "verified":
            return {
                "status": "denied",
                "detail": f"Violation must be 'verified' before generating a complaint draft (status: {viol.review_status}).",
            }

        obs = db.query(VehicleObservation).filter(VehicleObservation.id == viol.observation_id).first()
        cam = db.query(Camera).filter(Camera.id == obs.camera_id).first() if obs else None
        vid = db.query(Video).filter(Video.id == obs.video_id).first() if obs else None
        latest_lookup = (
            db.query(VehicleRegistryLookup)
            .filter(
                VehicleRegistryLookup.violation_id == violation_id,
                VehicleRegistryLookup.response_status == "successful",
            )
            .order_by(VehicleRegistryLookup.request_timestamp.desc())
            .first()
        )

        plate_text = (obs.plate_reviewed_text or obs.plate_clean_text or "UNREADABLE") if obs else "UNREADABLE"
        ctx = ComplaintReportContext(
            violation_id=viol.id,
            observation_id=viol.observation_id,
            camera_id=cam.id if cam else "UNKNOWN",
            location_label=cam.location_label if cam else "Unknown Location",
            road_segment=cam.road_segment if cam else "Unknown Segment",
            event_timestamp_sec=viol.event_timestamp,
            vehicle_class=obs.vehicle_class if obs else "unknown",
            plate_text=plate_text,
            plate_raw_text=obs.plate_raw_text if obs else None,
            plate_confidence=float(obs.plate_confidence or 0.0) if obs else 0.0,
            observation_review_status=obs.review_status if obs else "unreviewed",
            speed_kmph=viol.speed_kmph,
            speed_limit_kmph=viol.speed_limit_kmph,
            excess_speed_kmph=viol.excess_speed_kmph,
            calibration_profile_id=viol.calibration_profile_id,
            measurement_quality=viol.measurement_quality,
            violation_review_status=viol.review_status,
            reviewed_by=viol.reviewed_by,
            reviewed_at=viol.reviewed_at.strftime("%Y-%m-%d %H:%M:%S") if viol.reviewed_at else None,
            review_notes=viol.review_notes,
            video_filename=vid.filename if vid else "unknown_video",
            video_file_hash=vid.file_hash if vid else "unavailable",
            evidence_image_path=viol.evidence_path or (obs.evidence_image_path if obs else None),
            plate_crop_path=obs.plate_crop_path if obs else None,
            api_lookup_status=viol.api_lookup_status or "not_requested",
            registered_owner_name=viol.registered_owner,
            registry_provider_name=latest_lookup.provider_name if latest_lookup else None,
            registry_provider_reference=latest_lookup.provider_reference if latest_lookup else None,
            registry_lookup_timestamp=(
                latest_lookup.response_timestamp.strftime("%Y-%m-%d %H:%M:%S")
                if latest_lookup and latest_lookup.response_timestamp
                else None
            ),
            registry_is_simulation=bool(latest_lookup.is_simulation) if latest_lookup else False,
            notice_status=viol.notice_status or "draft",
            generated_by=generated_by,
        )

        pdf_filename = f"complaint_{viol.id.lower()}.pdf"
        output_path = str(Path(output_dir) / pdf_filename)
        generated_path = generate_complaint_pdf_draft(ctx, output_path=output_path)

        viol.complaint_pdf_path = generated_path
        db.add(
            AuditLog(
                entity_type="violation",
                entity_id=violation_id,
                action="PDF_DRAFT_GENERATED",
                performed_by=f"{generated_by} ({requesting_role})",
                old_value=None,
                new_value=generated_path,
                notes=f"Notice status: {viol.notice_status}",
            )
        )
        db.commit()
        return {"status": "ok", "pdf_path": generated_path}


def approve_violation_notice_draft(
    violation_id: str,
    approved_by: str,
    requesting_role: str = "officer",
) -> Dict[str, Any]:
    """Approve a generated complaint draft for official dispatch (does not auto-issue)."""
    from trafficguard.registry.schema import ALLOWED_REGISTRY_ROLES

    init_db()
    if (requesting_role or "").strip().lower() not in ALLOWED_REGISTRY_ROLES:
        return {
            "status": "denied",
            "detail": f"Role '{requesting_role}' is not authorized to approve complaint drafts.",
        }

    with SessionLocal() as db:
        viol = db.query(Violation).filter(Violation.id == violation_id).first()
        if not viol:
            return {"status": "failed", "detail": f"Violation {violation_id} not found."}
        if viol.review_status != "verified" or not viol.complaint_pdf_path:
            return {
                "status": "denied",
                "detail": "Violation must be verified and have a generated complaint PDF draft before approval.",
            }

        old_notice = viol.notice_status
        viol.notice_status = "approved"
        db.add(
            AuditLog(
                entity_type="notice",
                entity_id=violation_id,
                action="NOTICE_DRAFT_APPROVED",
                performed_by=f"{approved_by} ({requesting_role})",
                old_value=old_notice,
                new_value="approved",
                notes="Draft approved by officer; ready for official department dispatch.",
            )
        )
        db.commit()
        return {"status": "ok", "notice_status": "approved"}


def load_issuable_violations_dataframe() -> pd.DataFrame:
    """Return verified, draft-approved violations that do not yet have an issued notice."""
    init_db()
    with SessionLocal() as db:
        issued_viol_ids = {row[0] for row in db.query(Notice.violation_id).all()}
        rows = (
            db.query(Violation, VehicleObservation)
            .join(VehicleObservation, Violation.observation_id == VehicleObservation.id)
            .filter(
                Violation.review_status == "verified",
                Violation.notice_status == "approved",
            )
            .all()
        )
        records = []
        for viol, obs in rows:
            if viol.id in issued_viol_ids:
                continue
            plate = obs.plate_reviewed_text or obs.plate_clean_text or "UNREADABLE"
            records.append(
                {
                    "violation_id": viol.id,
                    "vehicle_class": obs.vehicle_class,
                    "plate_text": plate,
                    "speed_kmph": round(viol.speed_kmph, 1),
                    "excess_speed_kmph": round(viol.excess_speed_kmph, 1),
                    "complaint_pdf_path": viol.complaint_pdf_path,
                }
            )
        return pd.DataFrame(records)


def issue_official_notice(
    violation_id: str,
    official_notice_number: str,
    amount: float,
    issued_by: str,
    requesting_role: str = "officer",
    due_days: int = 30,
    currency: str = "INR",
) -> Dict[str, Any]:
    """Issue an official fine notice for an officer-approved violation draft."""
    from trafficguard.payments import ALLOWED_PAYMENT_ROLES

    init_db()
    if (requesting_role or "").strip().lower() not in ALLOWED_PAYMENT_ROLES:
        return {
            "status": "denied",
            "detail": f"Role '{requesting_role}' is not authorized to issue official notices.",
        }

    notice_num = (official_notice_number or "").strip().upper()
    if not notice_num:
        return {"status": "invalid", "detail": "Official notice number is required."}
    if amount <= 0:
        return {"status": "invalid", "detail": "Notice fine amount must be greater than zero."}

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    due = now + timedelta(days=max(1, int(due_days)))

    with SessionLocal() as db:
        viol = db.query(Violation).filter(Violation.id == violation_id).first()
        if not viol:
            return {"status": "failed", "detail": f"Violation {violation_id} not found."}
        if viol.review_status != "verified" or viol.notice_status != "approved":
            return {
                "status": "denied",
                "detail": "Violation must be verified and have an approved notice draft before issuance.",
            }

        existing = db.query(Notice).filter(Notice.violation_id == violation_id).first()
        if existing:
            return {"status": "exists", "notice_id": existing.id, "detail": "Notice already issued for this violation."}

        dup_num = db.query(Notice).filter(Notice.official_notice_number == notice_num).first()
        if dup_num:
            return {"status": "invalid", "detail": f"Official notice number '{notice_num}' already exists."}

        notice_id = f"NTC-{viol.id.replace('VIOL-', '')}"
        notice = Notice(
            id=notice_id,
            violation_id=violation_id,
            official_notice_number=notice_num,
            notice_type="overspeeding_notice",
            amount=round(float(amount), 2),
            currency=currency.upper(),
            issued_at=now,
            due_at=due,
            notice_status="issued",
            pdf_path=viol.complaint_pdf_path,
            approved_by=issued_by,
        )
        db.add(notice)
        viol.notice_status = "issued"

        db.add(
            AuditLog(
                entity_type="notice",
                entity_id=notice_id,
                action="NOTICE_ISSUED",
                performed_by=f"{issued_by} ({requesting_role})",
                old_value="approved",
                new_value=f"issued ({notice_num}, {currency} {amount:.2f})",
                notes=f"Linked to {violation_id}; due {due.strftime('%Y-%m-%d')}",
            )
        )
        db.commit()
        return {"status": "ok", "notice_id": notice_id, "official_notice_number": notice_num}


def _derive_notice_payment_state(
    notice: Notice,
    payments: List[Payment],
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Compute authoritative vs unverified payment metrics and display status for a notice."""
    from trafficguard.payments import compute_authoritative_balance

    current_time = now or datetime.now(timezone.utc).replace(tzinfo=None)
    records = [{"amount": p.amount, "payment_status": p.payment_status, "is_authoritative": p.is_authoritative} for p in payments]
    confirmed_paid, outstanding = compute_authoritative_balance(notice.amount, records)
    unverified_pending = any(p.payment_status == "manually_recorded_unverified" for p in payments)
    unverified_amount = round(
        sum(p.amount for p in payments if p.payment_status == "manually_recorded_unverified"),
        2,
    )

    last_auth_payment = next(
        (p for p in sorted(payments, key=lambda x: x.created_at or current_time, reverse=True) if p.is_authoritative),
        None,
    )
    last_any_payment = (
        sorted(payments, key=lambda x: x.created_at or current_time, reverse=True)[0]
        if payments
        else None
    )

    if notice.notice_status == "cancelled":
        display_status = "cancelled"
        outstanding = 0.0
    elif notice.notice_status == "disputed":
        display_status = "disputed"
    elif confirmed_paid >= round(notice.amount, 2) and notice.amount > 0:
        display_status = "paid"
    elif unverified_pending and confirmed_paid == 0.0:
        display_status = "manually_recorded_unverified"
    elif confirmed_paid > 0:
        display_status = "partially_paid"
    elif notice.due_at and current_time > notice.due_at:
        display_status = "overdue"
    else:
        display_status = "pending"

    return {
        "confirmed_paid": confirmed_paid,
        "outstanding_balance": outstanding,
        "unverified_amount": unverified_amount,
        "has_unverified_manual": unverified_pending,
        "payment_status": display_status,
        "payment_reference": last_any_payment.payment_reference if last_any_payment else None,
        "reconciliation_source": last_any_payment.reconciliation_source if last_any_payment else "none",
        "last_checked": (
            last_auth_payment.reconciled_at.strftime("%Y-%m-%d %H:%M:%S")
            if last_auth_payment and last_auth_payment.reconciled_at
            else None
        ),
        "updated_by": last_any_payment.recorded_by if last_any_payment else notice.approved_by,
    }


def reconcile_notice_payment(
    notice_id: str,
    submitted_amount: float,
    requested_status: str,
    reconciliation_source: str,
    payment_reference: Optional[str],
    actor_id: str,
    actor_role: str = "officer",
    payment_provider: str = "DEPARTMENT_TREASURY",
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    """Reconcile a fine payment or administrative notice status via authoritative rules."""
    from trafficguard.payments import (
        PaymentReconciliationRequest,
        PaymentReconciliationService,
        compute_authoritative_balance,
    )

    init_db()
    service = PaymentReconciliationService()

    with SessionLocal() as db:
        notice = db.query(Notice).filter(Notice.id == notice_id).first()
        if not notice:
            return {"status": "failed", "detail": f"Notice {notice_id} not found."}

        existing_payments = db.query(Payment).filter(Payment.notice_id == notice_id).all()
        already_paid, _ = compute_authoritative_balance(
            notice.amount,
            [{"amount": p.amount, "payment_status": p.payment_status, "is_authoritative": p.is_authoritative} for p in existing_payments],
        )

        req = PaymentReconciliationRequest(
            notice_id=notice_id,
            notice_amount=notice.amount,
            already_confirmed_paid=already_paid,
            submitted_amount=float(submitted_amount),
            requested_status=requested_status,
            reconciliation_source=reconciliation_source,
            payment_reference=payment_reference,
            payment_provider=payment_provider,
            actor_id=actor_id,
            actor_role=actor_role,
            notes=notes,
        )
        res = service.reconcile(req)
        if not res.accepted:
            return {"status": res.resulting_payment_status, "detail": res.detail}

        now = res.reconciled_at.replace(tzinfo=None)
        pay_count = db.query(Payment).count() + 1
        pay_id = f"PAY-{notice_id.replace('NTC-', '')}-{pay_count:03d}"

        recorded_amount = (
            res.confirmed_amount_delta
            if res.is_authoritative
            else round(float(submitted_amount), 2)
        )
        payment = Payment(
            id=pay_id,
            notice_id=notice_id,
            amount=recorded_amount,
            payment_status=res.resulting_payment_status,
            payment_reference=(payment_reference or "").strip() or None,
            payment_provider=payment_provider,
            paid_at=now if res.resulting_payment_status in {"paid", "partially_paid"} else None,
            reconciled_at=now if res.is_authoritative else None,
            reconciliation_source=reconciliation_source,
            is_authoritative=res.is_authoritative,
            recorded_by=actor_id,
            notes=notes,
        )
        db.add(payment)

        if res.resulting_notice_status:
            notice.notice_status = res.resulting_notice_status
            viol = db.query(Violation).filter(Violation.id == notice.violation_id).first()
            if viol:
                viol.notice_status = res.resulting_notice_status

        db.add(
            AuditLog(
                entity_type="notice",
                entity_id=notice_id,
                action="PAYMENT_RECONCILED" if res.is_authoritative else "MANUAL_PAYMENT_RECORDED",
                performed_by=f"{actor_id} ({actor_role})",
                old_value=f"confirmed_paid={already_paid:.2f}",
                new_value=f"status={res.resulting_payment_status}, amount={recorded_amount:.2f}, auth={res.is_authoritative}",
                notes=res.detail,
            )
        )
        db.commit()
        return {
            "status": "ok",
            "payment_id": pay_id,
            "payment_status": res.resulting_payment_status,
            "is_authoritative": res.is_authoritative,
            "detail": res.detail,
        }


def load_fines_ledger_dataframe(
    search_query: Optional[str] = None,
    status_filter: Optional[str] = None,
) -> pd.DataFrame:
    """Load the joined Dashboard 3 fines & payment tracking ledger."""
    init_db()
    with SessionLocal() as db:
        notices = db.query(Notice).order_by(Notice.issued_at.desc()).all()
        records = []
        for notice in notices:
            viol = db.query(Violation).filter(Violation.id == notice.violation_id).first()
            obs = (
                db.query(VehicleObservation).filter(VehicleObservation.id == viol.observation_id).first()
                if viol
                else None
            )
            payments = db.query(Payment).filter(Payment.notice_id == notice.id).all()
            state = _derive_notice_payment_state(notice, payments)
            plate = (obs.plate_reviewed_text or obs.plate_clean_text or "UNREADABLE") if obs else "UNREADABLE"

            records.append(
                {
                    "id": notice.id,
                    "violation_id": notice.violation_id,
                    "official_notice_number": notice.official_notice_number,
                    "plate_text": plate,
                    "vehicle_class": obs.vehicle_class if obs else "unknown",
                    "currency": notice.currency,
                    "amount": round(notice.amount, 2),
                    "confirmed_paid": state["confirmed_paid"],
                    "outstanding_balance": state["outstanding_balance"],
                    "unverified_amount": state["unverified_amount"],
                    "payment_status": state["payment_status"],
                    "notice_status": notice.notice_status,
                    "issue_date": notice.issued_at.strftime("%Y-%m-%d"),
                    "due_date": notice.due_at.strftime("%Y-%m-%d"),
                    "payment_reference": state["payment_reference"] or "N/A",
                    "reconciliation_source": state["reconciliation_source"],
                    "last_checked": state["last_checked"] or "Pending",
                    "updated_by": state["updated_by"],
                }
            )

    df = pd.DataFrame(records)
    if df.empty:
        return df

    if status_filter and status_filter.lower() != "all":
        df = df[df["payment_status"] == status_filter.lower()]

    if search_query:
        sq = search_query.strip().upper()
        df = df[
            df["id"].str.upper().str.contains(sq, na=False)
            | df["violation_id"].str.upper().str.contains(sq, na=False)
            | df["official_notice_number"].str.upper().str.contains(sq, na=False)
            | df["plate_text"].str.upper().str.contains(sq, na=False)
        ]

    return df


def compute_fines_summary() -> Dict[str, Any]:
    """Compute authoritative Dashboard 3 aggregate metrics."""
    df = load_fines_ledger_dataframe()
    if df.empty:
        return {
            "total_notices": 0,
            "paid_notices": 0,
            "pending_notices": 0,
            "overdue_notices": 0,
            "disputed_cancelled_notices": 0,
            "unverified_manual_notices": 0,
            "total_issued_amount": 0.0,
            "total_confirmed_received": 0.0,
            "outstanding_balance": 0.0,
        }

    non_cancelled = df[df["payment_status"] != "cancelled"]
    return {
        "total_notices": int(len(df)),
        "paid_notices": int((df["payment_status"] == "paid").sum()),
        "pending_notices": int(df["payment_status"].isin(["pending", "partially_paid"]).sum()),
        "overdue_notices": int((df["payment_status"] == "overdue").sum()),
        "disputed_cancelled_notices": int(df["payment_status"].isin(["disputed", "cancelled"]).sum()),
        "unverified_manual_notices": int((df["payment_status"] == "manually_recorded_unverified").sum()),
        "total_issued_amount": round(float(non_cancelled["amount"].sum()), 2),
        "total_confirmed_received": round(float(df["confirmed_paid"].sum()), 2),
        "outstanding_balance": round(float(non_cancelled["outstanding_balance"].sum()), 2),
    }


def get_notice_payments(notice_id: str) -> List[Dict[str, Any]]:
    """Return payment and reconciliation records for a notice."""
    init_db()
    with SessionLocal() as db:
        rows = (
            db.query(Payment)
            .filter(Payment.notice_id == notice_id)
            .order_by(Payment.created_at.desc())
            .all()
        )
        return [r.to_dict() for r in rows]


def get_observation_by_id(observation_id: str) -> Optional[Dict[str, Any]]:
    """Return a single vehicle observation record by exact ID."""
    init_db()
    with SessionLocal() as db:
        obs = db.query(VehicleObservation).filter(VehicleObservation.id == observation_id).first()
        return obs.to_dict() if obs else None


def get_violation_by_id(violation_id: str) -> Optional[Dict[str, Any]]:
    """Return a single violation case by exact ID, including observation and camera context."""
    init_db()
    with SessionLocal() as db:
        row = (
            db.query(Violation, VehicleObservation, Camera)
            .join(VehicleObservation, Violation.observation_id == VehicleObservation.id)
            .join(Camera, VehicleObservation.camera_id == Camera.id)
            .filter(Violation.id == violation_id)
            .first()
        )
        if not row:
            return None
        viol, obs, cam = row
        payload = viol.to_dict()
        payload.update(
            {
                "camera_id": cam.id,
                "location_label": cam.location_label,
                "road_segment": cam.road_segment,
                "vehicle_class": obs.vehicle_class,
                "plate_text": obs.plate_reviewed_text or obs.plate_clean_text or "UNREADABLE",
                "plate_raw_text": obs.plate_raw_text,
                "plate_confidence": round(obs.plate_confidence, 2) if obs.plate_confidence else 0.0,
                "plate_crop_path": obs.plate_crop_path,
            }
        )
        return payload

