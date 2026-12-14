"""Database connection and ingestion utilities using SQLAlchemy."""

import os
import sys
import json
from pathlib import Path
from typing import Generator, List, Dict, Any, Optional
from datetime import datetime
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

