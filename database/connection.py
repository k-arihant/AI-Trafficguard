"""Database connection and ingestion utilities using SQLAlchemy."""

import os
import json
from pathlib import Path
from typing import Generator, List, Dict, Any, Optional
from datetime import datetime
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from .models import Base, Camera, Video, VehicleObservation, Violation

DB_PATH = Path(__file__).resolve().parent / "trafficguard.db"
DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Create all database tables if they do not exist."""
    Base.metadata.create_all(bind=engine)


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
) -> bool:
    """Allow human reviewer to verify/correct a license plate reading with audit trail."""
    init_db()
    with SessionLocal() as db:
        obs = db.query(VehicleObservation).filter(VehicleObservation.id == observation_id).first()
        if not obs:
            return False

        obs.plate_reviewed_text = reviewed_plate.strip().upper()
        obs.review_status = new_status
        db.commit()
        return True
