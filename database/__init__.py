"""Database module for AI TrafficGuard."""

from .models import Base, Camera, Video, VehicleObservation, Violation, AuditLog
from .connection import (
    DB_PATH,
    init_db,
    get_db,
    seed_camera,
    sync_pipeline_results_to_db,
    load_observations_dataframe,
    update_observation_review,
    load_violations_dataframe,
    update_violation_review,
    get_violation_audit_logs,
    sync_violations_from_observations,
)

__all__ = [
    "Base",
    "Camera",
    "Video",
    "VehicleObservation",
    "Violation",
    "AuditLog",
    "init_db",
    "get_db",
    "seed_camera",
    "sync_pipeline_results_to_db",
    "load_observations_dataframe",
    "update_observation_review",
    "load_violations_dataframe",
    "update_violation_review",
    "get_violation_audit_logs",
    "sync_violations_from_observations",
]
