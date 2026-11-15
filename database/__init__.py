"""Database module for AI TrafficGuard."""

from .models import Base, Camera, Video, VehicleObservation, Violation
from .connection import (
    init_db,
    get_db,
    seed_camera,
    sync_pipeline_results_to_db,
    load_observations_dataframe,
    update_observation_review,
)

__all__ = [
    "Base",
    "Camera",
    "Video",
    "VehicleObservation",
    "Violation",
    "init_db",
    "get_db",
    "seed_camera",
    "sync_pipeline_results_to_db",
    "load_observations_dataframe",
    "update_observation_review",
]
