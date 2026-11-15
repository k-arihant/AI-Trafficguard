"""Multi-object vehicle tracking module."""

from .schema import TrackPoint, TrackedVehicle, FrameTracks
from .tracker import VehicleTracker, get_track_color

__all__ = [
    "TrackPoint",
    "TrackedVehicle",
    "FrameTracks",
    "VehicleTracker",
    "get_track_color",
]
