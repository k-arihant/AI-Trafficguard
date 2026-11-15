"""Data schemas and trajectory models for multi-object vehicle tracking."""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional
import math


@dataclass
class TrackPoint:
    """Single point in time along a tracked vehicle's trajectory."""
    frame_idx: int
    timestamp_sec: float
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float
    contact_point: Tuple[float, float]      # (cx, y2) road contact point

    @property
    def int_bbox(self) -> Tuple[int, int, int, int]:
        return (
            int(round(self.bbox[0])),
            int(round(self.bbox[1])),
            int(round(self.bbox[2])),
            int(round(self.bbox[3])),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_idx": self.frame_idx,
            "timestamp_sec": round(self.timestamp_sec, 3),
            "bbox": [round(v, 2) for v in self.bbox],
            "confidence": round(self.confidence, 4),
            "contact_point": [round(c, 2) for c in self.contact_point],
        }


@dataclass
class TrackedVehicle:
    """Persistent tracking state and history for an individual vehicle."""
    track_id: int
    class_name: str
    class_id: int
    first_seen_sec: float
    last_seen_sec: float
    history: List[TrackPoint] = field(default_factory=list)
    camera_id: str = "CAM-01"

    @property
    def frames_count(self) -> int:
        """Total frames in which this vehicle was observed."""
        return len(self.history)

    @property
    def duration_sec(self) -> float:
        """Total time duration this vehicle was visible."""
        return max(0.0, self.last_seen_sec - self.first_seen_sec)

    @property
    def current_point(self) -> Optional[TrackPoint]:
        """Most recent observation point."""
        return self.history[-1] if self.history else None

    @property
    def current_bbox(self) -> Optional[Tuple[float, float, float, float]]:
        return self.current_point.bbox if self.current_point else None

    @property
    def current_contact_point(self) -> Optional[Tuple[float, float]]:
        return self.current_point.contact_point if self.current_point else None

    @property
    def trajectory_points(self) -> List[Tuple[float, float]]:
        """List of (cx, y2) contact coordinates over time."""
        return [pt.contact_point for pt in self.history]

    @property
    def mean_confidence(self) -> float:
        """Average detection confidence across visible frames."""
        if not self.history:
            return 0.0
        return sum(pt.confidence for pt in self.history) / len(self.history)

    def is_stable(self, min_frames: int = 5) -> bool:
        """Check if track passes the stability quality gate (rejecting false blips)."""
        return self.frames_count >= min_frames

    def displacement_pixels(self) -> float:
        """Euclidean distance in pixels between first and last observed road points."""
        if len(self.history) < 2:
            return 0.0
        p0 = self.history[0].contact_point
        p1 = self.history[-1].contact_point
        return math.hypot(p1[0] - p0[0], p1[1] - p0[1])

    def to_dict(self) -> Dict[str, Any]:
        """Convert complete vehicle track history to dictionary."""
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "class_id": self.class_id,
            "camera_id": self.camera_id,
            "first_seen_sec": round(self.first_seen_sec, 3),
            "last_seen_sec": round(self.last_seen_sec, 3),
            "duration_sec": round(self.duration_sec, 3),
            "frames_count": self.frames_count,
            "mean_confidence": round(self.mean_confidence, 4),
            "is_stable": self.is_stable(),
            "displacement_px": round(self.displacement_pixels(), 2),
            "history_points": len(self.history),
        }

    def to_observation_record(self, video_id: str) -> Dict[str, Any]:
        """Format as a Dashboard 1 vehicle_observations database row."""
        return {
            "video_id": video_id,
            "camera_id": self.camera_id,
            "track_id": self.track_id,
            "vehicle_class": self.class_name,
            "first_seen_timestamp": round(self.first_seen_sec, 3),
            "last_seen_timestamp": round(self.last_seen_sec, 3),
            "plate_raw_text": None,  # Populated in Phase 5
            "plate_confidence": None,
            "estimated_speed_kmph": None,  # Populated in Phase 4
            "review_status": "unreviewed",
            "processing_status": "processed",
        }


@dataclass
class FrameTracks:
    """Tracks observed in a specific video frame."""
    frame_idx: int
    timestamp_sec: float
    active_tracks: List[TrackedVehicle] = field(default_factory=list)

    @property
    def total_active(self) -> int:
        return len(self.active_tracks)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_idx": self.frame_idx,
            "timestamp_sec": round(self.timestamp_sec, 3),
            "total_active": self.total_active,
            "tracks": [t.to_dict() for t in self.active_tracks],
        }
