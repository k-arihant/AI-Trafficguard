"""Data models for speed estimation and violation detection."""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional


@dataclass
class SpeedEstimate:
    """Estimated physical speed result for a vehicle track."""
    track_id: int
    class_name: str
    speed_kmph: float
    speed_mps: float
    distance_m: float
    duration_sec: float
    quality_status: str = "valid"  # 'valid', 'needs_review', 'speed_unavailable', 'implausible_outlier'
    quality_notes: Optional[str] = None
    calibration_profile_id: str = "CALIB-CAM-01-V1"
    window_frames: int = 0

    @property
    def is_valid(self) -> bool:
        """True if the measurement meets all quality criteria."""
        return self.quality_status == "valid"

    def is_overspeeding(self, speed_limit_kmph: float) -> bool:
        """Evaluate if the vehicle exceeds the legal speed limit."""
        if not self.is_valid:
            return False
        return self.speed_kmph > speed_limit_kmph

    def excess_speed_kmph(self, speed_limit_kmph: float) -> float:
        """Calculate speed excess above the limit."""
        if not self.is_valid:
            return 0.0
        return max(0.0, self.speed_kmph - speed_limit_kmph)

    def to_dict(self) -> Dict[str, Any]:
        """Convert speed estimate to serializable dictionary."""
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "speed_kmph": round(self.speed_kmph, 2),
            "speed_mps": round(self.speed_mps, 2),
            "distance_m": round(self.distance_m, 2),
            "duration_sec": round(self.duration_sec, 3),
            "quality_status": self.quality_status,
            "quality_notes": self.quality_notes,
            "calibration_profile_id": self.calibration_profile_id,
            "window_frames": self.window_frames,
        }

    def to_violation_record(
        self,
        observation_id: str,
        speed_limit_kmph: float,
        event_timestamp: float,
        evidence_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Format as a Dashboard 2 violations database record."""
        return {
            "observation_id": observation_id,
            "speed_kmph": round(self.speed_kmph, 2),
            "speed_limit_kmph": round(speed_limit_kmph, 1),
            "excess_speed_kmph": round(self.excess_speed_kmph(speed_limit_kmph), 2),
            "event_timestamp": round(event_timestamp, 3),
            "evidence_path": evidence_path,
            "calibration_profile_id": self.calibration_profile_id,
            "measurement_quality": self.quality_status,
            "review_status": "pending_review",
            "reviewed_by": None,
            "reviewed_at": None,
            "review_notes": None,
        }
