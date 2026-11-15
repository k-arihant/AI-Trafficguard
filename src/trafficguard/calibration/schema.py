"""Data models and schemas for camera calibration profiles."""

from dataclasses import dataclass, field, asdict
from typing import List, Tuple, Dict, Any, Optional
from pathlib import Path
import json


@dataclass
class CalibrationProfile:
    """Camera calibration profile container conforming to AI TrafficGuard database schema."""
    profile_id: str
    camera_id: str
    version: str = "v1.0"
    method: str = "homography_4point"
    # Corresponding image plane pixel coordinates [(u1, v1), (u2, v2), (u3, v3), (u4, v4)]
    image_points: List[Tuple[float, float]] = field(default_factory=list)
    # Metric ground plane coordinates in meters [(X1, Y1), (X2, Y2), (X3, Y3), (X4, Y4)]
    road_plane_points: List[Tuple[float, float]] = field(default_factory=list)
    road_width_m: float = 7.5       # Typical two-lane road width (e.g. 2 x 3.75m)
    road_length_m: float = 30.0     # Calibrated longitudinal distance in meters
    description: Optional[str] = "Fixed roadside camera homography profile"
    validation_status: str = "validated"

    def to_dict(self) -> Dict[str, Any]:
        """Convert profile to serializable dictionary."""
        return {
            "profile_id": self.profile_id,
            "camera_id": self.camera_id,
            "version": self.version,
            "method": self.method,
            "image_points": [[round(x, 2), round(y, 2)] for x, y in self.image_points],
            "road_plane_points": [[round(x, 2), round(y, 2)] for x, y in self.road_plane_points],
            "road_width_m": self.road_width_m,
            "road_length_m": self.road_length_m,
            "description": self.description,
            "validation_status": self.validation_status,
        }

    def save_json(self, file_path: str):
        """Save calibration profile to a JSON file."""
        p = Path(file_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, file_path: str) -> "CalibrationProfile":
        """Load calibration profile from a JSON file."""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            profile_id=data["profile_id"],
            camera_id=data["camera_id"],
            version=data.get("version", "v1.0"),
            method=data.get("method", "homography_4point"),
            image_points=[(pt[0], pt[1]) for pt in data["image_points"]],
            road_plane_points=[(pt[0], pt[1]) for pt in data["road_plane_points"]],
            road_width_m=data.get("road_width_m", 7.5),
            road_length_m=data.get("road_length_m", 30.0),
            description=data.get("description"),
            validation_status=data.get("validation_status", "validated"),
        )
