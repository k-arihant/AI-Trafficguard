"""Data models and schemas for license plate detection and OCR."""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple
import re


# Standard Indian license plate regex pattern (e.g. DL01AB1234, MH12CD5678, HR26DQ5551)
INDIAN_PLATE_PATTERN = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$")

# General alphanumeric license plate pattern (4 to 12 alphanumeric characters)
GENERAL_PLATE_PATTERN = re.compile(r"^[A-Z0-9]{4,12}$")


def validate_plate_format(plate_text: str) -> bool:
    """Validate if normalized plate text matches standard road registration patterns.
    
    Acts as a validation hint per Section 7.4 of the project guide.
    """
    clean = re.sub(r"[^A-Z0-9]", "", plate_text.upper())
    return bool(INDIAN_PLATE_PATTERN.match(clean) or GENERAL_PLATE_PATTERN.match(clean))


@dataclass
class PlateReading:
    """OCR reading record for a detected vehicle license plate."""
    raw_text: str
    clean_text: str
    confidence: float
    plate_bbox: Optional[Tuple[int, int, int, int]] = None  # (x1, y1, x2, y2) within vehicle or frame
    is_valid_format: bool = False
    review_status: str = "unreviewed"  # 'unreviewed', 'verified', 'uncertain', 'rejected'
    reviewed_text: Optional[str] = None
    plate_crop_path: Optional[str] = None

    def __post_init__(self):
        if not self.clean_text:
            self.clean_text = re.sub(r"[^A-Z0-9]", "", self.raw_text.upper())
        self.is_valid_format = validate_plate_format(self.clean_text)

        # Automatic review status hint based on confidence and format
        if self.confidence < 0.50 or not self.is_valid_format:
            self.review_status = "uncertain"

    @property
    def display_text(self) -> str:
        """Return reviewed text if available, otherwise clean OCR candidate."""
        return self.reviewed_text if self.reviewed_text else self.clean_text

    def to_dict(self) -> Dict[str, Any]:
        """Convert plate reading to JSON-serializable dictionary."""
        return {
            "raw_text": self.raw_text,
            "clean_text": self.clean_text,
            "display_text": self.display_text,
            "confidence": round(self.confidence, 4),
            "plate_bbox": list(self.plate_bbox) if self.plate_bbox else None,
            "is_valid_format": self.is_valid_format,
            "review_status": self.review_status,
            "reviewed_text": self.reviewed_text,
            "plate_crop_path": self.plate_crop_path,
        }


@dataclass
class VehiclePlateObservation:
    """Associates a tracked vehicle observation with its plate reading and evidence crops."""
    track_id: int
    video_id: str
    camera_id: str
    vehicle_class: str
    timestamp_sec: float
    plate_reading: Optional[PlateReading] = None
    evidence_crop_path: Optional[str] = None

    def to_observation_record(self) -> Dict[str, Any]:
        """Converts to a record conforming to Dashboard 1 vehicle_observations table."""
        reading = self.plate_reading
        return {
            "track_id": self.track_id,
            "video_id": self.video_id,
            "camera_id": self.camera_id,
            "vehicle_class": self.vehicle_class,
            "timestamp": round(self.timestamp_sec, 3),
            "plate_raw_text": reading.raw_text if reading else None,
            "plate_clean_text": reading.clean_text if reading else None,
            "plate_reviewed_text": reading.reviewed_text if reading else None,
            "plate_confidence": round(reading.confidence, 4) if reading else None,
            "review_status": reading.review_status if reading else "unreviewed",
            "evidence_image_path": self.evidence_crop_path,
            "plate_crop_path": reading.plate_crop_path if reading else None,
        }
