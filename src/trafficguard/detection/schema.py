"""Data models and schemas for vehicle detections."""

from dataclasses import dataclass, field, asdict
from typing import List, Tuple, Dict, Any, Optional
from collections import Counter


@dataclass
class Detection:
    """Individual vehicle detection bounding box and metadata."""
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float
    class_id: int
    class_name: str
    raw_class_name: Optional[str] = None

    @property
    def x1(self) -> float:
        return self.bbox[0]

    @property
    def y1(self) -> float:
        return self.bbox[1]

    @property
    def x2(self) -> float:
        return self.bbox[2]

    @property
    def y2(self) -> float:
        return self.bbox[3]

    @property
    def int_bbox(self) -> Tuple[int, int, int, int]:
        """Integer coordinates (x1, y1, x2, y2) for OpenCV drawing."""
        return (int(round(self.x1)), int(round(self.y1)), int(round(self.x2)), int(round(self.y2)))

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        """Center point of the bounding box (cx, cy)."""
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def bottom_center(self) -> Tuple[float, float]:
        """Vehicle road-contact reference point (cx, y2).
        
        Crucial for camera calibration and ground-plane homography speed estimation.
        """
        return ((self.x1 + self.x2) / 2.0, self.y2)

    def to_dict(self) -> Dict[str, Any]:
        """Convert detection to JSON-serializable dictionary."""
        return {
            "bbox": [round(v, 2) for v in self.bbox],
            "confidence": round(self.confidence, 4),
            "class_id": self.class_id,
            "class_name": self.class_name,
            "raw_class_name": self.raw_class_name or self.class_name,
            "center": [round(c, 2) for c in self.center],
            "bottom_center": [round(c, 2) for c in self.bottom_center],
        }


@dataclass
class FrameDetections:
    """Collection of vehicle detections occurring in a single video frame."""
    frame_idx: int
    timestamp_sec: float
    detections: List[Detection] = field(default_factory=list)

    @property
    def total_count(self) -> int:
        return len(self.detections)

    def class_counts(self) -> Dict[str, int]:
        """Count detections grouped by vehicle class."""
        return dict(Counter(d.class_name for d in self.detections))

    def filter_by_class(self, allowed_classes: List[str]) -> "FrameDetections":
        """Return a new FrameDetections filtered by class names."""
        filtered = [d for d in self.detections if d.class_name in allowed_classes]
        return FrameDetections(
            frame_idx=self.frame_idx,
            timestamp_sec=self.timestamp_sec,
            detections=filtered,
        )

    def filter_by_confidence(self, min_confidence: float) -> "FrameDetections":
        """Return a new FrameDetections filtered by minimum confidence."""
        filtered = [d for d in self.detections if d.confidence >= min_confidence]
        return FrameDetections(
            frame_idx=self.frame_idx,
            timestamp_sec=self.timestamp_sec,
            detections=filtered,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert frame detections to dictionary representation."""
        return {
            "frame_idx": self.frame_idx,
            "timestamp_sec": round(self.timestamp_sec, 3),
            "total_detections": self.total_count,
            "class_counts": self.class_counts(),
            "detections": [d.to_dict() for d in self.detections],
        }
