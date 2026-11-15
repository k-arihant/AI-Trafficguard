"""Vehicle detection module using YOLO."""

from .schema import Detection, FrameDetections
from .class_mapping import VehicleClassMapper, COCO_VEHICLE_CLASS_IDS, STANDARD_VEHICLE_CLASSES
from .detector import VehicleDetector, DEFAULT_VEHICLE_COLORS

__all__ = [
    "Detection",
    "FrameDetections",
    "VehicleClassMapper",
    "COCO_VEHICLE_CLASS_IDS",
    "STANDARD_VEHICLE_CLASSES",
    "VehicleDetector",
    "DEFAULT_VEHICLE_COLORS",
]
