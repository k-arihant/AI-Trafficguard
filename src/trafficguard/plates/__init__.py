"""Number-plate detection, preprocessing, and OCR module."""

from .schema import PlateReading, VehiclePlateObservation, validate_plate_format
from .preprocessor import PlatePreprocessor
from .detector import PlateDetector
from .ocr import PlateOCR

__all__ = [
    "PlateReading",
    "VehiclePlateObservation",
    "validate_plate_format",
    "PlatePreprocessor",
    "PlateDetector",
    "PlateOCR",
]
