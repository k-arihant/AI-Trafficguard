"""Unit tests for Phase 5: Number Plate Detection & OCR."""

import os
import sys
from pathlib import Path
import pytest
import numpy as np
import cv2

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from trafficguard.plates import (
    PlateReading,
    VehiclePlateObservation,
    validate_plate_format,
    PlatePreprocessor,
    PlateDetector,
    PlateOCR,
)


def test_plate_format_validation():
    """Verify license plate format validation heuristics."""
    # Standard Indian format
    assert validate_plate_format("DL01AB1234") is True
    assert validate_plate_format("MH12CD5678") is True
    assert validate_plate_format("HR26DQ5551") is True

    # General alphanumeric
    assert validate_plate_format("KARIHANT") is True
    assert validate_plate_format("CAR123") is True

    # Invalid / garbage
    assert validate_plate_format("") is False
    assert validate_plate_format("AB") is False  # Too short
    assert validate_plate_format("!@#$%^") is False


def test_plate_reading_normalization_and_audit():
    """Verify raw text preservation, normalization, and review status flagging."""
    reading = PlateReading(
        raw_text="dl-01 ab 1234",
        clean_text="",  # Should auto-populate in __post_init__
        confidence=0.88,
    )

    assert reading.raw_text == "dl-01 ab 1234"
    assert reading.clean_text == "DL01AB1234"
    assert reading.is_valid_format is True
    assert reading.review_status == "unreviewed"  # High confidence & valid format

    # Low confidence -> Flagged as uncertain for human review
    uncertain_reading = PlateReading(
        raw_text="DL01??1234",
        clean_text="DL011234",
        confidence=0.35,
    )
    assert uncertain_reading.review_status == "uncertain"


def test_plate_preprocessor_pipeline():
    """Verify image preprocessing steps (resize, CLAHE, binarize)."""
    dummy_crop = np.full((50, 150, 3), 128, dtype=np.uint8)
    # Draw simulated text stripes
    dummy_crop[20:35, 30:120] = 30

    enhanced, binary = PlatePreprocessor.process(dummy_crop)

    assert enhanced.shape == (64, 192)  # Resized to height 64 preserving aspect ratio
    assert binary.shape == (64, 192)
    assert np.array_equal(np.unique(binary), [0, 255]) or len(np.unique(binary)) <= 2


def test_plate_detector_candidate_extraction():
    """Verify plate candidate ROI localization inside a vehicle image."""
    detector = PlateDetector()
    veh_crop = np.full((120, 180, 3), 80, dtype=np.uint8)

    # Place a simulated bright license plate with dark text in lower center
    veh_crop[80:105, 50:130] = 240  # White plate
    veh_crop[85:100, 60:120] = 20   # Black text

    candidate = detector.detect_plate_candidate(veh_crop)
    assert candidate is not None
    bbox, plate_crop = candidate
    assert len(bbox) == 4
    assert plate_crop.size > 0
    assert plate_crop.shape[0] > 0 and plate_crop.shape[1] > 0


def test_plate_ocr_reading():
    """Verify PlateOCR handles plate crops and returns valid PlateReading records."""
    ocr = PlateOCR(min_confidence=0.50)
    dummy_plate = np.full((40, 120, 3), 245, dtype=np.uint8)

    reading = ocr.read_plate(dummy_plate)
    assert isinstance(reading, PlateReading)
    assert reading.review_status in ["unreviewed", "verified", "uncertain", "rejected"]


def test_vehicle_plate_observation_serialization():
    """Verify observation formatting conforms to Dashboard 1 schema."""
    reading = PlateReading("DL01AB1234", "DL01AB1234", 0.92, (10, 20, 80, 40))
    obs = VehiclePlateObservation(
        track_id=3,
        video_id="VID-001",
        camera_id="CAM-01",
        vehicle_class="car",
        timestamp_sec=2.5,
        plate_reading=reading,
        evidence_crop_path="storage/evidence/plates/veh_03.jpg",
    )

    rec = obs.to_observation_record()
    assert rec["track_id"] == 3
    assert rec["plate_clean_text"] == "DL01AB1234"
    assert rec["plate_confidence"] == 0.92
    assert rec["review_status"] == "unreviewed"
