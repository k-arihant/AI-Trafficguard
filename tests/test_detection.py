"""Unit tests for Phase 2: Vehicle Detection & Schema."""

import os
import sys
from pathlib import Path
import pytest
import numpy as np
import cv2

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from trafficguard.detection import (
    Detection,
    FrameDetections,
    VehicleClassMapper,
    VehicleDetector,
)


def test_detection_geometry():
    """Verify bounding box geometry, dimensions, and road-contact points."""
    det = Detection(
        bbox=(100.0, 150.0, 300.0, 250.0),
        confidence=0.88,
        class_id=2,
        class_name="car",
    )

    assert det.x1 == 100.0
    assert det.y1 == 150.0
    assert det.x2 == 300.0
    assert det.y2 == 250.0
    assert det.width == 200.0
    assert det.height == 100.0
    assert det.area == 20000.0
    assert det.center == (200.0, 200.0)
    # bottom_center is the crucial contact point on the road
    assert det.bottom_center == (200.0, 250.0)
    assert det.int_bbox == (100, 150, 300, 250)

    data = det.to_dict()
    assert data["class_name"] == "car"
    assert data["confidence"] == 0.88
    assert data["bottom_center"] == [200.0, 250.0]


def test_frame_detections_filtering_and_counts():
    """Verify FrameDetections container filtering and aggregation."""
    d1 = Detection((10, 10, 50, 50), 0.90, 2, "car")
    d2 = Detection((60, 60, 90, 90), 0.40, 2, "car")
    d3 = Detection((100, 100, 150, 150), 0.85, 7, "truck")

    frame_dets = FrameDetections(
        frame_idx=5, timestamp_sec=0.5, detections=[d1, d2, d3]
    )

    assert frame_dets.total_count == 3
    counts = frame_dets.class_counts()
    assert counts["car"] == 2
    assert counts["truck"] == 1

    # Filter by confidence
    high_conf = frame_dets.filter_by_confidence(0.70)
    assert high_conf.total_count == 2
    assert all(d.confidence >= 0.70 for d in high_conf.detections)

    # Filter by class
    only_trucks = frame_dets.filter_by_class(["truck"])
    assert only_trucks.total_count == 1
    assert only_trucks.detections[0].class_name == "truck"


def test_vehicle_class_mapper():
    """Verify mapping of COCO and custom vehicle classes."""
    mapper = VehicleClassMapper()

    assert mapper.map_class_id(2) == "car"
    assert mapper.map_class_id(3) == "motorcycle"
    assert mapper.map_class_id(5) == "bus"
    assert mapper.map_class_id(7) == "truck"
    assert mapper.map_class_id(0) is None  # Person is not a road vehicle

    # Test Indian road vehicle name heuristics
    assert mapper.map_class_id(99, raw_name="auto_rickshaw") == "auto-rickshaw"
    assert mapper.map_class_id(100, raw_name="e_tuk_tuk") == "auto-rickshaw"


def test_vehicle_detector_inference():
    """Verify VehicleDetector runs inference and returns structured detections."""
    model_path = "yolov8n.pt"
    if not os.path.exists(model_path):
        pytest.skip("yolov8n.pt not found locally")

    detector = VehicleDetector(model_path=model_path, conf_threshold=0.20)

    # Test on the extracted real traffic frame if present
    frame_path = "storage/sample_videos/real_traffic_frame_10.png"
    if os.path.exists(frame_path):
        frame = cv2.imread(frame_path)
        dets = detector.detect_frame(frame, frame_idx=0, timestamp_sec=0.0)

        assert isinstance(dets, FrameDetections)
        assert dets.total_count > 0
        assert "car" in dets.class_counts()

        # Test frame annotation
        annotated = frame.copy()
        detector.annotate_frame(annotated, dets)
        assert annotated is not None
        assert annotated.shape == frame.shape
