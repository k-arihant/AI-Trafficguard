"""Unit tests for Phase 3: Multi-Object Vehicle Tracking."""

import os
import sys
from pathlib import Path
import pytest
import numpy as np
import cv2

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from trafficguard.tracking import (
    TrackPoint,
    TrackedVehicle,
    FrameTracks,
    VehicleTracker,
    get_track_color,
)


def test_track_point_model():
    """Verify TrackPoint coordinate and bounding box properties."""
    pt = TrackPoint(
        frame_idx=10,
        timestamp_sec=1.0,
        bbox=(50.2, 80.4, 150.8, 180.6),
        confidence=0.91,
        contact_point=(100.5, 180.6),
    )

    assert pt.frame_idx == 10
    assert pt.timestamp_sec == 1.0
    assert pt.int_bbox == (50, 80, 151, 181)
    data = pt.to_dict()
    assert data["confidence"] == 0.91
    assert data["contact_point"] == [100.5, 180.6]


def test_tracked_vehicle_lifecycle_and_stability():
    """Verify TrackedVehicle trajectory history and stability filter."""
    vehicle = TrackedVehicle(
        track_id=1,
        class_name="car",
        class_id=2,
        first_seen_sec=0.0,
        last_seen_sec=0.0,
        camera_id="CAM-TEST",
    )

    # 1. Add 3 observation points
    for i in range(3):
        pt = TrackPoint(
            frame_idx=i,
            timestamp_sec=i * 0.1,
            bbox=(100 + i * 5, 200, 150 + i * 5, 250),
            confidence=0.85,
            contact_point=(125.0 + i * 5, 250.0),
        )
        vehicle.history.append(pt)
        vehicle.last_seen_sec = pt.timestamp_sec

    assert vehicle.frames_count == 3
    assert pytest.approx(vehicle.duration_sec, 0.01) == 0.2
    assert vehicle.is_stable(min_frames=5) is False  # Only 3 frames -> Not stable yet

    # 2. Add 2 more frames -> 5 frames total
    for i in range(3, 5):
        pt = TrackPoint(
            frame_idx=i,
            timestamp_sec=i * 0.1,
            bbox=(100 + i * 5, 200, 150 + i * 5, 250),
            confidence=0.85,
            contact_point=(125.0 + i * 5, 250.0),
        )
        vehicle.history.append(pt)
        vehicle.last_seen_sec = pt.timestamp_sec

    assert vehicle.frames_count == 5
    assert vehicle.is_stable(min_frames=5) is True  # 5 frames -> Stable!
    assert vehicle.displacement_pixels() == 20.0  # (145.0 - 125.0) in x, 0 in y

    # 3. Check database observation record formatting
    rec = vehicle.to_observation_record(video_id="VID-001")
    assert rec["video_id"] == "VID-001"
    assert rec["track_id"] == 1
    assert rec["vehicle_class"] == "car"
    assert rec["review_status"] == "unreviewed"


def test_track_color_generator():
    """Verify distinct color generation for track IDs."""
    c1 = get_track_color(1)
    c2 = get_track_color(2)
    assert len(c1) == 3
    assert len(c2) == 3
    assert c1 != c2


def test_vehicle_tracker_lifecycle():
    """Verify VehicleTracker runs ByteTrack and updates multi-frame trajectories."""
    model_path = "yolov8n.pt"
    if not os.path.exists(model_path):
        pytest.skip("yolov8n.pt missing")

    frame_path = "storage/sample_videos/real_traffic_frame_10.png"
    if not os.path.exists(frame_path):
        pytest.skip("Sample frame missing")

    tracker = VehicleTracker(model_path=model_path, tracker_type="bytetrack", conf_threshold=0.25)
    frame = cv2.imread(frame_path)

    # Frame 1
    t1 = tracker.track_frame(frame, frame_idx=0, timestamp_sec=0.0)
    assert isinstance(t1, FrameTracks)
    assert t1.total_active > 0

    # Frame 2
    t2 = tracker.track_frame(frame, frame_idx=1, timestamp_sec=0.1)
    assert t2.total_active > 0

    # All recorded tracks
    all_tracks = tracker.get_all_tracks()
    assert len(all_tracks) > 0

    # Test frame annotation with trajectory
    annotated = frame.copy()
    tracker.annotate_frame(annotated, t2, draw_trails=True)
    assert annotated is not None
    assert annotated.shape == frame.shape
