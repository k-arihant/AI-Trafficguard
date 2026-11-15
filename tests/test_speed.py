"""Unit tests for Phase 4: Camera Calibration & Metric Speed Estimation."""

import os
import sys
from pathlib import Path
import pytest
import numpy as np
import cv2

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from trafficguard.calibration import CalibrationProfile, HomographyTransformer
from trafficguard.speed import SpeedEstimate, SpeedEstimator
from trafficguard.tracking.schema import TrackPoint, TrackedVehicle, FrameTracks


@pytest.fixture
def sample_calibration_profile(tmp_path):
    """Fixture creating a simple metric 10m x 20m rectangular calibration profile."""
    profile = CalibrationProfile(
        profile_id="CALIB-TEST-V1",
        camera_id="CAM-TEST",
        image_points=[
            (100.0, 100.0),  # Top-left
            (300.0, 100.0),  # Top-right
            (400.0, 400.0),  # Bottom-right
            (50.0, 400.0),   # Bottom-left
        ],
        road_plane_points=[
            (0.0, 20.0),     # 0m across, 20m ahead
            (10.0, 20.0),    # 10m across, 20m ahead
            (10.0, 0.0),     # 10m across, 0m ahead
            (0.0, 0.0),      # 0m across, 0m ahead
        ],
        road_width_m=10.0,
        road_length_m=20.0,
    )
    return profile


def test_calibration_profile_serialization(sample_calibration_profile, tmp_path):
    """Verify saving and loading of CalibrationProfile JSON."""
    json_path = tmp_path / "test_calib.json"
    sample_calibration_profile.save_json(str(json_path))
    assert os.path.exists(json_path)

    loaded = CalibrationProfile.load_json(str(json_path))
    assert loaded.profile_id == "CALIB-TEST-V1"
    assert loaded.road_width_m == 10.0
    assert loaded.road_length_m == 20.0
    assert len(loaded.image_points) == 4


def test_homography_coordinate_transformation(sample_calibration_profile):
    """Verify bidirectional transformation between image pixels and ground-plane meters."""
    transformer = HomographyTransformer(sample_calibration_profile)

    # 1. Image to World for the 4 known corners
    p_bl = transformer.image_to_world((50.0, 400.0))
    assert pytest.approx(p_bl[0], 0.01) == 0.0
    assert pytest.approx(p_bl[1], 0.01) == 0.0

    p_tr = transformer.image_to_world((300.0, 100.0))
    assert pytest.approx(p_tr[0], 0.01) == 10.0
    assert pytest.approx(p_tr[1], 0.01) == 20.0

    # 2. World to Image (reprojection)
    reprojected = transformer.world_to_image((10.0, 20.0))
    assert pytest.approx(reprojected[0], 0.5) == 300.0
    assert pytest.approx(reprojected[1], 0.5) == 100.0

    # 3. Ground distance
    dist = transformer.compute_ground_distance((50.0, 400.0), (100.0, 100.0))
    assert pytest.approx(dist, 0.05) == 20.0  # Length along road


def test_point_in_calibration_zone(sample_calibration_profile):
    """Verify point-in-polygon containment test."""
    transformer = HomographyTransformer(sample_calibration_profile)

    # Point clearly inside polygon
    assert transformer.is_in_calibration_zone((200.0, 250.0)) is True

    # Point clearly outside polygon (sky / offroad)
    assert transformer.is_in_calibration_zone((10.0, 10.0)) is False
    assert transformer.is_in_calibration_zone((500.0, 50.0)) is False


def test_speed_estimate_overspeeding_and_violation():
    """Verify SpeedEstimate overspeeding detection and violation record creation."""
    est = SpeedEstimate(
        track_id=7,
        class_name="car",
        speed_kmph=75.5,
        speed_mps=21.0,
        distance_m=21.0,
        duration_sec=1.0,
        quality_status="valid",
    )

    # Below 80 km/h limit -> Legal
    assert est.is_overspeeding(80.0) is False
    assert est.excess_speed_kmph(80.0) == 0.0

    # Exceeds 60 km/h limit -> Overspeeding!
    assert est.is_overspeeding(60.0) is True
    assert pytest.approx(est.excess_speed_kmph(60.0), 0.01) == 15.5

    # Check violation record dictionary schema
    rec = est.to_violation_record(
        observation_id="OBS-007",
        speed_limit_kmph=60.0,
        event_timestamp=12.4,
    )
    assert rec["observation_id"] == "OBS-007"
    assert rec["speed_kmph"] == 75.5
    assert rec["excess_speed_kmph"] == 15.5
    assert rec["review_status"] == "pending_review"


def test_speed_estimator_calculation_and_outliers(sample_calibration_profile):
    """Verify speed estimation math: v = (delta_d / delta_t) * 3.6."""
    transformer = HomographyTransformer(sample_calibration_profile)
    estimator = SpeedEstimator(transformer=transformer, min_frames=5, min_duration_sec=0.2)

    # Create a vehicle moving along the road from (0m, 0m) to (0m, 10m) in 0.5s -> 20 m/s = 72 km/h
    vehicle = TrackedVehicle(
        track_id=1,
        class_name="car",
        class_id=2,
        first_seen_sec=0.0,
        last_seen_sec=0.5,
    )

    # 5 frames across 0.5s
    for i in range(5):
        t = i * 0.125
        world_y = i * 2.5  # Reaches 10m at step 4
        img_pt = transformer.world_to_image((0.0, world_y))
        pt = TrackPoint(
            frame_idx=i,
            timestamp_sec=t,
            bbox=(img_pt[0] - 20, img_pt[1] - 40, img_pt[0] + 20, img_pt[1]),
            confidence=0.9,
            contact_point=img_pt,
        )
        vehicle.history.append(pt)
    vehicle.last_seen_sec = 0.5

    est = estimator.estimate_track_speed(vehicle)
    assert est.is_valid
    assert pytest.approx(est.distance_m, 0.2) == 10.0
    assert pytest.approx(est.speed_mps, 0.5) == 20.0
    assert pytest.approx(est.speed_kmph, 1.5) == 72.0


def test_speed_estimator_insufficient_frames(sample_calibration_profile):
    """Verify tracks with fewer than 5 frames are marked 'speed_unavailable'."""
    transformer = HomographyTransformer(sample_calibration_profile)
    estimator = SpeedEstimator(transformer=transformer, min_frames=5)

    short_vehicle = TrackedVehicle(1, "car", 2, 0.0, 0.1)
    short_vehicle.history = [
        TrackPoint(0, 0.0, (10, 10, 20, 20), 0.8, (15.0, 20.0)),
        TrackPoint(1, 0.1, (10, 10, 20, 20), 0.8, (15.0, 20.0)),
    ]

    est = estimator.estimate_track_speed(short_vehicle)
    assert est.quality_status == "speed_unavailable"
    assert est.speed_kmph == 0.0
