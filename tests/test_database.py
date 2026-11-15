"""Unit tests for Phase 6: Database Models & Observation Queries."""

import os
import sys
from pathlib import Path
import pytest
import pandas as pd

# Ensure workspace root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database import (
    init_db,
    seed_camera,
    sync_pipeline_results_to_db,
    load_observations_dataframe,
    update_observation_review,
    Camera,
    VehicleObservation,
)


def test_init_db_and_seed_camera():
    """Verify database initialization and camera seeding."""
    init_db()
    cam = seed_camera(camera_id="CAM-TEST-DB", camera_name="Test Camera")
    assert cam.id == "CAM-TEST-DB"
    assert cam.is_active is True


def test_observations_dataframe_query_and_filtering():
    """Verify querying observations into a DataFrame with search and category filters."""
    df = load_observations_dataframe()
    assert isinstance(df, pd.DataFrame)

    if not df.empty:
        assert "id" in df.columns
        assert "track_id" in df.columns
        assert "vehicle_class" in df.columns
        assert "review_status" in df.columns

        # Test class filtering
        car_df = load_observations_dataframe(class_filter="car")
        assert all(car_df["vehicle_class"] == "car")

        # Test search query
        sample_id = df.iloc[0]["id"]
        search_df = load_observations_dataframe(search_query=sample_id)
        assert len(search_df) >= 1
        assert sample_id in search_df["id"].values


def test_update_observation_review():
    """Verify human officer review verification workflow."""
    df = load_observations_dataframe()
    if df.empty:
        pytest.skip("No observations in database to test review.")

    target_id = df.iloc[0]["id"]
    test_plate = "DL99XX9999"

    # Update review
    success = update_observation_review(target_id, reviewed_plate=test_plate, new_status="verified")
    assert success is True

    # Re-query and check that audit field is updated
    updated_df = load_observations_dataframe(search_query=target_id)
    assert updated_df.iloc[0]["plate_reviewed_text"] == test_plate
    assert updated_df.iloc[0]["review_status"] == "verified"
