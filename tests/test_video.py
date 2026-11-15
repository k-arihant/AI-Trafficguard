"""Unit tests for Phase 1: Video Ingestion & Processing."""

import os
import sys
from pathlib import Path
import pytest
import numpy as np
import cv2

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from trafficguard.video import (
    VideoMetadata,
    VideoReader,
    VideoWriter,
    draw_bounding_box,
    draw_hud_banner,
    compute_file_sha256,
)


@pytest.fixture
def temp_sample_video(tmp_path):
    """Fixture that generates a small test video (10 frames, 100x100, 10 FPS)."""
    video_file = tmp_path / "test_vid.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_file), fourcc, 10.0, (100, 100))

    for i in range(10):
        frame = np.full((100, 100, 3), i * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    return str(video_file)


def test_file_not_found():
    """Verify that VideoReader raises FileNotFoundError on missing file."""
    with pytest.raises(FileNotFoundError):
        VideoReader("non_existent_video_path_12345.mp4")


def test_video_metadata_extraction(temp_sample_video):
    """Verify metadata properties match the actual video attributes."""
    reader = VideoReader(temp_sample_video, camera_id="CAM-TEST")
    meta = reader.metadata

    assert meta.frame_width == 100
    assert meta.frame_height == 100
    assert meta.fps == 10.0
    assert meta.frame_count == 10
    assert pytest.approx(meta.duration_seconds, 0.05) == 1.0
    assert meta.camera_id == "CAM-TEST"
    assert len(meta.file_hash) == 64  # SHA-256 length
    assert meta.resolution_str == "100x100"

    reader.close()


def test_frame_iteration_and_timestamps(temp_sample_video):
    """Verify sequential frame generator and timestamps."""
    with VideoReader(temp_sample_video) as reader:
        frames_list = list(reader.frames())
        assert len(frames_list) == 10

        for idx, (f_idx, timestamp_sec, frame) in enumerate(frames_list):
            assert f_idx == idx
            assert pytest.approx(timestamp_sec, 0.01) == idx / 10.0
            assert frame.shape == (100, 100, 3)


def test_get_frame_by_index_and_timestamp(temp_sample_video):
    """Verify random frame access by index and timestamp."""
    with VideoReader(temp_sample_video) as reader:
        frame_0 = reader.get_frame(0)
        assert frame_0 is not None
        assert frame_0.shape == (100, 100, 3)

        frame_5 = reader.get_frame_at_timestamp(0.5)
        assert frame_5 is not None
        assert frame_5.shape == (100, 100, 3)

        with pytest.raises(IndexError):
            reader.get_frame(999)


def test_extract_sample_frames(temp_sample_video, tmp_path):
    """Verify saving sample frames to disk."""
    out_dir = tmp_path / "extracted_frames"
    with VideoReader(temp_sample_video) as reader:
        saved = reader.extract_sample_frames([0, 4, 8], output_dir=str(out_dir))
        assert len(saved) == 3
        for path in saved:
            assert os.path.exists(path)


def test_draw_bounding_box():
    """Verify bounding box and label rendering on a frame."""
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    annotated = draw_bounding_box(frame, bbox=(20, 20, 80, 80), label="car 0.95")
    assert annotated is not None
    # Check that pixels inside box or border are modified
    assert np.any(annotated > 0)


def test_draw_hud_banner():
    """Verify top HUD overlay rendering."""
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    annotated = draw_hud_banner(frame, title="AI TrafficGuard", frame_idx=5, timestamp_sec=1.25)
    assert annotated is not None
    assert np.any(annotated[:40, :] > 0)


def test_video_writer(tmp_path):
    """Verify VideoWriter can write frames and produce a valid video file."""
    out_file = tmp_path / "out_test.mp4"
    with VideoWriter(str(out_file), fps=15.0, frame_size=(120, 120)) as writer:
        for _ in range(15):
            dummy_frame = np.ones((120, 120, 3), dtype=np.uint8) * 100
            writer.write_frame(dummy_frame)

    assert os.path.exists(out_file)
    with VideoReader(str(out_file)) as reader:
        assert reader.metadata.frame_count == 15
        assert reader.metadata.frame_width == 120
        assert reader.metadata.frame_height == 120
