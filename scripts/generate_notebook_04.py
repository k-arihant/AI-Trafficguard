"""Generate notebooks/04_vehicle_tracking.ipynb."""

import json
from pathlib import Path

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# AI TrafficGuard - Phase 3: Multi-Object Vehicle Tracking\n",
            "\n",
            "This notebook covers **Phase 3** of the AI TrafficGuard roadmap:\n",
            "- Integrating **ByteTrack** and **BoT-SORT** with YOLOv8.\n",
            "- Assigning persistent, temporary `track_id`s across video frames.\n",
            "- Extracting and visualizing continuous vehicle trajectories on the road plane.\n",
            "- Implementing quality filters to reject fleeting false-positive detections.\n",
            "- Exporting structured `vehicle_observations` records for Dashboard 1.\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Environment and Imports\n",
            "import os\n",
            "import sys\n",
            "import cv2\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "\n",
            "sys.path.insert(0, os.path.abspath('../src'))\n",
            "from trafficguard.video import VideoReader, VideoWriter, draw_hud_banner\n",
            "from trafficguard.tracking import VehicleTracker, TrackedVehicle\n",
            "\n",
            "print('Tracking module imported successfully!')\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Initialize VehicleTracker (ByteTrack)\n",
            "ByteTrack associates high-confidence and low-confidence detections via a two-stage Hungarian matching algorithm to maintain track continuity through occlusions."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "model_path = '../yolov8n.pt' if os.path.exists('../yolov8n.pt') else 'yolov8n.pt'\n",
            "tracker = VehicleTracker(model_path=model_path, tracker_type='bytetrack', conf_threshold=0.25)\n",
            "print(f'Tracker initialized with: {tracker.tracker_type}')\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Stream Video & Track Vehicle Trajectories\n",
            "We iterate through video frames, maintaining persistent IDs and drawing continuous road-contact trajectory trails."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "video_path = '../storage/sample_videos/detrac_sample.mp4'\n",
            "if not os.path.exists(video_path):\n",
            "    video_path = 'storage/sample_videos/detrac_sample.mp4'\n",
            "\n",
            "with VideoReader(video_path) as reader:\n",
            "    for frame_idx, ts, frame, frame_tracks in tracker.track_video(reader):\n",
            "        if frame_idx == 15:  # Inspect mid-video frame\n",
            "            annotated = frame.copy()\n",
            "            tracker.annotate_frame(annotated, frame_tracks, draw_trails=True)\n",
            "            plt.figure(figsize=(12, 6))\n",
            "            plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))\n",
            "            plt.title(f'AI TrafficGuard - Vehicle Tracking (Frame {frame_idx}, {frame_tracks.total_active} active vehicles)')\n",
            "            plt.axis('off')\n",
            "            plt.show()\n",
            "\n",
            "print(f'Total Unique Tracks: {len(tracker.get_all_tracks())}')\n",
            "print(f'Stable Tracks (>= 5 frames): {len(tracker.get_stable_tracks(min_frames=5))}')\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Inspect Structured Observation Records\n",
            "Each stable track produces a structured dictionary ready for insertion into the `vehicle_observations` database table."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "stable_tracks = tracker.get_stable_tracks(min_frames=5)\n",
            "for t in stable_tracks[:5]:\n",
            "    print(t.to_observation_record(video_id='VID-DEMO'))\n"
        ]
    }
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"}
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

out_path = Path("notebooks/04_vehicle_tracking.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print(f"Generated {out_path} successfully!")
