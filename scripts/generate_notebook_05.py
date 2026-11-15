"""Generate notebooks/05_camera_calibration_and_speed.ipynb."""

import json
from pathlib import Path

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# AI TrafficGuard - Phase 4: Camera Calibration & Metric Speed Estimation\n",
            "\n",
            "This notebook covers **Phase 4** of the AI TrafficGuard roadmap:\n",
            "- Estimating the planar **Homography Matrix** ($H$) mapping 2D camera image coordinates $(u, v)$ to real-world ground coordinates $(X, Y)$ in meters.\n",
            "- Transforming tracked vehicle road contact points (`bottom_center`) into metric road positions.\n",
            "- Calculating real-world vehicle velocities: $v = \\frac{\\Delta d}{\\Delta t} \\times 3.6\\text{ km/h}$.\n",
            "- Quality gates, stationary vehicle filtering, and outlier rejection.\n",
            "- Identifying overspeeding violations against configured road limits for Dashboard 2.\n"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Imports and Setup\n",
            "import os\n",
            "import sys\n",
            "import cv2\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "\n",
            "sys.path.insert(0, os.path.abspath('../src'))\n",
            "from trafficguard.video import VideoReader, VideoWriter\n",
            "from trafficguard.calibration import CalibrationProfile, HomographyTransformer\n",
            "from trafficguard.tracking import VehicleTracker\n",
            "from trafficguard.speed import SpeedEstimator, SpeedEstimate\n",
            "\n",
            "print('Calibration and Speed modules imported successfully!')\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Load Camera Calibration Profile & Compute Homography Matrix\n",
            "A planar homography requires 4 non-collinear point correspondences between the image plane and metric road plane."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "calib_path = '../storage/calibration/camera_highway_01.json'\n",
            "if not os.path.exists(calib_path):\n",
            "    calib_path = 'storage/calibration/camera_highway_01.json'\n",
            "\n",
            "profile = CalibrationProfile.load_json(calib_path)\n",
            "transformer = HomographyTransformer(profile)\n",
            "\n",
            "print('Homography Matrix H (3x3):')\n",
            "print(transformer.H)\n",
            "print(f'Calibrated Road Section: {profile.road_width_m}m width x {profile.road_length_m}m length')\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Verify Coordinate Transformations: Image Pixels <-> Real-World Meters\n",
            "Let us test converting the 4 calibration corners and measure distance between them in meters."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "for i, img_pt in enumerate(profile.image_points):\n",
            "    world_pt = transformer.image_to_world(img_pt)\n",
            "    reprojected = transformer.world_to_image(world_pt)\n",
            "    print(f'Corner P{i+1}: Image {img_pt} -> World {world_pt[0]:.2f}m, {world_pt[1]:.2f}m -> Reprojected {reprojected[0]:.1f}, {reprojected[1]:.1f}')\n",
            "\n",
            "# Distance along road between bottom-left and top-left\n",
            "dist_road = transformer.compute_ground_distance(profile.image_points[3], profile.image_points[0])\n",
            "print(f'\\nRoad longitudinal segment length: {dist_road:.2f} meters')\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Run Speed Estimation on Traffic Video\n",
            "We track vehicles and estimate their velocity using their road contact points."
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
            "model_path = '../yolov8n.pt' if os.path.exists('../yolov8n.pt') else 'yolov8n.pt'\n",
            "tracker = VehicleTracker(model_path=model_path, tracker_type='bytetrack', conf_threshold=0.25)\n",
            "estimator = SpeedEstimator(transformer=transformer, min_frames=5)\n",
            "\n",
            "with VideoReader(video_path) as reader:\n",
            "    for frame_idx, ts, frame, frame_tracks in tracker.track_video(reader):\n",
            "        if frame_idx == 15:\n",
            "            speeds = estimator.estimate_frame_speeds(frame_tracks)\n",
            "            annotated = frame.copy()\n",
            "            estimator.annotate_frame_with_speed(annotated, frame_tracks, speeds, speed_limit_kmph=50.0)\n",
            "            \n",
            "            plt.figure(figsize=(12, 6))\n",
            "            plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))\n",
            "            plt.title('AI TrafficGuard - Calibrated Speed Estimation (Frame 15)')\n",
            "            plt.axis('off')\n",
            "            plt.show()\n",
            "\n",
            "stable_tracks = tracker.get_stable_tracks(min_frames=5)\n",
            "print(f'Total Analyzed Vehicles: {len(stable_tracks)}')\n",
            "for t in stable_tracks[:5]:\n",
            "    est = estimator.estimate_track_speed(t)\n",
            "    print(f'Track #{t.track_id}: {est.speed_kmph:.1f} km/h (Quality: {est.quality_status})')\n"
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

out_path = Path("notebooks/05_camera_calibration_and_speed.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print(f"Generated {out_path} successfully!")
