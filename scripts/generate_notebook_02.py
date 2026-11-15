"""Script to generate notebooks/02_vehicle_detection.ipynb cleanly."""

import json
from pathlib import Path

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# AI TrafficGuard - Phase 2: Vehicle Detection\n",
            "\n",
            "This notebook covers **Phase 2** of the AI TrafficGuard roadmap:\n",
            "- Loading the pretrained YOLOv8 model (`yolov8n.pt`).\n",
            "- Filtering relevant vehicle categories (`car`, `motorcycle`, `bus`, `truck`).\n",
            "- Understanding bounding box representations, confidence thresholds, and NMS IoU.\n",
            "- Extracting road-plane contact reference points (`bottom_center`) for metric speed estimation.\n",
            "- Running full video sequence detection and generating class distribution reports.\n"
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
            "from collections import Counter\n",
            "import cv2\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "from ultralytics import YOLO\n",
            "\n",
            "# Add src directory to path\n",
            "sys.path.insert(0, os.path.abspath('../src'))\n",
            "from trafficguard.video import VideoReader, VideoWriter, draw_hud_banner\n",
            "from trafficguard.detection import VehicleDetector, FrameDetections\n",
            "\n",
            "print('OpenCV Version:', cv2.__version__)\n",
            "print('Ultralytics YOLO import successful!')\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Load Pretrained YOLOv8 Weights & Class Mapping\n",
            "Standard COCO vehicle classes:\n",
            "- `2`: `car`\n",
            "- `3`: `motorcycle`\n",
            "- `5`: `bus`\n",
            "- `7`: `truck`\n",
            "\n",
            "Non-vehicle objects (pedestrians, traffic lights, benches, dogs, etc.) are excluded so our tracker only observes road vehicles."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "model_path = '../yolov8n.pt' if os.path.exists('../yolov8n.pt') else 'yolov8n.pt'\n",
            "detector = VehicleDetector(model_path=model_path, conf_threshold=0.25)\n",
            "print('Target Class IDs:', detector.class_mapper.target_class_ids)\n",
            "print('Canonical Classes:', detector.class_mapper.target_class_names)\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Single-Frame Inference & Road Contact Reference Points\n",
            "Notice how each detection extracts:\n",
            "- `bbox`: `(x1, y1, x2, y2)`\n",
            "- `confidence`: certainty score (0.0 to 1.0)\n",
            "- `bottom_center`: `(cx, y2)`, which is the estimated point where tires contact the asphalt. This coordinate is critical for camera calibration in Phase 4."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "video_path = '../storage/sample_videos/traffic_sample.mp4'\n",
            "if not os.path.exists(video_path):\n",
            "    video_path = 'storage/sample_videos/traffic_sample.mp4'\n",
            "\n",
            "with VideoReader(video_path) as reader:\n",
            "    test_frame = reader.get_frame(0)\n",
            "    dets = detector.detect_frame(test_frame, frame_idx=0)\n",
            "\n",
            "print(f'Detected {dets.total_count} vehicles in frame 0:')\n",
            "for d in dets.detections[:5]:\n",
            "    print(f'  [{d.class_name}] conf={d.confidence:.2f}, bbox={d.int_bbox}, contact_pt={d.bottom_center}')\n",
            "\n",
            "annotated = test_frame.copy()\n",
            "detector.annotate_frame(annotated, dets)\n",
            "\n",
            "plt.figure(figsize=(12, 6))\n",
            "plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))\n",
            "plt.title('AI TrafficGuard - Vehicle Detection & Contact Points')\n",
            "plt.axis('off')\n",
            "plt.show()\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Full Sequence Batch Processing & Class Analytics\n",
            "We iterate through all frames of the video, recording vehicle counts and frequencies across classes."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "class_counts = Counter()\n",
            "total_detections = 0\n",
            "\n",
            "with VideoReader(video_path) as reader:\n",
            "    for frame_idx, ts, frame, frame_dets in detector.detect_video(reader):\n",
            "        for d in frame_dets.detections:\n",
            "            class_counts[d.class_name] += 1\n",
            "            total_detections += 1\n",
            "\n",
            "print(f'Total Sequence Detections: {total_detections}')\n",
            "print('Class Distribution:')\n",
            "for cls_name, count in class_counts.items():\n",
            "    print(f'  {cls_name}: {count} ({count/total_detections*100:.1f}%)')\n"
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

out_path = Path("notebooks/02_vehicle_detection.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print(f"Generated {out_path} successfully!")
