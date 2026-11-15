"""Generate notebooks/08_ocr.ipynb."""

import json
from pathlib import Path

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# AI TrafficGuard - Phase 5: Number-Plate Detection & OCR\n",
            "\n",
            "This notebook covers **Phase 5** of the AI TrafficGuard roadmap:\n",
            "- Two-stage detection: Vehicle crop -> Number plate candidate extraction.\n",
            "- Preprocessing plate crops (CLAHE contrast equalization, bilateral denoising, binarization).\n",
            "- Extracting alphanumeric plate text.\n",
            "- Format checking and confidence calibration.\n",
            "- Flagging ambiguous/uncertain readings for human officer review without destructive silent character substitution.\n"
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
            "from trafficguard.plates import PlateDetector, PlatePreprocessor, PlateOCR, validate_plate_format\n",
            "\n",
            "print('Plates & OCR module imported successfully!')\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Plate Region Detection and Morphological Filtering\n",
            "We inspect how the morphological black-hat and Sobel gradient locate candidate plate rectangles in the lower portion of the vehicle."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "detector = PlateDetector()\n",
            "sample_veh_path = '../storage/evidence/phase2_detections/veh_f000_car_00.jpg'\n",
            "if not os.path.exists(sample_veh_path):\n",
            "    sample_veh_path = 'storage/evidence/phase2_detections/veh_f000_car_00.jpg'\n",
            "\n",
            "if os.path.exists(sample_veh_path):\n",
            "    veh_crop = cv2.imread(sample_veh_path)\n",
            "    candidate = detector.detect_plate_candidate(veh_crop)\n",
            "    if candidate:\n",
            "        bbox, plate_crop = candidate\n",
            "        print('Detected Plate Bounding Box within vehicle:', bbox)\n",
            "        plt.figure(figsize=(8, 4))\n",
            "        plt.imshow(cv2.cvtColor(plate_crop, cv2.COLOR_BGR2RGB))\n",
            "        plt.title('Extracted License Plate Candidate')\n",
            "        plt.axis('off')\n",
            "        plt.show()\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Preprocessing: CLAHE and Bilateral Edge-Preserving Denoising\n",
            "Preprocessing handles challenging illumination, low contrast, and road grime."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "if os.path.exists(sample_veh_path) and candidate:\n",
            "    preproc = PlatePreprocessor()\n",
            "    enhanced, binary = preproc.process(plate_crop)\n",
            "    fig, axs = plt.subplots(1, 2, figsize=(10, 4))\n",
            "    axs[0].imshow(enhanced, cmap='gray')\n",
            "    axs[0].set_title('CLAHE Enhanced & Denoised')\n",
            "    axs[0].axis('off')\n",
            "    axs[1].imshow(binary, cmap='gray')\n",
            "    axs[1].set_title('Adaptive Otsu Binarized')\n",
            "    axs[1].axis('off')\n",
            "    plt.show()\n"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. OCR Reading & Format Validation Hints\n",
            "We verify that uncertain or low-confidence readings are appropriately tagged with `review_status = 'uncertain'`."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "ocr = PlateOCR(min_confidence=0.50)\n",
            "if os.path.exists(sample_veh_path) and candidate:\n",
            "    reading = ocr.read_plate(plate_crop)\n",
            "    print('Raw Text:       ', reading.raw_text)\n",
            "    print('Clean Candidate:', reading.clean_text)\n",
            "    print('Confidence:     ', reading.confidence)\n",
            "    print('Format Valid?   ', reading.is_valid_format)\n",
            "    print('Review Status:  ', reading.review_status)\n"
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

out_path = Path("notebooks/08_ocr.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print(f"Generated {out_path} successfully!")
