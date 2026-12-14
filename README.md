# AI TrafficGuard

**Intelligent Traffic Monitoring, Overspeeding Detection, Violation Management, and Fine Tracking System**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Phase 10 Complete](https://img.shields.io/badge/Status-Phase%2010%20Complete-brightgreen.svg)]()

AI TrafficGuard is an automated computer vision and case-management system designed for traffic-camera monitoring, overspeeding detection, vehicle tracking, license plate recognition, and authoritative fine reconciliation.

---

## 🚦 Operational Dashboards

1. **Dashboard 1: Vehicle Monitoring**
   - Searchable, filterable real-time ledger of all detected vehicles.
   - Preserves vehicle class, tracking ID, timestamp, lane/direction, and evidence crops.
2. **Dashboard 2: Overspeeding Cases & Complaint Preparation**
   - Metric speed estimation using camera homography calibration.
   - Multi-tier validation gates preventing false infractions.
   - Authorized vehicle registry integration & ReportLab complaint PDF draft generation for officer review.
3. **Dashboard 3: Fine & Payment Tracking**
   - Authoritative tracking of issued notices and payment reconciliation (paid, pending, overdue, disputed, cancelled).

---

## 📁 Repository Structure

```text
AI-Trafficguard/
├── AI_TrafficGuard_Project_Guide.md   # Complete project specification and architecture
├── README.md                          # Project documentation and quick start
├── requirements.txt                   # Production and research dependencies
├── .gitignore                         # Git exclusion rules
├── kaggle.json                        # Kaggle API credential configuration (git-ignored)
│
├── notebooks/
│   ├── 01_video_processing.ipynb     # Phase 1: Video ingestion, OpenCV, & baseline YOLO
│   └── ...                            # Subsequent phase notebooks
│
├── src/
│   └── trafficguard/
│       ├── __init__.py
│       └── video/                     # Phase 1: Modular video processing engine
│           ├── __init__.py
│           ├── metadata.py            # VideoMetadata model & SHA256 integrity hash
│           ├── reader.py              # OpenCV VideoReader with frame/timestamp generator
│           └── writer.py              # OpenCV VideoWriter with bounding box & HUD overlays
│
├── scripts/
│   ├── create_sample_video.py         # Synthetic traffic video generator
│   └── run_phase1_pipeline.py         # Phase 1 end-to-end execution runner
│
├── storage/
│   ├── sample_videos/                 # Raw and annotated video clips
│   ├── evidence/                      # Extracted frame evidence and crops
│   └── reports/                       # Generated violation PDF drafts
│
└── tests/
    └── test_video.py                  # Unit test suite for video ingestion
```

---

## 🚀 Phase 1: Video Ingestion & Processing

Phase 1 provides the foundational video input, decoding, metadata validation, frame extraction, and video annotation engine.

### Quick Start

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Phase 1 Verification**:
   ```bash
   python scripts/run_phase1_pipeline.py
   ```

3. **Run Unit Tests**:
   ```bash
   pytest tests/test_video.py
   ```

### Python API Example

```python
from trafficguard.video import VideoReader, VideoWriter, draw_bounding_box, draw_hud_banner

# 1. Inspect Video Metadata
with VideoReader("storage/sample_videos/traffic_sample.mp4") as reader:
    print(reader.metadata.summary())
    
    # 2. Extract and annotate frames
    with VideoWriter("storage/sample_videos/annotated.mp4", fps=reader.metadata.fps) as writer:
        for frame_idx, timestamp_sec, frame in reader.frames():
            frame = draw_hud_banner(frame, frame_idx=frame_idx, timestamp_sec=timestamp_sec)
            draw_bounding_box(frame, bbox=(120, 200, 240, 290), label="car 0.94")
            writer.write_frame(frame)
```

---

## 🗺️ Roadmap & Current Status

- [x] **Phase 0**: Project setup & architecture blueprint (`AI_TrafficGuard_Project_Guide.md`).
- [x] **Phase 1**: Video processing, frame extraction, metadata/SHA256, test overlays, and unit tests.
- [x] **Phase 2**: Full-sequence YOLO vehicle detection, contact-point extraction, class mapping, and evaluation.
- [x] **Phase 3**: Multi-object tracking (ByteTrack / BoT-SORT) with persistent trajectory IDs & stability filter.
- [x] **Phase 4**: Camera calibration & homography metric speed estimation (km/h) with outlier filtering.
- [x] **Phase 5**: License plate candidate localization, CLAHE/denoising preprocessing, and confidence-aware OCR review flagging.
- [x] **Phase 6**: Dashboard 1 — Vehicle Monitoring Dashboard (Streamlit & SQLite DB with officer review actions).
- [x] **Phase 7**: Dashboard 2 — Overspeeding Cases & Complaint Review Workflow (`SpeedRuleEngine`, `QualityGate`, `AuditLog`, and reviewer console).
- [x] **Phase 8**: Authorized registry adapter (`RegistryService`, official/synthetic adapters, RBAC) & ReportLab `DRAFT — NOT ISSUED` PDF notice drafts.
- [x] **Phase 9**: Dashboard 3 — Fine & Payment Tracking Ledger (`Notice`, `Payment`, `PaymentReconciliationService`, authoritative balance tracking).
- [x] **Phase 10**: Integrated end-to-end system validation, FastAPI backend (`backend/main.py`) with server-side RBAC, documentation (`docs/`), and full test suite.

---

## 🖥️ Running the Dashboards & FastAPI Backend

1. **Launch the Streamlit Operational Hub (Dashboards 1, 2 & 3)**:
   ```bash
   streamlit run dashboard/app.py
   ```
2. **Launch the FastAPI Backend**:
   ```bash
   uvicorn backend.main:app --reload
   ```
3. **Run the Full Test Suite**:
   ```bash
   pytest -v
   ```
4. **Documentation**: See [`docs/architecture.md`](docs/architecture.md), [`docs/data_dictionary.md`](docs/data_dictionary.md), [`docs/api_contracts.md`](docs/api_contracts.md), and [`docs/evaluation.md`](docs/evaluation.md).
