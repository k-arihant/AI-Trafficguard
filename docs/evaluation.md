# AI TrafficGuard — Evaluation & Known Limitations

## 1. Automated Verification Scope

Unit and integration tests under `tests/` cover:
- `tests/test_video.py`: Video metadata, SHA-256 hashing, frame extraction, HUD/box rendering, output encoding.
- `tests/test_detection.py`: YOLOv8 inference, bounding-box road-contact geometry, class mapping.
- `tests/test_tracking.py`: ByteTrack lifecycle, track stability, color/ID persistence.
- `tests/test_speed.py`: Homography coordinate transforms, zone checks, speed calculation, outlier rejection.
- `tests/test_plates.py`: Plate candidate cropping, CLAHE preprocessing, OCR normalization, audit preservation.
- `tests/test_database.py`: DB initialization, camera seeding, observation querying, review updates.
- `tests/test_violations.py`: `SpeedLimitRule`, `QualityGate`, `SpeedRuleEngine`, `AuditLog` persistence.
- `tests/test_phase8_registry_and_pdf.py`: Disabled official adapter, RBAC enforcement, synthetic demo adapter, ReportLab PDF drafts.
- `tests/test_payments.py`: Authoritative vs. unverified manual payment separation, partial/full settlement, overdue & dispute transitions.
- `tests/test_integration_e2e.py`: Full FastAPI + DB + ReportLab end-to-end case lifecycle across all three dashboards.

## 2. Known Limitations (Prototype Scope)

1. **Auto-rickshaw & local Indian vehicle classes:** Baseline COCO YOLOv8n (`yolov8n.pt`) does not include a dedicated `auto-rickshaw` class; custom fine-tuning (`03_custom_training.ipynb`) on a licensed local dataset is required for production Indian road classification.
2. **Fixed-camera homography assumption:** Speed estimation requires per-camera planar road-plane calibration (`storage/calibration/*.json`). Arbitrary moving/handheld cameras do not yield metric km/h estimates without camera-motion stabilization and calibrated scale.
3. **Sample clip traffic speed:** The included `detrac_sample.mp4` clip contains low-speed traffic (approx. 1–5.5 km/h), so default highway speed limits (40–60 km/h) intentionally yield 0 violations until calibrated high-speed footage or lower test thresholds are evaluated.
4. **Department API & payment gateway:** Official government vehicle registry and treasury payment APIs are disabled unless authorized endpoint credentials are supplied; prototype demonstrations use clearly labelled synthetic adapters (`[SYNTHETIC DEMO]`) and explicit `manually_recorded_unverified` states.
5. **Ground-truth speed error benchmarking:** Independent radar/laser ground-truth speed validation on fixed roadside deployments has not yet been performed and is required before any real-world enforcement use.
