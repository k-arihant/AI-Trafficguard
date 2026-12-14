# AI TrafficGuard — System Architecture

## 1. End-to-End Pipeline

```text
Traffic Video (MP4/AVI/MOV)
   │
   ▼
[Phase 1] trafficguard.video        ──► Metadata, SHA-256 hash, frame timestamps, HUD writer
   │
   ▼
[Phase 2] trafficguard.detection    ──► YOLOv8 vehicle boxes, road-contact points, class taxonomy
   │
   ▼
[Phase 3] trafficguard.tracking     ──► ByteTrack persistent session track IDs & trajectories
   │
   ▼
[Phase 4] trafficguard.calibration  ──► Camera-specific planar homography & zone validation
       &  trafficguard.speed        ──► Metric displacement / elapsed time -> km/h + quality status
   │
   ▼
[Phase 5] trafficguard.plates       ──► Plate localization, CLAHE preprocessing, OCR + confidence
   │
   ▼
[Phase 6] database/ + Dashboard 1   ──► SQLite (`trafficguard.db`) & Vehicle Monitoring UI
   │
   ▼
[Phase 7] trafficguard.rules        ──► `SpeedRuleEngine` + `QualityGate` -> Dashboard 2 review & `AuditLog`
   │
   ▼
[Phase 8] trafficguard.registry     ──► RBAC-gated official/synthetic lookup + `vehicle_registry_lookups`
       &  trafficguard.reports      ──► ReportLab `DRAFT — NOT ISSUED` complaint PDF generator
   │
   ▼
[Phase 9] trafficguard.payments     ──► Official `Notice` issuance + authoritative `Payment` reconciliation (Dashboard 3)
   │
   ▼
[Phase 10] backend/ (FastAPI)       ──► Server-side RBAC REST APIs + Pydantic validation
```

## 2. Core Design Guardrails

- **No silent OCR alteration:** Raw OCR text is preserved separately from `plate_reviewed_text`.
- **Calibrated speed only:** `QualityGate` rejects uncalibrated cameras, short tracks, implausible speeds, and non-`valid` quality statuses.
- **Human-in-the-loop enforcement:** Automated detections never auto-issue legally binding penalties.
- **Registered owner vs. driver:** Registry lookups identify the registered owner only (labelled accordingly in PDFs) and are gated behind `officer`/`admin` RBAC.
- **Authoritative payment ledger:** Unverified manual entries are labelled `manually_recorded_unverified` and never reduce authoritative outstanding balances.
