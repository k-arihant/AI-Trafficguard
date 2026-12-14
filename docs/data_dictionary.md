# AI TrafficGuard — Data Dictionary

Defined in [database/models.py](file:///D:/desktop/Project/Ai%20Trafficguard/database/models.py) and managed via [database/connection.py](file:///D:/desktop/Project/Ai%20Trafficguard/database/connection.py).

| Table | Primary Key | Purpose | Key Relationships / Notes |
| --- | --- | --- | --- |
| `cameras` | `id` | Monitored fixed/uploaded camera sources | Referenced by `videos`, `vehicle_observations` |
| `videos` | `id` | Ingested video metadata, FPS, resolution, SHA-256 `file_hash` | FK `camera_id -> cameras.id` |
| `vehicle_observations` | `id` (`OBS-...`) | Per-track vehicle observation for Dashboard 1 | FKs `video_id`, `camera_id`; preserves `plate_raw_text`, `plate_clean_text`, `plate_reviewed_text`, `estimated_speed_kmph` |
| `violations` | `id` (`VIOL-...`) | Qualified overspeeding cases for Dashboard 2 | FK `observation_id -> vehicle_observations.id`; tracks `review_status`, `api_lookup_status`, `registered_owner`, `complaint_pdf_path`, `notice_status` |
| `audit_logs` | `id` (auto) | Immutable audit log for review, plate correction, lookup, PDF, notice, and payment events | Indexed by `entity_type`, `entity_id`, `action`, `performed_by` |
| `vehicle_registry_lookups` | `id` (auto) | Department registry API audit records | FK `violation_id -> violations.id`; stores `provider_name`, `response_status`, `access_audit_reference`, `is_simulation` |
| `notices` | `id` (`NTC-...`) | Officially issued fine notices for Dashboard 3 | Unique FK `violation_id -> violations.id`; unique `official_notice_number`, `amount`, `due_at` |
| `payments` | `id` (`PAY-...`) | Payment & reconciliation ledger entries | FK `notice_id -> notices.id`; distinguishes `is_authoritative` (`official_payment_api`, `department_record`, `authorized_manual_confirmation`) vs. `manually_recorded_unverified` |
