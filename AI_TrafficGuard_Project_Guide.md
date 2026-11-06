# AI TrafficGuard

## Intelligent Traffic Monitoring, Overspeeding Detection, Violation Management and Fine Tracking System

**Project type:** Computer Vision + Deep Learning + OCR + Backend APIs +
Analytics\
**Primary implementation:** Python, OpenCV, YOLO, object tracking, OCR,
FastAPI, Streamlit, SQLite/PostgreSQL\
**Development approach:** Build the core logic manually, step by step.
Use Google Colab/Jupyter for experiments and VS Code for the backend. A
UI-generation assistant may be used only at the final frontend-polishing
stage; it must not generate the core detection, tracking,
speed-estimation, or violation logic.

------------------------------------------------------------------------

# 1. Project Overview

AI TrafficGuard is a video-based traffic monitoring and
violation-management system. It processes traffic-camera footage,
detects vehicles, tracks them across frames, reads their number plates,
estimates their speeds using camera calibration, identifies possible
overspeeding events, and organizes the resulting cases for authorized
review.

The system has three major operational outputs:

1.  **Vehicle Monitoring Dashboard:** A searchable record of vehicles
    observed passing through the monitored road, including vehicle
    class, number plate reading, timestamp, direction, track ID, and
    evidence frame.
2.  **Overspeeding & Complaint Dashboard:** A separate workflow for
    vehicles whose measured speed exceeds the configured limit. It
    stores evidence, obtains registered-owner details only through an
    officially authorized department API, and prepares a
    complaint/report PDF for officer review.
3.  **Fine & Payment Dashboard:** A record of issued notices/fines and
    their payment status, including paid, pending, overdue, disputed,
    cancelled, and payment-reference details where available.

The system is an evidence-support and case-management tool. It must not
automatically declare a person guilty, issue a legally binding fine, or
publish personal owner details without the required authority and human
review.

------------------------------------------------------------------------

# 2. Problem Statement

Manual traffic monitoring is time-consuming and difficult to scale.
Officers may need to review long video recordings, identify vehicles,
estimate speeds, read number plates, prepare violation records, and
track whether fines have been paid.

AI TrafficGuard aims to assist this workflow by:

-   Automatically detecting vehicles in uploaded or authorized camera
    footage.
-   Maintaining a consistent tracking ID for each vehicle while it
    remains visible.
-   Reading number plates and preserving the original image evidence.
-   Estimating vehicle speed only when suitable camera calibration and
    real-world scale are available.
-   Flagging possible overspeeding events for review.
-   Retrieving registered-vehicle information through an approved
    government/department integration, where access is formally granted.
-   Generating structured case reports and complaint PDFs.
-   Maintaining a reliable fine-payment ledger.

------------------------------------------------------------------------

# 3. Goals and Scope

## 3.1 Core goals

-   Process uploaded traffic videos in MP4, AVI, or MOV format.
-   Detect cars, motorcycles, buses, trucks, auto-rickshaws, and other
    configured road-vehicle classes.
-   Track vehicles across video frames.
-   Read number plates and retain OCR confidence and evidence crops.
-   Estimate speed in km/h with a documented calibration method.
-   Flag potential violations against a configurable road speed limit.
-   Separate ordinary vehicle observations from potential violations.
-   Support authorized owner-detail lookup through an official API.
-   Generate reviewable PDF reports.
-   Track notice/fine status and payment reconciliation.
-   Provide dashboard filters, search, summaries, and downloadable
    records.

## 3.2 Scope clarification — number plate lookup and complaint generation

The system will **not identify a person or driver by scanning their face or appearance**. Instead, when a vehicle is detected and its number plate is read:

1. The system records the plate text, OCR confidence, vehicle evidence image, timestamp, and relevant video reference.
2. After the plate reading and potential violation have been reviewed, the system can submit the registration number to an **official, authorized vehicle-registration/road-safety department API**.
3. If that API is available and the project has formal permission, the system retrieves the permitted **registered-owner and vehicle details**.
4. It links the returned registered-owner record to the relevant violation case, while preserving the API source and lookup audit trail.
5. It generates a **complaint/evidence PDF draft** containing the violation details, plate number, registered-owner details permitted for that purpose, speed evidence, timestamp, camera/location information, and supporting images.
6. An authorized officer reviews and approves the complaint and follows the department's official process for issuing or submitting it.

Therefore, **number-plate-to-registered-owner lookup and complaint PDF preparation are intended project features**, not out-of-scope features. They depend on formal API access, legal authority, and the department's permitted workflow.

The following remain out of scope for the first prototype:

- Identifying the driver/person from their face or visual appearance.
- Claiming that the registered owner was necessarily driving the vehicle.
- Automatically imposing or issuing a legally binding penalty without the competent authority's approval and official workflow.
- Accessing private vehicle-owner databases without permission.
- Guaranteeing accurate speed estimates from arbitrary moving-camera videos.
- Automatically changing government fine/payment records without an approved integration.

## 3.3 Important distinction: registered owner versus driver

The number plate identifies a registered vehicle, and an authorized registration API may return the vehicle's **registered owner**. It does not establish who was driving at the time of the event. The system's complaint draft should identify the returned person as the **registered owner**, not as the driver, unless an authorized process independently establishes the driver's identity. The system does not perform facial recognition or identify people from their appearance.

# 4. End-to-End System Workflow

``` text
Authorized traffic video / uploaded video
                  |
                  v
        Video validation and decoding
                  |
                  v
       Frame extraction with timestamps
                  |
                  v
       Vehicle detection (YOLO model)
                  |
                  v
       Multi-object tracking (ByteTrack /
              BoT-SORT comparison)
                  |
          +-------+-------------------+
          |                           |
          v                           v
 Vehicle observation record     Speed estimation
          |                     using calibration
          |                           |
          v                           v
 Plate-region detection          Compare with limit
          |                           |
          v                           v
 OCR + confidence              Potential violation?
          |                           |
          v                           v
 Vehicle Monitoring DB       Evidence + review queue
          |                           |
          v                           v
 Dashboard 1                 Authorized officer review
                                      |
                                      v
                          Approved department API lookup
                                      |
                                      v
                         Registered-vehicle details
                                      |
                                      v
                         Complaint / notice PDF draft
                                      |
                                      v
                         Authorized issue/dispatch step
                                      |
                                      v
                         Fine and payment reconciliation
                                      |
                                      v
                              Dashboard 3
```

The vehicle observation pipeline and violation pipeline should be linked
through database IDs. Do not make a plate string the only identifier:
OCR can be uncertain or wrong.

------------------------------------------------------------------------

# 5. The Three Main Dashboards

## Dashboard 1 --- Vehicle Monitoring

**Purpose:** Show all vehicles observed passing through the monitored
road, whether or not they are overspeeding.

### Suggested table

  Field               Description
  ------------------- --------------------------------------------------
  Observation ID      Unique database ID for this observation
  Camera ID           Camera or uploaded-video source
  Video ID            Source video record
  Track ID            Tracker-assigned ID within the video
  Vehicle class       Car, motorcycle, bus, truck, auto-rickshaw, etc.
  Plate text          OCR result, if readable
  Plate confidence    OCR confidence score
  Speed estimate      km/h, only when calibration is valid
  Observation time    Timestamp in the video / mapped real time
  Travel direction    Direction, if configured and reliably inferred
  Evidence image      Frame or crop showing the vehicle/plate
  Review status       Unreviewed, verified, uncertain, rejected
  Processing status   Processed, failed, needs review

### Dashboard features

-   Total vehicle observations.
-   Vehicle counts by class.
-   Search by plate text or observation ID.
-   Filter by camera, date/time, vehicle class, and review status.
-   Open the original evidence frame and plate crop.
-   Play the processed video with bounding boxes, track IDs, and
    optional speed labels.
-   Export authorized observation data to CSV/PDF.
-   Show OCR uncertainty clearly; do not silently convert uncertain
    characters.

### Important data model rule

A single physical vehicle can appear in many videos and can have
multiple observations. Keep each observation separate, then optionally
link verified observations to a vehicle-registration record. A tracker
ID is normally unique only within a particular processed video/session;
it is not a permanent vehicle identity.

------------------------------------------------------------------------

## Dashboard 2 --- Overspeeding Cases and Complaint Preparation

**Purpose:** Display only potential overspeeding events that pass the
configured detection rules, then move them through a human-reviewed case
workflow.

### Suggested table

  -----------------------------------------------------------------------
  Field                               Description
  ----------------------------------- -----------------------------------
  Violation ID                        Unique case ID

  Observation ID                      Link to Dashboard 1 observation

  Plate text                          OCR reading

  Plate confidence                    OCR confidence

  Vehicle class                       Detected class

  Estimated speed                     Calibrated speed in km/h

  Speed limit                         Configured limit for that
                                      road/vehicle category

  Excess speed                        Estimated speed minus limit

  Event timestamp                     Video timestamp and, if available,
                                      synchronized real timestamp

  Camera/location                     Authorized camera and road segment

  Evidence image/video                Original frame and relevant clip

  Speed-calibration profile           Calibration used for this estimate

  Review status                       Pending, verified, rejected, needs
                                      re-measurement

  API lookup status                   Not requested, authorized,
                                      successful, unavailable, failed

  Registered owner                    Returned only to authorized roles,
                                      if legally available

  Complaint PDF                       Draft/final document reference

  Notice status                       Draft, approved, issued, served,
                                      cancelled, disputed
  -----------------------------------------------------------------------

### Overspeeding rule

For a valid speed estimate:

``` python
is_overspeeding = estimated_speed_kmph > configured_speed_limit_kmph
```

Do not create a confirmed violation merely because the detector outputs
a high number. Apply quality checks first:

-   Is the camera calibration valid for this exact camera and view?
-   Is the vehicle track stable and long enough?
-   Is the vehicle's road-contact point visible?
-   Is the frame timestamp/FPS information valid?
-   Is the speed estimate stable across a suitable time window?
-   Is the measurement uncertainty within an approved tolerance?
-   Is the plate readable enough for review?
-   Is the source video authentic and retained?

If these checks fail, set the case to **Needs Review** or **Speed
Unavailable**, rather than manufacturing a speed value.

### Suggested case workflow

1.  A possible overspeeding event is created.
2.  The system stores the source video reference, evidence frame, plate
    crop, timestamp, calibration profile, speed estimate, and
    confidence/quality indicators.
3.  An authorized reviewer checks the evidence.
4.  If plate text is uncertain, the reviewer corrects or rejects it
    while preserving the original OCR result and the correction audit
    trail.
5.  Only after approval, an authorized user may request
    registered-vehicle details from the approved department API.
6.  The response is stored with source, request time, response status,
    and access audit information.
7.  A complaint/notice PDF is generated as a **draft**.
8.  The competent officer checks the facts and follows the department's
    official issue/dispatch process.
9.  The case is updated with the official notice/reference number and
    status.

### Department API integration --- mandatory conditions

The project must not scrape websites, guess API endpoints, bypass
authentication, use another person's credentials, or access owner
information from unofficial sources.

Before implementation, obtain:

-   Written authorization or a formal developer agreement.
-   Official API documentation and sandbox credentials.
-   Permitted purpose and data fields.
-   Authentication mechanism and credential-storage rules.
-   Rate limits, audit requirements, and retention rules.
-   Rules for correcting incorrect registration matches.
-   A clear process for unavailable, denied, or disputed lookups.

If no authorized API is available, keep the owner fields unavailable and
allow the authorized department to complete the lookup through its
existing official system. The prototype can still demonstrate the
workflow using clearly labelled synthetic test data. Never use real
personal data in a demo dataset.

### Privacy and access controls

-   Registered-owner details must not appear on a public dashboard.
-   Restrict owner data to authorized roles using role-based access
    control.
-   Encrypt data in transit and protect stored secrets.
-   Do not hard-code API keys in notebooks, source files, or GitHub.
-   Record who viewed or requested owner information and when.
-   Minimize the data stored; retain only fields required for the
    authorized purpose.
-   Define retention and deletion rules with the relevant authority.
-   Use synthetic or anonymized data for development, testing,
    screenshots, and public demos.

------------------------------------------------------------------------

## Dashboard 3 --- Fine and Payment Tracking

**Purpose:** Track the administrative status of fines/notices after they
have been officially issued.

### Suggested table

  -----------------------------------------------------------------------
  Field                               Description
  ----------------------------------- -----------------------------------
  Fine record ID                      Unique internal record

  Violation ID                        Link to the approved violation

  Official notice number              Department-issued reference

  Amount                              Amount from the official
                                      notice/system

  Issue date                          Official issue date

  Due date                            Due date, if provided

  Payment status                      Pending, paid, overdue, disputed,
                                      cancelled, partially paid

  Paid amount                         Confirmed amount received

  Payment date                        Confirmed payment date

  Payment reference                   Official transaction/reference ID

  Reconciliation source               Official payment API, department
                                      record, or authorized manual
                                      confirmation

  Last checked                        Last successful status verification

  Updated by                          Authorized user/system process
  -----------------------------------------------------------------------

### Status definitions

-   **Pending:** Notice issued but no confirmed payment is recorded.
-   **Paid:** Payment is confirmed by the official payment source or
    authorized reconciliation process.
-   **Overdue:** Due date has passed and the official record still shows
    an unpaid balance.
-   **Partially Paid:** A partial payment is confirmed and a balance
    remains, if the department workflow supports this state.
-   **Disputed:** The recipient has raised a dispute or the case is
    under review.
-   **Cancelled:** The official authority has cancelled the notice.

### Payment status must be authoritative

Do not mark a fine as paid merely because a user clicks a button or
uploads an unverified screenshot. Use an official payment gateway
callback/API or a verified department record. If the prototype does not
have that integration, label the status **Manually Recorded --- Awaiting
Verification**.

### Dashboard summaries

-   Total notices issued.
-   Confirmed paid notices.
-   Pending notices.
-   Overdue notices.
-   Disputed/cancelled notices.
-   Total amount issued.
-   Total amount confirmed received.
-   Outstanding balance, calculated only from authoritative records.

------------------------------------------------------------------------

# 6. Technical Architecture

## 6.1 Recommended stack

  -----------------------------------------------------------------------
  Layer                   Recommended technology  Responsibility
  ----------------------- ----------------------- -----------------------
  Video processing        OpenCV, FFmpeg          Read videos, extract
                                                  frames, timestamps,
                                                  encode output

  Vehicle detection       Ultralytics YOLO /      Detect vehicle bounding
                          PyTorch                 boxes and classes

  Tracking                ByteTrack baseline;     Maintain track IDs
                          BoT-SORT comparison     across frames

  Plate detection         YOLO custom plate       Locate number-plate
                          detector                region

  OCR                     PaddleOCR baseline      Read plate characters
                                                  and confidence

  Speed estimation        OpenCV calibration,     Convert image movement
                          homography, NumPy       into road-plane
                                                  distance

  Analytics               Pandas, scikit-learn,   Vehicle counts, traffic
                          optionally XGBoost      density, congestion
                                                  analysis

  Backend                 FastAPI                 Upload, processing
                                                  jobs, case APIs,
                                                  authorization

  Initial dashboard       Streamlit               Prototype dashboards
                                                  and review workflow

  Database                SQLite initially;       Store observations,
                          PostgreSQL later        cases, users, notices,
                                                  payments

  ORM/migrations          SQLAlchemy, Alembic     Database access and
                          (optional)              schema evolution

  PDF reports             ReportLab               Generate
                                                  complaint/violation
                                                  report drafts

  Testing                 pytest                  Unit and integration
                                                  tests

  Version control         Git, GitHub             Source history and
                                                  collaboration

  Experiments/training    Google Colab            GPU-backed notebooks
                                                  and model experiments
  -----------------------------------------------------------------------

Use one main deep-learning framework for the project. PyTorch is a
natural fit with the proposed YOLO workflow. TensorFlow is optional, not
a required second framework.

## 6.2 High-level services

``` text
Frontend / Streamlit
        |
        v
FastAPI application
        |
        +---- Authentication and role permissions
        |
        +---- Video upload and processing jobs
        |
        +---- Vehicle observations API
        |
        +---- Violation review API
        |
        +---- Authorized vehicle lookup adapter
        |
        +---- PDF report service
        |
        +---- Fine/payment reconciliation adapter
        |
        v
Database + protected evidence storage
        |
        +---- Video and image evidence
        +---- Observation records
        +---- Violation cases
        +---- API audit records
        +---- Notices and payment records
```

For a first prototype, processing can run as a background task or a
separate Python worker. For larger workloads, use a job queue and worker
process rather than keeping a long video-processing request open.

------------------------------------------------------------------------

# 7. Computer Vision Pipeline

## 7.1 Video ingestion

For every video, store:

-   Original filename and a generated video ID.
-   File size, codec, resolution, FPS, frame count, and duration.
-   Upload/ingestion time.
-   Camera ID or source label.
-   Camera calibration profile ID, if known.
-   File hash for integrity checking.
-   Processing status and error details.

Validate file type and size. Do not trust the filename extension alone.

## 7.2 Vehicle detection

Use a pretrained YOLO model as the initial baseline. It returns bounding
boxes, class IDs, and confidence values.

Important limitation: a standard COCO-trained model may not recognize
Indian auto-rickshaws as a distinct class. For reliable category
reporting, prepare an appropriately licensed dataset with Indian road
scenes and fine-tune a model for the project's required classes.

Initial class list:

-   car
-   motorcycle
-   bus
-   truck
-   auto-rickshaw
-   other/unknown vehicle

Do not assume that every model uses the same class IDs. Map model class
IDs to the project's own class names in configuration.

## 7.3 Vehicle tracking

Detection answers: **What objects are visible in this frame?**

Tracking answers: **Which detection in this frame belongs to an object
seen in earlier frames?**

Start with ByteTrack. Compare BoT-SORT when camera motion, occlusion, or
difficult tracking conditions make it useful. A track ID is a temporary
session-level identity, not a permanent registration identity.

Record:

-   video/session ID
-   tracker ID
-   frame number
-   timestamp
-   bounding box
-   detected class
-   detection confidence
-   track confidence/status where available

## 7.4 Number-plate detection and OCR

Recommended two-stage design:

1.  Detect the vehicle.
2.  Detect the plate region within or near the vehicle crop.
3.  Crop the plate with a small safe margin.
4.  Preprocess the crop if helpful: resize, contrast adjustment,
    denoising, perspective correction.
5.  Run OCR.
6.  Store raw OCR text, normalized candidate text, character-level or
    overall confidence if available, and the plate crop.
7.  Apply format checks as validation hints, not as proof that the OCR
    is correct.
8.  Send uncertain cases to human review.

Preserve the original crop and raw OCR output. Never silently replace
`0` with `O`, `1` with `I`, or other ambiguous characters. A corrected
value should be stored separately with reviewer ID, timestamp, and
reason.

## 7.5 Speed estimation --- critical requirement

A video does not contain real-world road distance by default. Pixel
movement alone cannot produce trustworthy km/h.

### Fixed-camera approach

For each camera view:

1.  Identify a suitable road-plane region.
2.  Obtain real-world measurements for known points on the road.
3.  Mark corresponding image points.
4.  Estimate a homography from image coordinates to road-plane
    coordinates.
5.  For each tracked vehicle, use a consistent road-contact reference
    point, often the bottom-center of its bounding box.
6.  Transform that point to road-plane coordinates.
7.  Calculate displacement over elapsed time.
8.  Convert metres/second to km/h.
9.  Smooth estimates and reject implausible jumps.
10. Record calibration version and uncertainty/quality indicators with
    each speed estimate.

Formula:

``` text
distance_m = distance between calibrated road-plane positions
time_s     = elapsed time between those positions
speed_mps  = distance_m / time_s
speed_kmph = speed_mps * 3.6
```

### Calibration must be camera-specific

Different camera positions, heights, angles, zoom settings, and road
geometry require separate calibration profiles. Never reuse one camera's
calibration for a different view without validating it.

### Moving-camera footage

A moving camera changes the image coordinate system. Tracking
compensation alone does not provide metric speed. Moving-camera speed
estimation requires a validated combination of camera-motion
estimation/stabilization, road geometry, scale reference, and
timestamps. Treat this as an advanced research phase. If reliable metric
calibration is unavailable, show **Speed unavailable / calibration
required** rather than presenting an unreliable km/h value.

### Speed quality checks

Store a speed estimate only if:

-   calibration exists and is valid for the camera;
-   enough track observations are available;
-   the reference point is sufficiently visible;
-   timestamps are valid;
-   the estimate is not an implausible outlier;
-   smoothing and quality checks pass.

For legal or enforcement use, the measurement method, calibration,
uncertainty, camera installation, evidence integrity, and approval
process must be validated by the competent authority. A student
prototype is not automatically an approved speed-enforcement device.

------------------------------------------------------------------------

# 8. Database Design

Use relational tables and stable internal IDs. The following is a
starting schema, not a substitute for the department's official data
model.

## 8.1 Core tables

### `users`

-   `id`
-   `name`
-   `email`
-   `password_hash` or external identity-provider subject
-   `role`
-   `is_active`
-   `created_at`

Roles may include `admin`, `reviewer`, `officer`, and `read_only`. Apply
least privilege.

### `cameras`

-   `id`
-   `camera_name`
-   `location_label`
-   `road_segment`
-   `camera_type` (`fixed`, `moving`, `uploaded_video`)
-   `is_active`
-   `created_at`

Avoid storing precise camera-location details in public demo data.

### `calibration_profiles`

-   `id`
-   `camera_id`
-   `version`
-   `method`
-   `image_points`
-   `road_plane_points`
-   `scale/reference details`
-   `valid_from`
-   `validated_by`
-   `validation_status`
-   `created_at`

Store calibration in a structured, versioned format. The exact fields
will depend on the chosen calibration method.

### `videos`

-   `id`
-   `camera_id`
-   `filename`
-   `storage_path`
-   `file_hash`
-   `fps`
-   `frame_width`
-   `frame_height`
-   `frame_count`
-   `duration_seconds`
-   `uploaded_at`
-   `processing_status`

### `vehicle_observations`

-   `id`
-   `video_id`
-   `camera_id`
-   `track_id`
-   `vehicle_class`
-   `first_seen_timestamp`
-   `last_seen_timestamp`
-   `plate_raw_text`
-   `plate_reviewed_text`
-   `plate_confidence`
-   `estimated_speed_kmph` (nullable)
-   `speed_quality_status`
-   `calibration_profile_id` (nullable)
-   `evidence_image_path`
-   `plate_crop_path`
-   `review_status`
-   `created_at`

Use a uniqueness rule such as `(video_id, track_id)` for one track
summary, while optionally storing per-frame track observations in a
separate table.

### `track_observations` (optional but useful)

-   `id`
-   `video_id`
-   `track_id`
-   `frame_number`
-   `timestamp_seconds`
-   `bbox_x1`
-   `bbox_y1`
-   `bbox_x2`
-   `bbox_y2`
-   `class_id`
-   `confidence`

This table supports re-analysis, plotting trajectories, and debugging
speed estimates.

### `violations`

-   `id`
-   `observation_id`
-   `speed_kmph`
-   `speed_limit_kmph`
-   `excess_speed_kmph`
-   `event_timestamp`
-   `evidence_path`
-   `calibration_profile_id`
-   `measurement_quality`
-   `review_status`
-   `reviewed_by`
-   `reviewed_at`
-   `review_notes`
-   `created_at`

### `vehicle_registry_lookups`

Store only what the authorized API contract permits.

-   `id`
-   `violation_id`
-   `plate_submitted`
-   `requesting_user_id`
-   `provider_name`
-   `provider_reference`
-   `request_timestamp`
-   `response_timestamp`
-   `response_status`
-   `registered_owner_name` (restricted, nullable)
-   `permitted_vehicle_fields` (restricted structured data)
-   `access_audit_reference`

Do not store API credentials or unnecessary personal information in this
table.

### `notices`

-   `id`
-   `violation_id`
-   `official_notice_number`
-   `notice_type`
-   `amount`
-   `currency`
-   `issued_at`
-   `due_at`
-   `notice_status`
-   `pdf_path`
-   `approved_by`
-   `created_at`

### `payments`

-   `id`
-   `notice_id`
-   `amount`
-   `payment_status`
-   `payment_reference`
-   `payment_provider`
-   `paid_at`
-   `reconciled_at`
-   `reconciliation_source`
-   `recorded_by`

### `audit_logs`

-   `id`
-   `user_id`
-   `action`
-   `resource_type`
-   `resource_id`
-   `timestamp`
-   `outcome`
-   `reason`

Audit sensitive actions such as owner-data lookup, owner-data viewing,
complaint approval, notice issue, payment-status change, and export.

------------------------------------------------------------------------

# 9. API Design (FastAPI)

Example endpoint plan:

  -----------------------------------------------------------------------------------------
  Method                  Endpoint                                 Purpose
  ----------------------- ---------------------------------------- ------------------------
  POST                    `/api/videos`                            Upload a video

  POST                    `/api/videos/{video_id}/process`         Start processing

  GET                     `/api/videos/{video_id}/status`          Processing status

  GET                     `/api/observations`                      Search/filter vehicle
                                                                   observations

  GET                     `/api/observations/{id}`                 Observation details

  GET                     `/api/violations`                        List potential/approved
                                                                   cases

  GET                     `/api/violations/{id}`                   Case details

  POST                    `/api/violations/{id}/review`            Approve/reject/request
                                                                   review

  POST                    `/api/violations/{id}/registry-lookup`   Authorized registry
                                                                   lookup

  POST                    `/api/violations/{id}/complaint-draft`   Generate complaint PDF
                                                                   draft

  POST                    `/api/notices/{id}/issue`                Record official issue
                                                                   reference after approval

  GET                     `/api/notices`                           Search notices

  GET                     `/api/payments`                          Search payment records

  POST                    `/api/payments/reconcile`                Reconcile from approved
                                                                   source

  GET                     `/api/dashboard/summary`                 Dashboard aggregate
                                                                   metrics
  -----------------------------------------------------------------------------------------

These are proposed internal routes, not real government API endpoints.
The department API must be integrated using its actual documentation and
authorization contract.

## API security

-   Authenticate every user.
-   Enforce role permissions on the server, not only by hiding frontend
    buttons.
-   Validate every request using Pydantic schemas.
-   Rate-limit sensitive lookup endpoints.
-   Keep credentials in environment variables or a secrets manager.
-   Never commit `.env`, API tokens, passwords, or real personal data.
-   Use HTTPS in deployment.
-   Log access to sensitive resources.
-   Return only fields the user's role is allowed to view.

------------------------------------------------------------------------

# 10. Complaint PDF / Violation Report

The system should generate a **draft evidence report** for review. The
official authority determines the legally required notice/complaint
format.

## Suggested PDF sections

1.  Report title and generated report ID.
2.  Case/violation ID.
3.  Camera ID and road/location label.
4.  Event date and timestamp, including timezone.
5.  Vehicle category.
6.  Plate reading, OCR confidence, and review status.
7.  Estimated speed and configured speed limit.
8.  Measurement method and calibration-profile reference.
9.  Measurement-quality status or uncertainty statement.
10. Evidence frame with visible vehicle.
11. Plate crop, if readable.
12. Processed-video reference and source-file hash.
13. Registered-owner information, only if returned by the authorized
    source and permitted in the official document.
14. Department API source/reference and lookup timestamp, where
    permitted.
15. Reviewer name/ID and approval timestamp.
16. Notice/complaint reference, once officially issued.
17. Disclaimer and review/appeal instructions as specified by the
    authority.

### PDF integrity

-   Clearly label drafts as `DRAFT — NOT ISSUED`.
-   Do not make an AI-generated PDF look like an official government
    notice unless the authority has approved the template and issuance
    process.
-   Preserve the original evidence separately from annotated images.
-   Include source references and timestamps.
-   Use a file hash or other approved integrity mechanism to detect
    accidental evidence changes.
-   Record who generated, reviewed, and approved the report.

------------------------------------------------------------------------

# 11. Dataset and Data Collection Strategy

There is no single dataset that will automatically train the entire
system. Treat these as separate tasks:

  -----------------------------------------------------------------------
  Task                                Data required
  ----------------------------------- -----------------------------------
  Vehicle detection                   Road images/video with vehicle
                                      bounding boxes and class labels

  Indian vehicle categories           Images with cars, motorcycles,
                                      buses, trucks, and auto-rickshaws
                                      labelled consistently

  Tracking                            Video sequences with consistent
                                      object IDs

  Number-plate detection              Images with plate bounding boxes

  Plate OCR                           Plate crops with verified
                                      character-level labels

  Speed estimation                    Videos with camera calibration and
                                      independently measured ground-truth
                                      speeds

  Congestion prediction               Time-indexed traffic
                                      counts/speeds/density with future
                                      target labels
  -----------------------------------------------------------------------

Potential research starting points include AI City Challenge traffic
data, UA-DETRAC, and appropriately licensed Indian vehicle/number-plate
datasets. Verify each dataset's current availability, licence, permitted
use, annotation format, and suitability before downloading or publishing
results. Some datasets are not Indian and may not represent local
number-plate styles or auto-rickshaws.

### Dataset hygiene

-   Maintain a dataset manifest with source, licence, download date, and
    intended use.
-   Split by video/camera/location where possible, not by randomly
    splitting near-identical frames.
-   Avoid leakage between train and test sets.
-   Do not upload private traffic videos or real number plates to a
    public repository without authorization.
-   Use synthetic/anonymized data for public demos.
-   Keep a separate dataset for speed ground-truth validation.

------------------------------------------------------------------------

# 12. Model Evaluation and Testing

Never claim an accuracy figure until it has been measured on a
documented test set.

  -----------------------------------------------------------------------
  Component                           Useful metrics
  ----------------------------------- -----------------------------------
  Vehicle detector                    Precision, recall, mAP@50,
                                      mAP@50:95

  Vehicle tracker                     IDF1, HOTA, ID switches, track
                                      fragmentation

  Plate detector                      Precision, recall, mAP

  OCR                                 Exact plate accuracy, character
                                      error rate, confidence calibration

  Speed estimation                    MAE/RMSE in km/h against measured
                                      ground truth; error by speed range

  Congestion prediction               MAE/RMSE or suitable classification
                                      metrics

  System                              Processing FPS, end-to-end latency,
                                      failed-job rate, memory use
  -----------------------------------------------------------------------

Test under:

-   Daylight and night.
-   Rain, glare, shadows, and low contrast.
-   Heavy and light traffic.
-   Occlusion and overlapping vehicles.
-   Different vehicle sizes and camera elevations.
-   Different road angles and camera resolutions.
-   Dirty, tilted, damaged, or partially obscured plates.
-   Different video frame rates.
-   Camera vibration or camera movement.

For speed measurement, report error by camera/calibration profile. A
good detector does not automatically imply an accurate speed estimate.

------------------------------------------------------------------------

# 13. Traffic Analytics and Prediction

After reliable observations are collected, aggregate them into time
windows, such as one-minute or five-minute intervals.

Potential features:

-   vehicle count per time window;
-   count by vehicle class;
-   average and median speed;
-   proportion of vehicles below a speed threshold;
-   estimated road occupancy/density;
-   lane-wise counts, if lane detection is implemented;
-   time of day and day of week;
-   recent traffic measurements.

Start with descriptive analytics and simple baselines. Then evaluate
models such as Random Forest or XGBoost for short-term
traffic-density/congestion prediction. Consider LSTM only if the dataset
has enough sequential observations and a baseline comparison justifies
it.

Do not mix the prediction output with enforcement evidence. A congestion
prediction is not a traffic violation.

------------------------------------------------------------------------

# 14. Development Environment and Workflow

## Recommended split

-   **Google Colab:** Main computer-vision experiments and GPU-backed
    model training.
-   **VS Code:** Python modules, FastAPI, database, tests, and Git.
-   **Local JupyterLab:** Optional for smaller experiments.
-   **Streamlit:** First working dashboard.
-   **Antigravity or another UI assistant:** Optional final frontend
    polish only, after the backend APIs and data contracts are stable.

Google Colab is a hosted Jupyter notebook environment. A `.ipynb` file
is a notebook format and can be opened in Colab or JupyterLab.

Given a laptop with 8 GB RAM and no confirmed dedicated GPU, avoid
training large models locally. Use Colab for training and keep local
inference experiments small.

## Python environment

Create a project-specific virtual environment in VS Code. Do not install
every project dependency globally. Keep separate requirements for
experimentation and production if necessary. Pin tested package versions
once the pipeline is stable.

------------------------------------------------------------------------

# 15. Suggested Project Folder Structure

Create the repository gradually. Do not build every file before the
corresponding module is understood.

``` text
AI-TrafficGuard/
├── README.md
├── PROJECT_GUIDE.md
├── requirements.txt
├── .env.example
├── .gitignore
├── notebooks/
│   ├── 01_video_processing.ipynb
│   ├── 02_vehicle_detection.ipynb
│   ├── 03_custom_training.ipynb
│   ├── 04_vehicle_tracking.ipynb
│   ├── 05_camera_calibration.ipynb
│   ├── 06_speed_estimation.ipynb
│   ├── 07_number_plate_detection.ipynb
│   ├── 08_ocr.ipynb
│   └── 09_traffic_analytics.ipynb
├── src/
│   └── trafficguard/
│       ├── video/
│       ├── detection/
│       ├── tracking/
│       ├── calibration/
│       ├── speed/
│       ├── plates/
│       ├── ocr/
│       ├── violations/
│       ├── registry/
│       ├── payments/
│       ├── analytics/
│       └── reports/
├── backend/
│   ├── main.py
│   ├── api/
│   ├── schemas/
│   ├── services/
│   └── security/
├── dashboard/
│   ├── vehicle_dashboard.py
│   ├── violation_dashboard.py
│   └── payment_dashboard.py
├── database/
│   ├── models.py
│   └── migrations/
├── tests/
│   ├── test_video.py
│   ├── test_speed.py
│   ├── test_ocr_validation.py
│   ├── test_violations.py
│   └── test_payments.py
├── models/
├── datasets/
├── storage/
│   ├── uploads/
│   ├── evidence/
│   └── reports/
└── docs/
    ├── architecture.md
    ├── data_dictionary.md
    ├── api_contracts.md
    └── evaluation.md
```

Do not commit large raw datasets, traffic videos, generated evidence,
API credentials, database files containing personal information, or
model weights unnecessarily. Use `.gitignore`, external storage, and Git
LFS where appropriate. Public repositories should contain only data and
examples that are licensed and safe to share.

------------------------------------------------------------------------

# 16. Implementation Roadmap

The following is a realistic learning/build sequence. The time estimates
are targets, not guarantees. Dataset annotation, calibration, and
authorized API access can take longer.

## Phase 0 --- Project setup and requirements

-   Finalize supported vehicle classes.
-   Define fixed-camera prototype conditions.
-   Create repository and virtual environment.
-   Create the first notebook.
-   Select a legally usable sample video.
-   Define the initial database fields and evaluation plan.

**Deliverable:** Repository, project guide, sample video, and working
environment.

## Phase 1 --- Video processing

-   Read a video using OpenCV.
-   Inspect FPS, frame count, dimensions, and duration.
-   Extract and display frames.
-   Draw test bounding boxes.
-   Write an output video.
-   Preserve timestamps and video metadata.

**Deliverable:** Video-processing notebook and annotated sample video.

## Phase 2 --- Vehicle detection

-   Run a pretrained YOLO baseline.
-   Understand boxes, confidence, class IDs, and thresholds.
-   Count vehicles by class.
-   Review false positives and missed vehicles.
-   Collect/label local vehicle images for missing classes, especially
    auto-rickshaws.
-   Fine-tune and evaluate a custom model if necessary.

**Deliverable:** Detection notebook, sample detections, and evaluation
results.

## Phase 3 --- Vehicle tracking

-   Run ByteTrack.
-   Display stable track IDs.
-   Inspect ID switches and track fragmentation.
-   Compare BoT-SORT under selected conditions.
-   Save track histories.

**Deliverable:** Tracked video and structured track observations.

## Phase 4 --- Camera calibration and speed estimation

-   Begin with one fixed camera.
-   Measure known road points.
-   Estimate and validate a homography.
-   Convert tracked road-contact points to road-plane coordinates.
-   Calculate speed using elapsed timestamps.
-   Smooth estimates and detect outliers.
-   Compare against independently measured ground truth.

**Deliverable:** Calibration profile, speed-estimation module, and error
report.

## Phase 5 --- Number-plate detection and OCR

-   Detect plate regions.
-   Crop and preprocess plate images.
-   Run OCR.
-   Save raw text and confidence.
-   Build a review interface for uncertain readings.
-   Test on varied plate conditions.

**Deliverable:** Plate/OCR notebook and verified observation records.

## Phase 6 --- Vehicle Monitoring Dashboard

-   Create the observations database.
-   Build searchable vehicle records.
-   Add filters and evidence viewing.
-   Show processed video and vehicle counts.
-   Add export for permitted data.

**Deliverable:** Dashboard 1.

## Phase 7 --- Overspeeding and review workflow

-   Apply speed-limit rules by road/camera and, if required, vehicle
    class.
-   Create potential violation records.
-   Add calibration and evidence-quality checks.
-   Build reviewer approve/reject/request-review workflow.
-   Keep an audit history.

**Deliverable:** Overspeeding case workflow.

## Phase 8 --- Authorized registry integration and PDF drafts

-   Obtain official API authorization and documentation.
-   Build a provider adapter against the official sandbox.
-   Secure credentials and implement role permissions.
-   Store lookup audit records.
-   Generate draft complaint/evidence PDFs.
-   Require officer review and official issue workflow.

**Deliverable:** Authorized lookup integration (if access is granted)
and PDF report drafts. Without access, demonstrate with synthetic data
and a mock adapter clearly labelled as a simulation.

## Phase 9 --- Fine and payment tracking

-   Create notice and payment tables.
-   Connect to an official payment/department source if authorized.
-   Implement reconciliation and status transitions.
-   Add paid, pending, overdue, disputed, cancelled, and partially paid
    states as supported.
-   Prevent unverified manual changes from being presented as confirmed
    payments.

**Deliverable:** Dashboard 3 and payment ledger.

## Phase 10 --- Final integration and validation

-   Integrate the three dashboards.
-   Test access control and audit logging.
-   Test failure cases and incomplete data.
-   Validate speed and OCR performance.
-   Test on multiple camera profiles.
-   Document known limitations.
-   Prepare a reproducible demo and final report.

**Deliverable:** Integrated prototype, test results, documentation, and
demonstration.

------------------------------------------------------------------------

# 17. Notebook-by-Notebook Learning Plan

Start with this sequence:

1.  `01_video_processing.ipynb` --- OpenCV, frames, FPS, timestamps,
    output video.
2.  `02_vehicle_detection.ipynb` --- YOLO inference, bounding boxes,
    class mapping.
3.  `03_custom_training.ipynb` --- Dataset preparation, annotation
    format, fine-tuning.
4.  `04_vehicle_tracking.ipynb` --- ByteTrack/BoT-SORT, track IDs,
    trajectories.
5.  `05_camera_calibration.ipynb` --- Road-plane points and homography.
6.  `06_speed_estimation.ipynb` --- Distance/time, smoothing,
    validation.
7.  `07_number_plate_detection.ipynb` --- Plate detector and crops.
8.  `08_ocr.ipynb` --- OCR, confidence, text validation and review.
9.  `09_traffic_analytics.ipynb` --- Aggregation, baselines, congestion
    prediction.

After a notebook works, move reusable logic into `src/trafficguard/`.
Notebooks are for experimentation; the backend should import tested
Python modules rather than contain the entire system in one notebook.

------------------------------------------------------------------------

# 18. Testing and Acceptance Criteria

The project should not be called complete merely because a video
displays bounding boxes.

## Minimum prototype acceptance criteria

-   [ ] A supported video can be uploaded and validated.
-   [ ] Frames and timestamps are extracted correctly.
-   [ ] Vehicle detections are displayed and class names are mapped
    correctly.
-   [ ] Track IDs persist reasonably while vehicles remain visible.
-   [ ] Auto-rickshaw performance is evaluated separately if that class
    is required.
-   [ ] Plate crops and raw OCR outputs are saved.
-   [ ] Uncertain plate readings are visibly marked for review.
-   [ ] Speed is displayed only for a valid calibration profile.
-   [ ] Speed estimates are evaluated against independent ground truth.
-   [ ] Potential violations link to source observations and evidence.
-   [ ] A reviewer can approve, reject, or request further review.
-   [ ] Registry lookup is disabled unless official authorization and
    credentials exist.
-   [ ] PDF reports are clearly marked as drafts until officially
    approved.
-   [ ] Payment status is based on an authoritative reconciliation
    source or clearly labelled as unverified/manual.
-   [ ] Dashboard 1 lists all vehicle observations.
-   [ ] Dashboard 2 lists potential/approved overspeeding cases.
-   [ ] Dashboard 3 lists notice and payment status.
-   [ ] Sensitive data is access-controlled and audited.
-   [ ] No secrets or personal records are committed to GitHub.

------------------------------------------------------------------------

# 19. Main Risks and Mitigations

  -----------------------------------------------------------------------
  Risk                    Why it matters          Mitigation
  ----------------------- ----------------------- -----------------------
  Incorrect speed from    Can create false        Camera-specific
  pixels                  violation cases         calibration and
                                                  ground-truth validation

  Different camera angles One calibration will    Maintain versioned
                          not fit every view      calibration per camera

  Moving-camera video     Camera motion affects   Treat as advanced;
                          apparent movement       require motion
                                                  compensation and metric
                                                  scale

  OCR errors              One wrong character can Preserve crop/raw text,
                          link the wrong          confidence, and human
                          registration            review

  Auto-rickshaw           Generic models may not  Local labelled data and
  misclassification       have this class         class-specific
                                                  evaluation

  Tracker ID changes      ID is not a permanent   Scope track IDs to
                          vehicle identity        video/session; link
                                                  observations carefully

  API unavailable or      Owner data cannot be    Build an adapter; use
  unauthorized            lawfully retrieved      synthetic demo data
                                                  until access is granted

  Owner is not            Registered owner may    Label owner accurately;
  necessarily driver      not have been driving   follow official process

  False violation         Measurement errors can  Quality gates, reviewer
                          harm people             approval,
                                                  appeal/correction
                                                  process

  Incorrect payment       Could show paid fines   Official reconciliation
  status                  as pending or vice      and audit trail
                          versa                   

  Sensitive data exposure Owner and plate data    Least privilege,
                          can be personal         encryption, retention
                          information             controls, audit logs
  -----------------------------------------------------------------------

------------------------------------------------------------------------

# 20. What Makes This Project Technically Strong

The value of AI TrafficGuard is not simply using YOLO. Its technical
depth comes from combining multiple independently testable systems:

-   Video ingestion and timestamp handling.
-   Vehicle detection and custom class adaptation.
-   Multi-object tracking.
-   Camera calibration and metric speed estimation.
-   Number-plate detection and OCR.
-   Confidence-aware data review.
-   Case lifecycle and evidence management.
-   Secure integration with an authorized external registry.
-   PDF report generation.
-   Fine-payment reconciliation.
-   Traffic analytics and forecasting.
-   Evaluation, auditability, and responsible handling of personal data.

For interviews and project reviews, be prepared to explain why
detection, tracking, OCR, and speed estimation are separate tasks; how
calibration converts image coordinates to road-plane coordinates; how
you measured speed error; how OCR uncertainty is handled; and how the
system prevents an unverified model output from becoming an official
complaint.

------------------------------------------------------------------------

# 21. Immediate Next Step

Do not begin by building all three dashboards or integrating the
government API. First prove the computer-vision pipeline on one
fixed-camera video.

**First milestone:**

1.  Create `01_video_processing.ipynb` in Google Colab.
2.  Install/import OpenCV and NumPy.
3.  Load one legally usable sample traffic video.
4.  Print FPS, frame count, width, height, and duration.
5.  Extract and display several frames.
6.  Write a copy of the video to verify decoding and encoding.

Once this works, proceed to YOLO vehicle detection. Keep the first
milestone small and verifiable.

------------------------------------------------------------------------

# 22. Final Product Definition

When the prototype is mature, the intended system will have three
connected dashboards:

### 1. Vehicle Monitoring Dashboard

All observed vehicles passing through a monitored road, with vehicle
category, plate reading, timestamp, track/session ID, evidence, and
review status.

### 2. Overspeeding and Complaint Dashboard

Potential overspeeding cases with calibrated speed, road limit, excess
speed, timestamp, evidence, review status, and---only where formally
authorized---registered-owner details from the official department API.
It prepares a complaint/evidence PDF draft for authorized approval.

### 3. Fine and Payment Dashboard

Officially issued notices and their reconciled payment status: paid,
pending, overdue, disputed, cancelled, and other states supported by the
authority's process.

All three dashboards share the same case and observation records, so a
vehicle observation can be traced to a reviewed violation, an officially
issued notice, and its verified payment status.

**Build order:** video processing → detection → tracking →
calibration/speed → plate OCR → vehicle dashboard → violation review →
authorized registry integration → PDF drafts → payment reconciliation →
final integration.
