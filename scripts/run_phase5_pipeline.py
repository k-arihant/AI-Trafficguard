"""Phase 5 Pipeline Runner.

Executes and verifies all Phase 5 requirements:
- Vehicle tracking and trajectory extraction
- Two-stage number plate candidate detection within vehicle crops
- Image preprocessing (CLAHE contrast equalization, bilateral denoising, binarization)
- OCR character reading & format validation
- Review status assignment (verified, uncertain, rejected)
- Generation of evidence crops and structured vehicle_observations records for Dashboard 1
"""

import sys
import os
import json
from pathlib import Path
import cv2

# Add src to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from trafficguard.video import VideoReader, VideoWriter, draw_hud_banner, draw_bounding_box
from trafficguard.tracking import VehicleTracker
from trafficguard.plates import PlateOCR, PlateReading, VehiclePlateObservation


def run_phase5(
    input_video: str = "storage/sample_videos/detrac_sample.mp4",
    output_video: str = "storage/sample_videos/ocr_traffic_sample.mp4",
    evidence_dir: str = "storage/evidence/plates",
    output_json: str = "storage/evidence/plate_observations.json",
):
    print("=" * 60)
    print("AI TrafficGuard - Phase 5: Number-Plate Detection & OCR")
    print("=" * 60)

    # 1. Ingest Video & Setup
    print(f"\n[Step 1] Ingesting video: {input_video}")
    reader = VideoReader(input_video, camera_id="CAM-HWY-01")
    meta = reader.metadata
    print(meta.summary())

    out_evidence_path = Path(evidence_dir)
    out_evidence_path.mkdir(parents=True, exist_ok=True)

    # 2. Initialize Tracker & OCR Engine
    print("\n[Step 2] Initializing ByteTrack & PlateOCR Engine...")
    tracker = VehicleTracker(model_path="yolov8n.pt", tracker_type="bytetrack", camera_id=meta.camera_id)
    ocr_engine = PlateOCR(min_confidence=0.50)

    # Cache for tracking best vehicle crops across frames
    best_vehicle_crops = {}  # track_id -> (conf, frame_bgr, bbox, timestamp)
    plate_results = {}       # track_id -> PlateReading

    # 3. Stream Video and Track
    print(f"\n[Step 3] Processing {meta.frame_count} frames, detecting plate candidates...")
    with VideoWriter(output_video, fps=meta.fps, frame_size=(meta.frame_width, meta.frame_height)) as writer:
        for frame_idx, timestamp_sec, raw_frame, frame_tracks in tracker.track_video(reader):
            annotated = raw_frame.copy()

            for vehicle in frame_tracks.active_tracks:
                curr_pt = vehicle.current_point
                if not curr_pt:
                    continue

                # Keep track of highest confidence frame for each vehicle
                t_id = vehicle.track_id
                if t_id not in best_vehicle_crops or curr_pt.confidence > best_vehicle_crops[t_id][0]:
                    best_vehicle_crops[t_id] = (curr_pt.confidence, raw_frame.copy(), curr_pt.int_bbox, timestamp_sec)

                # Annotate vehicle with plate candidate if already extracted
                plate_reading = plate_results.get(t_id)
                if plate_reading and plate_reading.clean_text:
                    status_badge = f"[{plate_reading.review_status.upper()}]"
                    label = f"ID #{t_id} | {plate_reading.clean_text} {status_badge}"
                    box_color = (0, 255, 0) if plate_reading.review_status == "verified" else (0, 165, 255)
                else:
                    label = f"ID #{t_id} | {vehicle.class_name} OCR..."
                    box_color = (220, 220, 220)

                draw_bounding_box(annotated, bbox=curr_pt.int_bbox, label=label, color=box_color, thickness=2)

            draw_hud_banner(
                annotated,
                title="AI TrafficGuard | Plate Recognition & Review",
                camera_id=meta.camera_id,
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
            )
            writer.write_frame(annotated)

    reader.close()

    # 4. Run Plate Detection & OCR on Stable Vehicles
    print("\n[Step 4] Running OCR extraction on tracked vehicle evidence crops...")
    stable_tracks = tracker.get_stable_tracks(min_frames=5)
    observations = []

    for t in stable_tracks:
        t_id = t.track_id
        if t_id not in best_vehicle_crops:
            continue

        conf, best_frame, bbox, ts = best_vehicle_crops[t_id]
        bx1, by1, bx2, by2 = bbox
        bx1, by1 = max(0, bx1), max(0, by1)
        bx2, by2 = min(meta.frame_width, bx2), min(meta.frame_height, by2)

        if bx2 <= bx1 or by2 <= by1:
            continue

        veh_crop = best_frame[by1:by2, bx1:bx2]
        veh_crop_file = str(out_evidence_path / f"veh_track_{t_id:02d}.jpg")
        cv2.imwrite(veh_crop_file, veh_crop)

        plate_crop_file = str(out_evidence_path / f"plate_crop_track_{t_id:02d}.jpg")
        reading = ocr_engine.read_from_vehicle_crop(veh_crop, crop_save_path=plate_crop_file)

        plate_obs = VehiclePlateObservation(
            track_id=t_id,
            video_id=meta.video_id,
            camera_id=meta.camera_id,
            vehicle_class=t.class_name,
            timestamp_sec=ts,
            plate_reading=reading,
            evidence_crop_path=veh_crop_file,
        )
        observations.append(plate_obs)

    # 5. Output Summary Report
    print("\n" + "=" * 60)
    print("Phase 5 Number Plate & OCR Evaluation Report")
    print("=" * 60)
    print(f"Total Stable Vehicles Processed: {len(stable_tracks)}")
    print(f"Vehicle Evidence Crops Saved:    {len(observations)}")

    verified_count = sum(1 for o in observations if o.plate_reading and o.plate_reading.review_status == "verified")
    uncertain_count = sum(1 for o in observations if o.plate_reading and o.plate_reading.review_status == "uncertain")
    rejected_count = sum(1 for o in observations if not o.plate_reading or o.plate_reading.review_status == "rejected")

    print(f"Verified Readings:               {verified_count}")
    print(f"Uncertain Readings (Needs Review):{uncertain_count}")
    print(f"Rejected / Unreadable:           {rejected_count}")

    print("\nSample Vehicle Observations:")
    for obs in observations[:8]:
        r = obs.plate_reading
        plate_str = r.clean_text if r and r.clean_text else "UNREADABLE"
        conf_str = f"{r.confidence:.2f}" if r else "0.00"
        status_str = r.review_status if r else "rejected"
        print(
            f"  Track #{obs.track_id:02d} [{obs.vehicle_class:5s}] | "
            f"Plate: {plate_str:12s} | "
            f"Conf: {conf_str} | "
            f"Status: {status_str}"
        )

    # Save to JSON database ledger
    out_json_path = Path(output_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "video_id": meta.video_id,
                "camera_id": meta.camera_id,
                "total_observations": len(observations),
                "verified_count": verified_count,
                "uncertain_count": uncertain_count,
                "rejected_count": rejected_count,
                "observations": [o.to_observation_record() for o in observations],
            },
            f,
            indent=2,
        )

    print(f"\nAnnotated OCR Video Saved: {output_video}")
    print(f"Observations Ledger Saved: {output_json}")
    print("=" * 60)
    print("Phase 5 Execution Completed Successfully!")
    print("=" * 60)


if __name__ == "__main__":
    run_phase5()
