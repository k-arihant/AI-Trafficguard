"""Phase 4 Pipeline Runner.

Executes and verifies all Phase 4 requirements:
- Ingests camera calibration profile
- Computes planar homography matrix (image pixels -> ground-plane meters)
- Multi-object tracking with ByteTrack
- Real-world metric speed estimation in km/h
- Temporal smoothing, stationary vehicle filtering, and outlier rejection
- Speed limit violation detection against configurable thresholds
- Export of annotated video with speed badges, violation alerts, and measurement zone
- Output of structured violation cases for Dashboard 2
"""

import sys
import os
import json
from pathlib import Path
import cv2

# Add src to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from trafficguard.video import VideoReader, VideoWriter, draw_hud_banner
from trafficguard.calibration import CalibrationProfile, HomographyTransformer
from trafficguard.tracking import VehicleTracker
from trafficguard.speed import SpeedEstimator, SpeedEstimate


def run_phase4(
    input_video: str = "storage/sample_videos/detrac_sample.mp4",
    calibration_file: str = "storage/calibration/camera_highway_01.json",
    output_video: str = "storage/sample_videos/speed_estimated_traffic_sample.mp4",
    output_json: str = "storage/evidence/speed_summary.json",
    speed_limit_kmph: float = 50.0,
):
    print("=" * 60)
    print("AI TrafficGuard - Phase 4: Camera Calibration & Speed Estimation")
    print("=" * 60)

    # 1. Load Calibration Profile & Compute Homography
    print(f"\n[Step 1] Loading Calibration Profile: {calibration_file}")
    profile = CalibrationProfile.load_json(calibration_file)
    transformer = HomographyTransformer(profile)
    print(f" -> Profile ID: {profile.profile_id} ({profile.camera_id})")
    print(f" -> Road segment: {profile.road_width_m}m width x {profile.road_length_m}m length")
    print(f" -> Calibration corners: {len(profile.image_points)} points")

    # 2. Ingest Video
    print(f"\n[Step 2] Ingesting video: {input_video}")
    reader = VideoReader(input_video, camera_id=profile.camera_id)
    meta = reader.metadata
    print(meta.summary())

    # 3. Initialize Tracker & Speed Estimator
    print(f"\n[Step 3] Initializing Tracker & SpeedEstimator (Speed Limit: {speed_limit_kmph} km/h)")
    tracker = VehicleTracker(model_path="yolov8n.pt", tracker_type="bytetrack", camera_id=meta.camera_id)
    estimator = SpeedEstimator(transformer=transformer, min_frames=5, min_duration_sec=0.2)

    # 4. Stream Video, Track, and Estimate Speeds
    print(f"\n[Step 4] Processing {meta.frame_count} frames with homography speed estimation...")
    all_final_estimates = {}
    violations = []

    with VideoWriter(output_video, fps=meta.fps, frame_size=(meta.frame_width, meta.frame_height)) as writer:
        for frame_idx, timestamp_sec, raw_frame, frame_tracks in tracker.track_video(reader):
            # Estimate speeds for all currently active vehicles
            frame_speeds = estimator.estimate_frame_speeds(frame_tracks)
            all_final_estimates.update(frame_speeds)

            # Annotate frame with measurement trap and speed badges
            annotated = raw_frame.copy()
            estimator.annotate_frame_with_speed(
                annotated,
                frame_tracks,
                frame_speeds,
                speed_limit_kmph=speed_limit_kmph,
            )

            # Count current overspeeding events
            active_violations = [
                e for e in frame_speeds.values() if e.is_valid and e.is_overspeeding(speed_limit_kmph)
            ]

            # Top HUD banner
            draw_hud_banner(
                annotated,
                title=f"AI TrafficGuard Speed | Limit: {speed_limit_kmph:.0f} km/h | Alert: {len(active_violations)} over",
                camera_id=meta.camera_id,
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
            )

            writer.write_frame(annotated)

    reader.close()

    # 5. Compile Final Track Speed Records & Violations
    stable_tracks = tracker.get_stable_tracks(min_frames=5)
    valid_speeds = []
    
    for t in stable_tracks:
        est = estimator.estimate_track_speed(t)
        if est.is_valid and est.speed_kmph > 0:
            valid_speeds.append(est)
            if est.is_overspeeding(speed_limit_kmph):
                violations.append(
                    est.to_violation_record(
                        observation_id=f"OBS-{t.track_id:04d}",
                        speed_limit_kmph=speed_limit_kmph,
                        event_timestamp=t.last_seen_sec,
                        evidence_path=f"storage/evidence/violations/viol_track_{t.track_id:02d}.jpg",
                    )
                )

    # 6. Print Structured Report
    print("\n" + "=" * 60)
    print("Phase 4 Speed Estimation & Violation Report")
    print("=" * 60)
    print(f"Total Stable Tracks Analyzed:   {len(stable_tracks)}")
    print(f"Valid Speed Estimates:          {len(valid_speeds)}")
    if valid_speeds:
        speeds_list = [v.speed_kmph for v in valid_speeds]
        print(f"Average Measured Speed:         {sum(speeds_list)/len(speeds_list):.1f} km/h")
        print(f"Min / Max Speed:                {min(speeds_list):.1f} km/h / {max(speeds_list):.1f} km/h")
    print(f"Configured Speed Limit:         {speed_limit_kmph:.1f} km/h")
    print(f"Potential Violations Flagged:   {len(violations)}")

    print("\nSample Track Speed Estimates:")
    for est in valid_speeds[:8]:
        is_viol = " [VIOLATION]" if est.is_overspeeding(speed_limit_kmph) else ""
        print(
            f"  Track #{est.track_id:02d} [{est.class_name:5s}] | "
            f"Speed: {est.speed_kmph:5.1f} km/h ({est.speed_mps:4.1f} m/s) | "
            f"Dist: {est.distance_m:4.1f}m | Time: {est.duration_sec:4.2f}s | "
            f"Quality: {est.quality_status}{is_viol}"
        )

    # Save summary JSON for Dashboard 2
    out_json_path = Path(output_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "camera_id": meta.camera_id,
                "video_id": meta.video_id,
                "calibration_profile_id": profile.profile_id,
                "speed_limit_kmph": speed_limit_kmph,
                "total_valid_estimates": len(valid_speeds),
                "total_violations": len(violations),
                "estimates": [e.to_dict() for e in valid_speeds],
                "violation_records": violations,
            },
            f,
            indent=2,
        )

    print(f"\nAnnotated Speed Video Saved: {output_video}")
    print(f"Speed & Violation JSON Saved: {output_json}")
    print("=" * 60)
    print("Phase 4 Execution Completed Successfully!")
    print("=" * 60)


if __name__ == "__main__":
    run_phase4()
