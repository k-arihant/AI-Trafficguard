"""Phase 3 Pipeline Runner.

Executes and verifies all Phase 3 requirements:
- Multi-object tracking with ByteTrack
- Persistent track ID assignment across frames
- Continuous road-contact trajectory trail drawing
- Track stability filtering (rejecting short-lived noise)
- Generation of structured vehicle_observations records matching database schema
- Export of tracked video with trajectory trails and HUD
"""

import sys
import os
import json
from pathlib import Path
from collections import Counter
import cv2

# Add src to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from trafficguard.video import VideoReader, VideoWriter, draw_hud_banner
from trafficguard.tracking import VehicleTracker, TrackedVehicle


def run_phase3(
    input_video: str = "storage/sample_videos/detrac_sample.mp4",
    output_video: str = "storage/sample_videos/tracked_traffic_sample.mp4",
    output_json: str = "storage/evidence/tracking_summary.json",
    tracker_type: str = "bytetrack",
    conf_threshold: float = 0.25,
):
    print("=" * 60)
    print(f"AI TrafficGuard - Phase 3: Vehicle Tracking ({tracker_type.upper()})")
    print("=" * 60)

    # 1. Ingest Video
    print(f"\n[Step 1] Ingesting video: {input_video}")
    if not os.path.exists(input_video):
        input_video = "storage/sample_videos/traffic_sample.mp4"

    reader = VideoReader(input_video, camera_id="CAM-HWY-01")
    meta = reader.metadata
    print(meta.summary())

    # 2. Initialize Tracker
    print(f"\n[Step 2] Initializing VehicleTracker ({tracker_type}, conf: {conf_threshold})")
    tracker = VehicleTracker(
        model_path="yolov8n.pt",
        tracker_type=tracker_type,
        conf_threshold=conf_threshold,
        camera_id=meta.camera_id,
    )

    # 3. Stream Video and Track
    print(f"\n[Step 3] Tracking vehicles across {meta.frame_count} frames...")
    active_counts = []

    with VideoWriter(output_video, fps=meta.fps, frame_size=(meta.frame_width, meta.frame_height)) as writer:
        for frame_idx, timestamp_sec, raw_frame, frame_tracks in tracker.track_video(reader):
            active_counts.append(frame_tracks.total_active)

            # Annotate frame with bounding boxes, Track IDs, and trajectory trails
            annotated = raw_frame.copy()
            tracker.annotate_frame(annotated, frame_tracks, draw_trails=True, max_trail_len=30)

            # Top HUD banner
            draw_hud_banner(
                annotated,
                title=f"AI TrafficGuard Tracking | Active: {frame_tracks.total_active}",
                camera_id=meta.camera_id,
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
            )

            writer.write_frame(annotated)

    reader.close()

    # 4. Analyze Track Results & Form Database Records
    all_tracks = tracker.get_all_tracks()
    stable_tracks = tracker.get_stable_tracks(min_frames=5)

    print("\n" + "=" * 60)
    print("Phase 3 Tracking & Trajectory Analysis Report")
    print("=" * 60)
    print(f"Total Unique Tracks Created:     {len(all_tracks)}")
    print(f"Stable Tracks (>= 5 frames):     {len(stable_tracks)} ({len(stable_tracks)/max(1, len(all_tracks))*100:.1f}%)")
    print(f"Average Active Vehicles/Frame:   {sum(active_counts)/max(1, len(active_counts)):.2f}")

    print("\nSample Track Summaries:")
    for t in stable_tracks[:8]:
        print(
            f"  Track #{t.track_id:02d} [{t.class_name:5s}] | "
            f"Frames: {t.frames_count:2d} | "
            f"Time: {t.first_seen_sec:4.2f}s -> {t.last_seen_sec:4.2f}s | "
            f"Mean Conf: {t.mean_confidence:.2f} | "
            f"Displacement: {t.displacement_pixels():.1f} px"
        )

    # Export structured observation records matching Dashboard 1 / vehicle_observations schema
    observation_records = [t.to_observation_record(video_id=meta.video_id) for t in stable_tracks]
    
    out_json_path = Path(output_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "video_id": meta.video_id,
                "camera_id": meta.camera_id,
                "total_unique_tracks": len(all_tracks),
                "stable_tracks_count": len(stable_tracks),
                "tracks": [t.to_dict() for t in stable_tracks],
                "database_observations": observation_records,
            },
            f,
            indent=2,
        )

    print(f"\nAnnotated Track Video Saved: {output_video}")
    print(f"Tracking Summary JSON Saved:  {output_json}")
    print("=" * 60)
    print("Phase 3 Execution Completed Successfully!")
    print("=" * 60)


if __name__ == "__main__":
    run_phase3()
