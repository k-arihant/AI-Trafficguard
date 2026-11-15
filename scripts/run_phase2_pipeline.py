"""Phase 2 Pipeline Runner.

Executes and verifies all Phase 2 requirements:
- Loads YOLOv8 vehicle detection model
- Filters vehicle classes (car, motorcycle, bus, truck)
- Processes entire video sequence
- Extracts vehicle bounding boxes, confidences, and road contact points
- Saves detection crops to evidence storage
- Produces annotated detection video with HUD
- Outputs comprehensive vehicle count and confidence metrics report
"""

import sys
import os
from pathlib import Path
from collections import Counter
import cv2

# Add src to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from trafficguard.video import VideoReader, VideoWriter, draw_hud_banner
from trafficguard.detection import VehicleDetector, FrameDetections


def run_phase2(
    input_video: str = "storage/sample_videos/detrac_sample.mp4",
    output_video: str = "storage/sample_videos/detected_traffic_sample.mp4",
    crops_dir: str = "storage/evidence/phase2_detections",
    conf_threshold: float = 0.25,
):
    if not os.path.exists(input_video):
        input_video = "storage/sample_videos/traffic_sample.mp4"
    print("=" * 60)
    print("AI TrafficGuard - Phase 2: Vehicle Detection (YOLOv8)")
    print("=" * 60)

    # 1. Initialize Detector
    print(f"\n[Step 1] Initializing VehicleDetector (model: yolov8n.pt, conf: {conf_threshold})")
    detector = VehicleDetector(model_path="yolov8n.pt", conf_threshold=conf_threshold)
    print(f" -> Active target classes: {detector.class_mapper.target_class_names}")

    # 2. Open Source Video
    print(f"\n[Step 2] Ingesting video: {input_video}")
    reader = VideoReader(input_video, camera_id="CAM-HWY-01")
    meta = reader.metadata
    print(meta.summary())

    crops_path = Path(crops_dir)
    crops_path.mkdir(parents=True, exist_ok=True)

    # 3. Process Video Frames
    print(f"\n[Step 3] Running batch detection on {meta.frame_count} frames...")
    all_detections = []
    class_counter = Counter()
    total_saved_crops = 0

    with VideoWriter(output_video, fps=meta.fps, frame_size=(meta.frame_width, meta.frame_height)) as writer:
        for frame_idx, timestamp_sec, raw_frame in reader.frames():
            # Run detection
            frame_dets: FrameDetections = detector.detect_frame(
                raw_frame, frame_idx=frame_idx, timestamp_sec=timestamp_sec
            )
            all_detections.append(frame_dets)

            # Update class statistics
            for d in frame_dets.detections:
                class_counter[d.class_name] += 1

            # Save a few sample vehicle crops for review/evidence
            if frame_idx in [0, 15, 30] and total_saved_crops < 10:
                for crop_idx, d in enumerate(frame_dets.detections):
                    x1, y1, x2, y2 = d.int_bbox
                    # Clip coordinates to frame bounds
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(meta.frame_width, x2)
                    y2 = min(meta.frame_height, y2)

                    if x2 > x1 and y2 > y1:
                        crop = raw_frame[y1:y2, x1:x2]
                        crop_filename = crops_path / f"veh_f{frame_idx:03d}_{d.class_name}_{crop_idx:02d}.jpg"
                        cv2.imwrite(str(crop_filename), crop)
                        total_saved_crops += 1

            # Annotate frame
            annotated_frame = raw_frame.copy()
            detector.annotate_frame(annotated_frame, frame_dets)
            draw_hud_banner(
                annotated_frame,
                title=f"AI TrafficGuard | Vehicles: {frame_dets.total_count}",
                camera_id=meta.camera_id,
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
            )

            writer.write_frame(annotated_frame)

    reader.close()

    # 4. Generate Analytics and Evaluation Summary
    print("\n" + "=" * 60)
    print("Phase 2 Detection & Analytics Report")
    print("=" * 60)
    total_frames_processed = len(all_detections)
    total_detections = sum(len(f.detections) for f in all_detections)
    avg_per_frame = total_detections / total_frames_processed if total_frames_processed > 0 else 0

    print(f"Total Video Frames Processed: {total_frames_processed}")
    print(f"Total Vehicle Detections:     {total_detections}")
    print(f"Average Vehicles per Frame:   {avg_per_frame:.2f}")
    print("\nVehicle Class Breakdown:")
    for cls_name, count in class_counter.items():
        pct = (count / total_detections * 100) if total_detections > 0 else 0
        print(f" - {cls_name:15s}: {count:5d} ({pct:5.1f}%)")

    print(f"\nAnnotated Video Saved: {output_video}")
    print(f"Evidence Vehicle Crops Saved: {total_saved_crops} in {crops_dir}")
    print("=" * 60)
    print("Phase 2 Execution Completed Successfully!")
    print("=" * 60)


if __name__ == "__main__":
    run_phase2()
