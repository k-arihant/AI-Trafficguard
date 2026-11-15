"""Phase 1 Pipeline Runner.

Executes and verifies all Phase 1 requirements:
- Video ingestion & decoding
- Metadata extraction & SHA256 integrity hashing
- Frame extraction & sample saving
- Bounding box annotations & HUD overlays
- Video re-encoding and export
"""

import sys
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from trafficguard.video import (
    VideoReader,
    VideoWriter,
    draw_bounding_box,
    draw_hud_banner,
)


def run_phase1(
    input_video: str = "storage/sample_videos/traffic_sample.mp4",
    output_annotated_video: str = "storage/sample_videos/annotated_traffic_sample.mp4",
    sample_frames_dir: str = "storage/evidence/phase1_samples",
):
    print("=" * 60)
    print("AI TrafficGuard - Phase 1: Video Ingestion & Processing")
    print("=" * 60)

    # 1. Open Video & Inspect Metadata
    print(f"\n[Step 1] Opening video: {input_video}")
    reader = VideoReader(input_video, camera_id="CAM-HWY-01")
    meta = reader.metadata

    print("\n--- Video Metadata ---")
    print(meta.summary())
    print("-" * 25)

    # 2. Extract Sample Frames
    sample_indices = [0, min(10, meta.frame_count - 1), min(25, meta.frame_count - 1)]
    print(f"\n[Step 2] Extracting sample frames at indices: {sample_indices}")
    saved_frames = reader.extract_sample_frames(
        sample_indices, output_dir=sample_frames_dir, prefix="sample_frame"
    )
    for p in saved_frames:
        print(f" -> Saved frame: {p}")

    # 3. Annotate Frames and Export Annotated Video
    print(f"\n[Step 3] Processing frames and generating annotated video: {output_annotated_video}")
    with VideoWriter(output_annotated_video, fps=meta.fps, frame_size=(meta.frame_width, meta.frame_height)) as writer:
        for idx, timestamp_sec, frame in reader.frames():
            # Add top HUD overlay
            frame = draw_hud_banner(
                frame,
                title="AI TrafficGuard - Video Ingestion",
                camera_id=meta.camera_id,
                frame_idx=idx,
                timestamp_sec=timestamp_sec,
            )

            # Draw test bounding boxes on simulated objects (demonstrating Phase 1 drawing capability)
            # Box 1: Simulated car
            draw_bounding_box(
                frame,
                bbox=(100 + int(idx * 4.5) % 800, 275, 190 + int(idx * 4.5) % 800, 335),
                label="car [test-box] 0.94",
                color=(0, 255, 0),
                thickness=2,
                fill_alpha=0.15,
            )

            # Box 2: Simulated truck
            draw_bounding_box(
                frame,
                bbox=(40 + int(idx * 3.2) % 750, 415, 220 + int(idx * 3.2) % 750, 490),
                label="truck [test-box] 0.89",
                color=(255, 120, 0),
                thickness=2,
                fill_alpha=0.12,
            )

            writer.write_frame(frame)

    reader.close()

    # 4. Verify Output Video
    print("\n[Step 4] Verifying generated output video...")
    out_reader = VideoReader(output_annotated_video, camera_id="CAM-HWY-01")
    out_meta = out_reader.metadata
    print(f" -> Output video frames written: {out_meta.frame_count}")
    print(f" -> Output video duration: {out_meta.duration_seconds:.2f}s")
    print(f" -> Output video file size: {out_meta.file_size_mb} MB")
    print(f" -> Output video SHA256: {out_meta.file_hash[:16]}...")
    out_reader.close()

    print("\n" + "=" * 60)
    print("Phase 1 Execution Completed Successfully!")
    print("=" * 60)


if __name__ == "__main__":
    run_phase1()
