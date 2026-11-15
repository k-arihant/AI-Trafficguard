"""Utility script to generate a synthetic traffic sample video for testing."""

from pathlib import Path
import cv2
import numpy as np


def generate_synthetic_traffic_video(
    output_path: str = "storage/sample_videos/traffic_sample.mp4",
    num_frames: int = 60,
    fps: int = 20,
    width: int = 960,
    height: int = 540,
) -> str:
    """Generate a clean synthetic road traffic video with simulated moving vehicles.

    Args:
        output_path: Where to save the generated MP4 video.
        num_frames: Total frames to produce (e.g. 60 frames @ 20 FPS = 3.0s).
        fps: Frame rate.
        width: Frame width.
        height: Frame height.

    Returns:
        Absolute path to the created video.
    """
    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_file), fourcc, float(fps), (width, height))

    # Vehicle simulated trajectories: (color, width, height, start_x, start_y, vx, vy)
    vehicles = [
        {"color": (210, 45, 30), "w": 90, "h": 55, "x": 100, "y": 280, "vx": 4.5, "vy": 0.2, "name": "car_blue"},
        {"color": (30, 180, 40), "w": 85, "h": 50, "x": 260, "y": 360, "vx": 5.8, "vy": 0.1, "name": "car_green"},
        {"color": (40, 50, 220), "w": 180, "h": 70, "x": 40, "y": 420, "vx": 3.2, "vy": 0.0, "name": "truck_red"},
        {"color": (220, 220, 220), "w": 80, "h": 48, "x": 550, "y": 240, "vx": 6.2, "vy": 0.3, "name": "car_white"},
    ]

    for frame_idx in range(num_frames):
        # 1. Background: Sky and road
        frame = np.full((height, width, 3), (120, 150, 130), dtype=np.uint8)  # Grass/scenery
        
        # Sky
        frame[0:150, :] = (210, 190, 150)
        
        # Road asphalt (trapezoid perspective or wide road strip)
        road_pts = np.array([
            [150, 180],
            [width - 150, 180],
            [width + 100, height],
            [-100, height]
        ], np.int32)
        cv2.fillPoly(frame, [road_pts], (50, 50, 50))

        # Lane dividers
        for lane_y in [250, 340, 430]:
            dash_offset = (frame_idx * 4) % 40
            for x in range(0, width, 40):
                x_start = x - dash_offset
                if 0 <= x_start < width:
                    cv2.line(frame, (x_start, lane_y), (min(x_start + 20, width), lane_y), (220, 220, 220), 2)

        # 2. Draw vehicles
        for v in vehicles:
            curr_x = int(v["x"] + v["vx"] * frame_idx) % (width + 200) - 100
            curr_y = int(v["y"] + v["vy"] * frame_idx)
            
            # Car body
            cv2.rectangle(
                frame,
                (curr_x, curr_y),
                (curr_x + v["w"], curr_y + v["h"]),
                v["color"],
                -1
            )
            cv2.rectangle(
                frame,
                (curr_x, curr_y),
                (curr_x + v["w"], curr_y + v["h"]),
                (0, 0, 0),
                2
            )

            # Windshield / windows
            cv2.rectangle(
                frame,
                (curr_x + 15, curr_y + 8),
                (curr_x + v["w"] - 15, curr_y + v["h"] - 20),
                (90, 90, 90),
                -1
            )

            # Wheels
            wheel_radius = 6
            cv2.circle(frame, (curr_x + 18, curr_y + v["h"]), wheel_radius, (20, 20, 20), -1)
            cv2.circle(frame, (curr_x + v["w"] - 18, curr_y + v["h"]), wheel_radius, (20, 20, 20), -1)

            # License plate simulation
            cv2.rectangle(
                frame,
                (curr_x + v["w"] // 2 - 14, curr_y + v["h"] - 12),
                (curr_x + v["w"] // 2 + 14, curr_y + v["h"] - 2),
                (255, 255, 255),
                -1
            )
            cv2.rectangle(
                frame,
                (curr_x + v["w"] // 2 - 14, curr_y + v["h"] - 12),
                (curr_x + v["w"] // 2 + 14, curr_y + v["h"] - 2),
                (0, 0, 0),
                1
            )

        writer.write(frame)

    writer.release()
    return str(out_file)


if __name__ == "__main__":
    path = generate_synthetic_traffic_video()
    print(f"Synthetic traffic video generated at: {path}")
