"""Multi-object vehicle tracking engine using ByteTrack & BoT-SORT."""

from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple, Set
import cv2
import numpy as np
from ultralytics import YOLO

from .schema import TrackPoint, TrackedVehicle, FrameTracks
from trafficguard.detection.class_mapping import VehicleClassMapper, COCO_VEHICLE_CLASS_IDS
from trafficguard.video.reader import VideoReader
from trafficguard.video.writer import draw_bounding_box


# Color palette for tracks based on track ID hashing
def get_track_color(track_id: int) -> Tuple[int, int, int]:
    """Generate a consistent, visually distinct BGR color for a given track ID."""
    colors = [
        (0, 255, 0),     # Bright Green
        (255, 220, 0),   # Sky Blue / Cyan
        (0, 165, 255),   # Orange
        (255, 50, 180),  # Purple
        (0, 255, 255),   # Yellow
        (50, 200, 255),  # Gold
        (255, 100, 100), # Light Blue
        (100, 255, 150), # Mint
    ]
    return colors[track_id % len(colors)]


class VehicleTracker:
    """Multi-object vehicle tracker maintaining persistent trajectory IDs across frames."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        tracker_type: str = "bytetrack",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.5,
        class_mapper: Optional[VehicleClassMapper] = None,
        camera_id: str = "CAM-01",
        device: Optional[str] = None,
    ):
        """Initialize tracker.

        Args:
            model_path: Path to YOLO weights.
            tracker_type: 'bytetrack' or 'botsort'.
            conf_threshold: Minimum detection confidence.
            iou_threshold: NMS IoU threshold.
            class_mapper: Taxonomy mapper.
            camera_id: ID of the camera source.
            device: 'cpu', 'cuda', etc.
        """
        self.model_path = model_path
        self.tracker_type = tracker_type.lower()
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.class_mapper = class_mapper or VehicleClassMapper()
        self.camera_id = camera_id
        self.device = device

        self.model = YOLO(self.model_path)
        self.tracker_config = f"{self.tracker_type}.yaml"

        # Global repository of all vehicle tracks observed in this session
        self._tracks: Dict[int, TrackedVehicle] = {}

    def reset(self):
        """Reset tracking state for a new video sequence."""
        self._tracks.clear()
        # Re-initialize YOLO predictor tracker state
        if hasattr(self.model, "predictor") and self.model.predictor is not None:
            if hasattr(self.model.predictor, "trackers"):
                self.model.predictor.trackers = None

    def track_frame(
        self,
        frame: np.ndarray,
        frame_idx: int = 0,
        timestamp_sec: float = 0.0,
    ) -> FrameTracks:
        """Process a single frame and update active vehicle tracks.

        Args:
            frame: BGR image.
            frame_idx: Video frame sequence number.
            timestamp_sec: Timestamp in seconds.

        Returns:
            FrameTracks container holding active vehicles in this frame.
        """
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            classes=self.class_mapper.target_class_ids,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )

        active_in_frame: List[TrackedVehicle] = []

        if len(results) > 0 and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes
            ids = boxes.id.int().tolist()
            cls_ids = boxes.cls.int().tolist()
            confs = boxes.conf.tolist()
            xyxys = boxes.xyxy.tolist()

            for track_id, cls_id, conf, xyxy in zip(ids, cls_ids, confs, xyxys):
                raw_name = self.model.names.get(cls_id, f"class_{cls_id}")
                canonical_class = self.class_mapper.map_class_id(cls_id, raw_name) or "car"

                # Calculate road contact point (cx, y2)
                cx = (xyxy[0] + xyxy[2]) / 2.0
                cy2 = xyxy[3]
                point = TrackPoint(
                    frame_idx=frame_idx,
                    timestamp_sec=timestamp_sec,
                    bbox=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                    confidence=conf,
                    contact_point=(cx, cy2),
                )

                if track_id not in self._tracks:
                    vehicle = TrackedVehicle(
                        track_id=track_id,
                        class_name=canonical_class,
                        class_id=cls_id,
                        first_seen_sec=timestamp_sec,
                        last_seen_sec=timestamp_sec,
                        history=[point],
                        camera_id=self.camera_id,
                    )
                    self._tracks[track_id] = vehicle
                else:
                    vehicle = self._tracks[track_id]
                    vehicle.last_seen_sec = timestamp_sec
                    vehicle.history.append(point)

                active_in_frame.append(vehicle)

        return FrameTracks(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            active_tracks=active_in_frame,
        )

    def track_video(
        self,
        video_reader: VideoReader,
        max_frames: Optional[int] = None,
        step: int = 1,
    ) -> Generator[Tuple[int, float, np.ndarray, FrameTracks], None, None]:
        """Track vehicles across a full video stream.

        Args:
            video_reader: Open VideoReader.
            max_frames: Optional frame limit.
            step: Frame step.

        Yields:
            Tuple of (frame_idx, timestamp_sec, frame, frame_tracks)
        """
        self.reset()
        for frame_idx, timestamp_sec, frame in video_reader.frames(step=step):
            if max_frames is not None and frame_idx >= max_frames:
                break
            tracks = self.track_frame(frame, frame_idx=frame_idx, timestamp_sec=timestamp_sec)
            yield (frame_idx, timestamp_sec, frame, tracks)

    def get_all_tracks(self) -> List[TrackedVehicle]:
        """Return all tracked vehicles recorded in this session."""
        return list(self._tracks.values())

    def get_stable_tracks(self, min_frames: int = 5) -> List[TrackedVehicle]:
        """Return only tracks that satisfy the stability threshold."""
        return [t for t in self._tracks.values() if t.is_stable(min_frames=min_frames)]

    def annotate_frame(
        self,
        frame: np.ndarray,
        frame_tracks: FrameTracks,
        draw_trails: bool = True,
        max_trail_len: int = 25,
    ) -> np.ndarray:
        """Annotate frame with tracking IDs, bounding boxes, and trajectory trails.

        Args:
            frame: BGR frame.
            frame_tracks: FrameTracks container.
            draw_trails: If True, draws historical movement trails.
            max_trail_len: Maximum historical contact points to render.

        Returns:
            Annotated BGR frame.
        """
        for vehicle in frame_tracks.active_tracks:
            curr_pt = vehicle.current_point
            if not curr_pt:
                continue

            color = get_track_color(vehicle.track_id)
            label = f"ID #{vehicle.track_id} | {vehicle.class_name} {curr_pt.confidence:.2f}"

            # 1. Bounding box & label
            draw_bounding_box(
                frame,
                bbox=curr_pt.int_bbox,
                label=label,
                color=color,
                thickness=2,
                fill_alpha=0.10,
            )

            # 2. Road contact point marker
            cx, cy2 = int(round(curr_pt.contact_point[0])), int(round(curr_pt.contact_point[1]))
            cv2.circle(frame, (cx, cy2), 5, color, -1)
            cv2.circle(frame, (cx, cy2), 6, (0, 0, 0), 1)

            # 3. Trajectory trail on road
            if draw_trails and len(vehicle.history) > 1:
                pts = vehicle.trajectory_points[-max_trail_len:]
                poly_pts = np.array(
                    [[int(round(x)), int(round(y))] for x, y in pts],
                    dtype=np.int32,
                ).reshape((-1, 1, 2))

                # Draw smooth anti-aliased trail line
                cv2.polylines(frame, [poly_pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)

        return frame
