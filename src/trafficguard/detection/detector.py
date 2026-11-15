"""YOLO-based Vehicle Detection Engine."""

from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple, Union
import cv2
import numpy as np
from ultralytics import YOLO

from .schema import Detection, FrameDetections
from .class_mapping import VehicleClassMapper, COCO_VEHICLE_CLASS_IDS
from trafficguard.video.reader import VideoReader
from trafficguard.video.writer import draw_bounding_box


# Canonical color map (BGR format) for distinct vehicle visual feedback
DEFAULT_VEHICLE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "car": (0, 255, 0),             # Green
    "motorcycle": (255, 230, 0),     # Cyan / Sky Blue
    "bus": (0, 140, 255),            # Deep Orange
    "truck": (255, 50, 180),         # Pink / Purple
    "auto-rickshaw": (0, 220, 255),   # Yellow
    "other_vehicle": (180, 180, 180), # Gray
}


class VehicleDetector:
    """Detects vehicles in traffic frames and videos using YOLO models."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        class_mapper: Optional[VehicleClassMapper] = None,
        device: Optional[str] = None,
    ):
        """Initialize detector.

        Args:
            model_path: Path to YOLO weights (.pt) or standard model name.
            conf_threshold: Minimum detection confidence score.
            iou_threshold: Non-Maximum Suppression (NMS) IoU overlap threshold.
            class_mapper: Custom class mapper. Defaults to COCO vehicle classes.
            device: 'cpu', 'cuda', or None (auto-select).
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.class_mapper = class_mapper or VehicleClassMapper()
        self.device = device

        self.model = YOLO(self.model_path)

    def detect_frame(
        self,
        frame: np.ndarray,
        frame_idx: int = 0,
        timestamp_sec: float = 0.0,
    ) -> FrameDetections:
        """Run vehicle detection on a single BGR frame.

        Args:
            frame: BGR numpy image.
            frame_idx: Video frame number.
            timestamp_sec: Video timestamp in seconds.

        Returns:
            FrameDetections container holding all vehicle detections.
        """
        results = self.model.predict(
            source=frame,
            classes=self.class_mapper.target_class_ids,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )

        detections: List[Detection] = []
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                xyxy = box.xyxy[0].tolist()

                raw_name = self.model.names.get(cls_id, f"class_{cls_id}")
                canonical_class = self.class_mapper.map_class_id(cls_id, raw_name) or "other_vehicle"

                detections.append(
                    Detection(
                        bbox=(xyxy[0], xyxy[1], xyxy[2], xyxy[3]),
                        confidence=conf,
                        class_id=cls_id,
                        class_name=canonical_class,
                        raw_class_name=raw_name,
                    )
                )

        return FrameDetections(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            detections=detections,
        )

    def detect_video(
        self,
        video_reader: VideoReader,
        max_frames: Optional[int] = None,
        step: int = 1,
    ) -> Generator[Tuple[int, float, np.ndarray, FrameDetections], None, None]:
        """Process a video stream, yielding annotated detections per frame.

        Args:
            video_reader: Open VideoReader instance.
            max_frames: Optional frame limit.
            step: Frame subsampling step.

        Yields:
            Tuple of (frame_idx, timestamp_sec, frame, frame_detections)
        """
        for frame_idx, timestamp_sec, frame in video_reader.frames(step=step):
            if max_frames is not None and frame_idx >= max_frames:
                break
            detections = self.detect_frame(frame, frame_idx=frame_idx, timestamp_sec=timestamp_sec)
            yield (frame_idx, timestamp_sec, frame, detections)

    def annotate_frame(
        self,
        frame: np.ndarray,
        frame_detections: FrameDetections,
        color_map: Optional[Dict[str, Tuple[int, int, int]]] = None,
        show_confidence: bool = True,
    ) -> np.ndarray:
        """Draw bounding boxes and class badges for all detections in a frame.

        Args:
            frame: BGR frame (modified in-place or copied).
            frame_detections: FrameDetections container.
            color_map: Optional mapping of class_name -> BGR color.
            show_confidence: Whether to display score badge.

        Returns:
            Annotated BGR frame.
        """
        colors = color_map or DEFAULT_VEHICLE_COLORS

        for det in frame_detections.detections:
            color = colors.get(det.class_name, (0, 255, 0))
            label = (
                f"{det.class_name} {det.confidence:.2f}"
                if show_confidence
                else det.class_name
            )

            draw_bounding_box(
                frame,
                bbox=det.int_bbox,
                label=label,
                color=color,
                thickness=2,
                fill_alpha=0.12,
            )

            # Draw small road contact point dot at bottom_center (for calibration visual feedback)
            cx, cy2 = int(round(det.bottom_center[0])), int(round(det.bottom_center[1]))
            cv2.circle(frame, (cx, cy2), 4, color, -1)
            cv2.circle(frame, (cx, cy2), 5, (0, 0, 0), 1)

        return frame
