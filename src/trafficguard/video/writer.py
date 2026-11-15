"""Robust OpenCV Video Writer and Frame Annotation Utility."""

from pathlib import Path
from typing import List, Optional, Tuple, Union
import cv2
import numpy as np


def draw_bounding_box(
    frame: np.ndarray,
    bbox: Union[Tuple[int, int, int, int], List[int]],
    label: Optional[str] = None,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    fill_alpha: float = 0.15,
) -> np.ndarray:
    """Draw a styled bounding box with optional translucent fill and text banner.

    Args:
        frame: BGR image.
        bbox: (x1, y1, x2, y2) coordinates.
        label: Text label (e.g. 'car 0.94').
        color: BGR tuple.
        thickness: Line thickness.
        fill_alpha: Translucent fill factor.

    Returns:
        Annotated BGR frame (modified in-place).
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]

    # Optional translucent fill
    if fill_alpha > 0:
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, fill_alpha, frame, 1 - fill_alpha, 0, frame)

    # Box outline
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    # Label badge
    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thickness = 1
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)

        label_y1 = max(0, y1 - th - 6)
        label_y2 = y1
        cv2.rectangle(frame, (x1, label_y1), (x1 + tw + 8, label_y2), color, -1)
        cv2.putText(
            frame,
            label,
            (x1 + 4, label_y2 - 4),
            font,
            font_scale,
            (0, 0, 0),  # Black text for high contrast on bright color
            font_thickness,
            cv2.LINE_AA,
        )

    return frame


def draw_hud_banner(
    frame: np.ndarray,
    title: str = "AI TrafficGuard",
    camera_id: str = "CAM-01",
    frame_idx: Optional[int] = None,
    timestamp_sec: Optional[float] = None,
) -> np.ndarray:
    """Draw a clean top HUD overlay banner showing camera, frame, and timestamp.

    Args:
        frame: BGR frame.
        title: System title string.
        camera_id: Camera identifier.
        frame_idx: Current frame index.
        timestamp_sec: Current video timestamp in seconds.

    Returns:
        Frame with top HUD banner.
    """
    h, w = frame.shape[:2]
    banner_height = 36

    # Dark translucent top strip
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_height), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Border line below banner
    cv2.line(frame, (0, banner_height), (w, banner_height), (0, 255, 128), 1)

    # Left text: System title & Camera ID
    left_text = f"{title} | Camera: {camera_id}"
    cv2.putText(
        frame,
        left_text,
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    # Right text: Frame count & Timestamp
    right_parts = []
    if frame_idx is not None:
        right_parts.append(f"Frame: {frame_idx:04d}")
    if timestamp_sec is not None:
        mins = int(timestamp_sec // 60)
        secs = timestamp_sec % 60
        right_parts.append(f"Time: {mins:02d}:{secs:05.2f}")

    if right_parts:
        right_text = " | ".join(right_parts)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, _), _ = cv2.getTextSize(right_text, font, 0.5, 1)
        cv2.putText(
            frame,
            right_text,
            (w - tw - 12, 23),
            font,
            0.5,
            (0, 255, 200),
            1,
            cv2.LINE_AA,
        )

    return frame


class VideoWriter:
    """Encodes and writes processed video frames to an MP4/AVI file."""

    SUPPORTED_CODECS = ["mp4v", "avc1", "XVID"]

    def __init__(
        self,
        output_path: str,
        fps: float = 25.0,
        frame_size: Optional[Tuple[int, int]] = None,
        preferred_codec: str = "mp4v",
    ):
        """Initialize VideoWriter.

        Args:
            output_path: Destination path for the output video.
            fps: Output video frame rate.
            frame_size: (width, height) tuple. If None, set on first write_frame.
            preferred_codec: FourCC codec string (e.g. 'mp4v').
        """
        self.output_path = Path(output_path).resolve()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.frame_size = frame_size
        self.preferred_codec = preferred_codec
        self._writer: Optional[cv2.VideoWriter] = None
        self._frame_count = 0

        if self.frame_size is not None:
            self._init_writer(self.frame_size[0], self.frame_size[1])

    def _init_writer(self, width: int, height: int):
        """Initialize the OpenCV VideoWriter with codec fallback."""
        codecs_to_try = [self.preferred_codec] + [
            c for c in self.SUPPORTED_CODECS if c != self.preferred_codec
        ]

        for codec in codecs_to_try:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            writer = cv2.VideoWriter(
                str(self.output_path), fourcc, self.fps, (width, height)
            )
            if writer.isOpened():
                self._writer = writer
                self.frame_size = (width, height)
                return

        raise RuntimeError(
            f"Failed to initialize VideoWriter for {self.output_path} with any supported codec: {codecs_to_try}"
        )

    def write_frame(self, frame: np.ndarray):
        """Write a single frame to the video.

        Args:
            frame: BGR image.
        """
        if self._writer is None:
            h, w = frame.shape[:2]
            self._init_writer(w, h)

        self._writer.write(frame)
        self._frame_count += 1

    @classmethod
    def from_image_files(
        cls,
        image_files: List[str],
        output_path: str,
        fps: float = 10.0,
        annotate_fn=None,
    ) -> Path:
        """Stitch a sequence of image files into a video.

        Args:
            image_files: List of sorted image paths.
            output_path: Target video file path.
            fps: Frame rate for the output video.
            annotate_fn: Optional callable(frame, idx) returning annotated frame.

        Returns:
            Resolved Path of the generated video.
        """
        if not image_files:
            raise ValueError("image_files list is empty.")

        first_img = cv2.imread(image_files[0])
        if first_img is None:
            raise ValueError(f"Could not read first image: {image_files[0]}")

        h, w = first_img.shape[:2]
        writer = cls(output_path, fps=fps, frame_size=(w, h))

        try:
            for idx, img_path in enumerate(image_files):
                frame = cv2.imread(img_path)
                if frame is None:
                    continue
                if annotate_fn is not None:
                    frame = annotate_fn(frame, idx)
                writer.write_frame(frame)
        finally:
            writer.close()

        return Path(output_path).resolve()

    def close(self):
        """Finalize and release OpenCV VideoWriter resource."""
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    @property
    def frames_written(self) -> int:
        """Total frames written so far."""
        return self._frame_count

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
