"""Robust OpenCV Video Reader and Frame Extractor."""

from pathlib import Path
from typing import Generator, Optional, Tuple, List
import uuid
import cv2
import numpy as np

from .metadata import VideoMetadata, compute_file_sha256


class VideoReader:
    """Reads video files, extracts frames with timestamps, and computes metadata."""

    def __init__(self, video_path: str, camera_id: str = "CAM-01"):
        """Initialize VideoReader.

        Args:
            video_path: Absolute or relative path to the video file.
            camera_id: Identifier for the source camera.
        """
        self.path = Path(video_path).resolve()
        if not self.path.exists():
            raise FileNotFoundError(f"Video file not found at: {self.path}")

        self.camera_id = camera_id
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise ValueError(f"OpenCV could not open video at: {self.path}")

        self._metadata = self._extract_metadata()

    def _extract_metadata(self) -> VideoMetadata:
        """Extract and validate video metadata."""
        fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc_int = int(self._cap.get(cv2.CAP_PROP_FOURCC))
        fourcc_str = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)])

        # Handle zero or corrupted FPS
        if fps <= 0 or np.isnan(fps):
            fps = 25.0

        duration = (frame_count / fps) if frame_count > 0 else 0.0
        file_size = self.path.stat().st_size
        file_hash = compute_file_sha256(str(self.path))
        video_id = f"VID-{uuid.uuid4().hex[:8].upper()}"

        return VideoMetadata(
            video_id=video_id,
            file_path=str(self.path),
            filename=self.path.name,
            fps=fps,
            frame_width=width,
            frame_height=height,
            frame_count=frame_count,
            duration_seconds=duration,
            file_size_bytes=file_size,
            file_hash=file_hash,
            fourcc_codec=fourcc_str,
            camera_id=self.camera_id,
        )

    @property
    def metadata(self) -> VideoMetadata:
        """Get the cached VideoMetadata instance."""
        return self._metadata

    def frames(
        self, start_frame: int = 0, end_frame: Optional[int] = None, step: int = 1
    ) -> Generator[Tuple[int, float, np.ndarray], None, None]:
        """Yield frames sequentially with frame index and timestamp in seconds.

        Args:
            start_frame: Initial frame index (0-indexed).
            end_frame: Stopping frame index (exclusive, defaults to total frames).
            step: Step size for subsampling frames.

        Yields:
            Tuple of (frame_index, timestamp_seconds, frame_bgr)
        """
        if end_frame is None or end_frame > self.metadata.frame_count:
            end_frame = self.metadata.frame_count

        self._cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        current_idx = start_frame

        while current_idx < end_frame:
            success, frame = self._cap.read()
            if not success or frame is None:
                break

            timestamp = current_idx / self.metadata.fps
            if (current_idx - start_frame) % step == 0:
                yield (current_idx, timestamp, frame)

            current_idx += 1

    def get_frame(self, frame_index: int) -> Optional[np.ndarray]:
        """Retrieve a specific frame by index.

        Args:
            frame_index: Target 0-based frame index.

        Returns:
            BGR image as np.ndarray or None if read fails.
        """
        if frame_index < 0 or frame_index >= self.metadata.frame_count:
            raise IndexError(
                f"Frame index {frame_index} out of bounds (0-{self.metadata.frame_count - 1})"
            )

        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = self._cap.read()
        return frame if success else None

    def get_frame_at_timestamp(self, seconds: float) -> Optional[np.ndarray]:
        """Retrieve the frame closest to a given timestamp.

        Args:
            seconds: Target timestamp in seconds.

        Returns:
            BGR image as np.ndarray or None if out of range.
        """
        frame_idx = int(round(seconds * self.metadata.fps))
        frame_idx = max(0, min(frame_idx, self.metadata.frame_count - 1))
        return self.get_frame(frame_idx)

    def extract_sample_frames(
        self, frame_indices: List[int], output_dir: str, prefix: str = "frame"
    ) -> List[str]:
        """Extract and save selected frames to disk as JPEG images.

        Args:
            frame_indices: List of frame numbers to save.
            output_dir: Directory where images should be saved.
            prefix: Filename prefix.

        Returns:
            List of saved image file paths.
        """
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        saved_paths = []

        for idx in frame_indices:
            frame = self.get_frame(idx)
            if frame is not None:
                file_dest = out_path / f"{prefix}_{idx:05d}.jpg"
                cv2.imwrite(str(file_dest), frame)
                saved_paths.append(str(file_dest))

        return saved_paths

    def close(self):
        """Release OpenCV video capture resource."""
        if self._cap is not None and self._cap.isOpened():
            self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
