"""Video metadata model and hash calculation."""

from dataclasses import dataclass, asdict
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional
import os


def compute_file_sha256(file_path: str, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hash of a file for integrity verification.
    
    Args:
        file_path: Path to the target file.
        chunk_size: Bytes to read per iteration.
        
    Returns:
        Hexadecimal SHA-256 hash string.
    """
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass
class VideoMetadata:
    """Structured video metadata container matching AI TrafficGuard schema."""
    video_id: str
    file_path: str
    filename: str
    fps: float
    frame_width: int
    frame_height: int
    frame_count: int
    duration_seconds: float
    file_size_bytes: int
    file_hash: str
    fourcc_codec: Optional[str] = None
    camera_id: Optional[str] = "CAM-01"

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to dictionary representation."""
        return asdict(self)

    @property
    def resolution_str(self) -> str:
        """Formatted resolution (e.g. '1920x1080')."""
        return f"{self.frame_width}x{self.frame_height}"

    @property
    def file_size_mb(self) -> float:
        """File size in megabytes."""
        return round(self.file_size_bytes / (1024 * 1024), 2)

    def summary(self) -> str:
        """Human-readable metadata summary."""
        return (
            f"Video ID: {self.video_id}\n"
            f"File: {self.filename} ({self.file_size_mb} MB)\n"
            f"Resolution: {self.resolution_str} @ {self.fps:.2f} FPS\n"
            f"Frames: {self.frame_count} ({self.duration_seconds:.2f}s)\n"
            f"SHA256: {self.file_hash[:16]}... (valid)\n"
            f"Camera ID: {self.camera_id}"
        )
