"""Video processing and frame manipulation package."""

from .metadata import VideoMetadata, compute_file_sha256
from .reader import VideoReader
from .writer import VideoWriter, draw_bounding_box, draw_hud_banner

__all__ = [
    "VideoMetadata",
    "compute_file_sha256",
    "VideoReader",
    "VideoWriter",
    "draw_bounding_box",
    "draw_hud_banner",
]
