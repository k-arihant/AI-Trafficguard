"""License plate region detection within vehicle bounding boxes."""

from typing import List, Optional, Tuple
import cv2
import numpy as np


class PlateDetector:
    """Detects number-plate regions within vehicle image crops using morphological and edge filters."""

    def __init__(
        self,
        min_aspect_ratio: float = 1.8,
        max_aspect_ratio: float = 5.5,
        min_area: int = 400,
        max_area: int = 50000,
        safe_margin_px: int = 4,
    ):
        """Initialize plate detector.

        Args:
            min_aspect_ratio: Minimum width-to-height ratio for a plate rectangle.
            max_aspect_ratio: Maximum width-to-height ratio for a plate rectangle.
            min_area: Minimum pixel area.
            max_area: Maximum pixel area.
            safe_margin_px: Pixel margin padding around the detected plate crop.
        """
        self.min_ar = min_aspect_ratio
        self.max_ar = max_aspect_ratio
        self.min_area = min_area
        self.max_area = max_area
        self.margin = safe_margin_px

    def detect_plate_candidate(
        self, vehicle_crop: np.ndarray
    ) -> Optional[Tuple[Tuple[int, int, int, int], np.ndarray]]:
        """Detect the most probable license plate candidate inside a vehicle crop.

        Args:
            vehicle_crop: BGR vehicle crop image.

        Returns:
            Tuple of ((x1, y1, x2, y2), plate_crop) or None if no candidate found.
        """
        h, w = vehicle_crop.shape[:2]
        if h < 20 or w < 30:
            return None

        # Number plates are normally located in the lower 70% of the vehicle
        roi_y_start = int(h * 0.3)
        roi = vehicle_crop[roi_y_start:, :]
        roi_h, roi_w = roi.shape[:2]

        # 1. Grayscale & Morphological Black-Hat to isolate dark characters on light background
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kernel)

        # 2. Sobel horizontal gradient to reveal vertical character boundaries
        grad_x = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
        grad_x = np.absolute(grad_x)
        min_v, max_v = np.min(grad_x), np.max(grad_x)
        if max_v > min_v:
            grad_x = ((grad_x - min_v) / (max_v - min_v) * 255).astype(np.uint8)
        else:
            grad_x = grad_x.astype(np.uint8)

        # 3. Blur & Close gaps between characters
        grad_x = cv2.GaussianBlur(grad_x, (5, 5), 0)
        grad_x = cv2.morphologyEx(grad_x, cv2.MORPH_CLOSE, rect_kernel)
        _, thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 4. Find Contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_bbox = None
        best_score = -1.0

        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            area = cw * ch
            ar = cw / float(max(1, ch))

            if self.min_ar <= ar <= self.max_ar and self.min_area <= area <= self.max_area:
                # Score based on typical plate aspect ratio (~3.0) and lower position
                score = area * (1.0 - abs(ar - 3.0) / 3.0) * (y / float(roi_h))
                if score > best_score:
                    best_score = score
                    # Map back to full vehicle crop coordinates
                    best_bbox = (x, y + roi_y_start, x + cw, y + ch + roi_y_start)

        # Fallback: if no morphological contour matches, estimate plate in lower-center of vehicle
        if best_bbox is None:
            pw = int(w * 0.38)
            ph = int(pw / 3.2)
            px1 = int((w - pw) / 2)
            py1 = int(h * 0.72)
            best_bbox = (px1, py1, px1 + pw, min(h, py1 + ph))

        # Apply safe margin
        bx1, by1, bx2, by2 = best_bbox
        bx1 = max(0, bx1 - self.margin)
        by1 = max(0, by1 - self.margin)
        bx2 = min(w, bx2 + self.margin)
        by2 = min(h, by2 + self.margin)

        cropped_plate = vehicle_crop[by1:by2, bx1:bx2].copy()
        return (bx1, by1, bx2, by2), cropped_plate
