"""Image preprocessing utilities for license plate crops before OCR."""

from typing import Tuple
import cv2
import numpy as np


class PlatePreprocessor:
    """Preprocesses license plate image crops to maximize OCR recognition accuracy."""

    @staticmethod
    def resize_for_ocr(crop: np.ndarray, target_height: int = 64) -> np.ndarray:
        """Resize plate crop to a standard height while preserving aspect ratio.

        Args:
            crop: BGR or grayscale plate crop image.
            target_height: Standard pixel height suitable for OCR models.

        Returns:
            Resized image.
        """
        h, w = crop.shape[:2]
        if h == 0 or w == 0:
            return crop

        scale = target_height / float(h)
        target_width = int(round(w * scale))
        return cv2.resize(crop, (target_width, target_height), interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def enhance_contrast(gray: np.ndarray) -> np.ndarray:
        """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).

        Args:
            gray: Grayscale image.

        Returns:
            Contrast-enhanced grayscale image.
        """
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        return clahe.apply(gray)

    @staticmethod
    def denoise(gray: np.ndarray) -> np.ndarray:
        """Apply bilateral filtering to remove sensor noise while preserving sharp character edges.

        Args:
            gray: Grayscale image.

        Returns:
            Denoised grayscale image.
        """
        return cv2.bilateralFilter(gray, d=7, sigmaColor=50, sigmaSpace=50)

    @staticmethod
    def binarize(gray: np.ndarray) -> np.ndarray:
        """Binarize image using Otsu thresholding with Gaussian blur.

        Args:
            gray: Grayscale image.

        Returns:
            Binarized black-and-white image.
        """
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    @classmethod
    def process(cls, crop: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Execute full preprocessing pipeline on a plate crop.

        Args:
            crop: BGR raw plate image crop.

        Returns:
            Tuple of (enhanced_gray, binarized_image).
        """
        if crop is None or crop.size == 0:
            raise ValueError("Input plate crop is empty.")

        # 1. Standardize scale
        resized = cls.resize_for_ocr(crop, target_height=64)

        # 2. Convert to grayscale
        if len(resized.shape) == 3 and resized.shape[2] == 3:
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        else:
            gray = resized

        # 3. Denoise and enhance contrast
        denoised = cls.denoise(gray)
        enhanced = cls.enhance_contrast(denoised)

        # 4. Adaptive binarization
        binary = cls.binarize(enhanced)

        return enhanced, binary
