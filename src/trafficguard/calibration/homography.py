"""Homography perspective transformation for metric ground-plane projection."""

from typing import List, Tuple, Optional
import cv2
import numpy as np

from .schema import CalibrationProfile


class HomographyTransformer:
    """Computes and executes planar homography transformations between camera image pixels and road-plane meters."""

    def __init__(self, profile: CalibrationProfile):
        """Initialize transformer from a CalibrationProfile.

        Args:
            profile: CalibrationProfile with at least 4 corresponding image and ground points.
        """
        self.profile = profile

        if len(self.profile.image_points) < 4 or len(self.profile.road_plane_points) < 4:
            raise ValueError("Homography requires at least 4 point correspondences.")

        src_pts = np.array(self.profile.image_points, dtype=np.float32)
        dst_pts = np.array(self.profile.road_plane_points, dtype=np.float32)

        # Compute Homography Matrix H: Image (u, v) -> World (X, Y)
        H, status = cv2.findHomography(src_pts, dst_pts)
        if H is None:
            raise RuntimeError("Failed to compute homography matrix from given calibration points.")

        self.H = H
        # Compute Inverse Homography Matrix H_inv: World (X, Y) -> Image (u, v)
        self.H_inv = np.linalg.inv(H)

        # Precompute polygon for point-in-polygon containment checks
        self._poly_img = np.array(self.profile.image_points, dtype=np.int32)

    def image_to_world(self, pt: Tuple[float, float]) -> Tuple[float, float]:
        """Transform image coordinates (u, v) in pixels to real-world ground coordinates (X, Y) in meters.

        Args:
            pt: (u, v) pixel position (e.g. vehicle tire road contact point).

        Returns:
            (X, Y) coordinate in meters on the road plane.
        """
        u, v = pt
        vec = np.array([u, v, 1.0], dtype=np.float64)
        world_homo = self.H @ vec

        # Normalize by scale factor w
        if abs(world_homo[2]) < 1e-8:
            return (0.0, 0.0)

        X = world_homo[0] / world_homo[2]
        Y = world_homo[1] / world_homo[2]
        return (float(X), float(Y))

    def world_to_image(self, pt: Tuple[float, float]) -> Tuple[float, float]:
        """Project metric world coordinates (X, Y) in meters back to image pixels (u, v).

        Args:
            pt: (X, Y) in meters.

        Returns:
            (u, v) in pixels.
        """
        X, Y = pt
        vec = np.array([X, Y, 1.0], dtype=np.float64)
        img_homo = self.H_inv @ vec

        if abs(img_homo[2]) < 1e-8:
            return (0.0, 0.0)

        u = img_homo[0] / img_homo[2]
        v = img_homo[1] / img_homo[2]
        return (float(u), float(v))

    def is_in_calibration_zone(self, pt: Tuple[float, float]) -> bool:
        """Check if an image point is within the calibrated road measurement polygon.

        Args:
            pt: (u, v) pixel coordinate.

        Returns:
            True if inside or on the boundary of the calibration polygon.
        """
        res = cv2.pointPolygonTest(self._poly_img, (float(pt[0]), float(pt[1])), measureDist=False)
        return res >= 0

    def compute_ground_distance(
        self, pt1_img: Tuple[float, float], pt2_img: Tuple[float, float]
    ) -> float:
        """Compute metric ground distance in meters between two image points.

        Args:
            pt1_img: Starting (u, v) in pixels.
            pt2_img: Ending (u, v) in pixels.

        Returns:
            Euclidean distance on the road plane in meters.
        """
        w1 = self.image_to_world(pt1_img)
        w2 = self.image_to_world(pt2_img)
        return float(np.hypot(w2[0] - w1[0], w2[1] - w1[1]))

    def draw_calibration_zone(
        self,
        frame: np.ndarray,
        color: Tuple[int, int, int] = (0, 220, 255),
        thickness: int = 2,
        fill_alpha: float = 0.08,
    ) -> np.ndarray:
        """Render the calibrated speed measurement trap zone overlay onto the video frame.

        Args:
            frame: BGR frame.
            color: BGR line color.
            thickness: Outline thickness.
            fill_alpha: Translucent fill opacity.

        Returns:
            Frame with calibration trap overlay.
        """
        pts = self._poly_img.reshape((-1, 1, 2))

        if fill_alpha > 0:
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, fill_alpha, frame, 1 - fill_alpha, 0, frame)

        # Draw boundary
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)

        # Label measurement zone corners
        for i, (u, v) in enumerate(self.profile.image_points):
            cv2.circle(frame, (int(u), int(v)), 4, (0, 0, 255), -1)
            cv2.putText(
                frame,
                f"P{i+1}",
                (int(u) + 6, int(v) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return frame
