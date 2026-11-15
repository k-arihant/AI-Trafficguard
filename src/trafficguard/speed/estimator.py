"""Calibrated speed estimation engine and violation assessment."""

from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2

from .schema import SpeedEstimate
from trafficguard.calibration.homography import HomographyTransformer
from trafficguard.tracking.schema import TrackedVehicle, FrameTracks
from trafficguard.video.writer import draw_bounding_box


class SpeedEstimator:
    """Estimates real-world vehicle speed in km/h using planar homography calibration and trajectory history."""

    def __init__(
        self,
        transformer: HomographyTransformer,
        min_frames: int = 5,
        min_duration_sec: float = 0.2,
        max_plausible_speed_kmph: float = 200.0,
        min_displacement_m: float = 0.5,
    ):
        """Initialize estimator.

        Args:
            transformer: HomographyTransformer calibrated for the camera view.
            min_frames: Minimum tracked observations required for speed estimate.
            min_duration_sec: Minimum elapsed time window to compute velocity.
            max_plausible_speed_kmph: Cutoff threshold for physically impossible outlier speeds.
            min_displacement_m: Minimum physical movement in meters to filter stationary idling vehicles.
        """
        self.transformer = transformer
        self.min_frames = min_frames
        self.min_duration_sec = min_duration_sec
        self.max_plausible_speed_kmph = max_plausible_speed_kmph
        self.min_displacement_m = min_displacement_m

    def estimate_track_speed(self, vehicle: TrackedVehicle) -> SpeedEstimate:
        """Estimate metric speed in km/h for a tracked vehicle.

        Args:
            vehicle: TrackedVehicle with historical trajectory points.

        Returns:
            SpeedEstimate object with measurement quality and speed metrics.
        """
        profile_id = self.transformer.profile.profile_id

        # Quality Check 1: Minimum tracking history
        if vehicle.frames_count < self.min_frames:
            return SpeedEstimate(
                track_id=vehicle.track_id,
                class_name=vehicle.class_name,
                speed_kmph=0.0,
                speed_mps=0.0,
                distance_m=0.0,
                duration_sec=vehicle.duration_sec,
                quality_status="speed_unavailable",
                quality_notes=f"Insufficient track observations ({vehicle.frames_count} < {self.min_frames})",
                calibration_profile_id=profile_id,
                window_frames=vehicle.frames_count,
            )

        # Quality Check 2: Minimum elapsed time
        dt = vehicle.last_seen_sec - vehicle.first_seen_sec
        if dt < self.min_duration_sec:
            return SpeedEstimate(
                track_id=vehicle.track_id,
                class_name=vehicle.class_name,
                speed_kmph=0.0,
                speed_mps=0.0,
                distance_m=0.0,
                duration_sec=dt,
                quality_status="speed_unavailable",
                quality_notes=f"Elapsed time window too short ({dt:.2f}s < {self.min_duration_sec}s)",
                calibration_profile_id=profile_id,
                window_frames=vehicle.frames_count,
            )

        # Quality Check 3: Filter trajectory points inside the calibrated zone
        valid_points = [
            pt for pt in vehicle.history if self.transformer.is_in_calibration_zone(pt.contact_point)
        ]

        # If not enough points inside calibration zone, use full trajectory with caveat
        points_to_use = valid_points if len(valid_points) >= 3 else vehicle.history
        quality_status = "valid" if len(valid_points) >= 3 else "needs_review"
        quality_notes = None if quality_status == "valid" else "Vehicle partially outside calibration polygon"

        # Transform starting and ending contact points to real-world meters
        p_start = points_to_use[0]
        p_end = points_to_use[-1]
        dt_window = max(1e-4, p_end.timestamp_sec - p_start.timestamp_sec)

        w_start = self.transformer.image_to_world(p_start.contact_point)
        w_end = self.transformer.image_to_world(p_end.contact_point)

        # Calculate metric displacement
        dx = w_end[0] - w_start[0]
        dy = w_end[1] - w_start[1]
        distance_m = float(np.hypot(dx, dy))

        # Stationary vehicle filter
        if distance_m < self.min_displacement_m and dt_window > 0.5:
            return SpeedEstimate(
                track_id=vehicle.track_id,
                class_name=vehicle.class_name,
                speed_kmph=0.0,
                speed_mps=0.0,
                distance_m=distance_m,
                duration_sec=dt_window,
                quality_status="valid",
                quality_notes="Stationary or idling vehicle",
                calibration_profile_id=profile_id,
                window_frames=len(points_to_use),
            )

        speed_mps = distance_m / dt_window
        speed_kmph = speed_mps * 3.6

        # Quality Check 4: Outlier rejection
        if speed_kmph > self.max_plausible_speed_kmph or speed_kmph < 0:
            return SpeedEstimate(
                track_id=vehicle.track_id,
                class_name=vehicle.class_name,
                speed_kmph=round(speed_kmph, 2),
                speed_mps=round(speed_mps, 2),
                distance_m=round(distance_m, 2),
                duration_sec=round(dt_window, 3),
                quality_status="implausible_outlier",
                quality_notes=f"Speed {speed_kmph:.1f} km/h exceeds plausible limit ({self.max_plausible_speed_kmph} km/h)",
                calibration_profile_id=profile_id,
                window_frames=len(points_to_use),
            )

        return SpeedEstimate(
            track_id=vehicle.track_id,
            class_name=vehicle.class_name,
            speed_kmph=round(speed_kmph, 2),
            speed_mps=round(speed_mps, 2),
            distance_m=round(distance_m, 2),
            duration_sec=round(dt_window, 3),
            quality_status=quality_status,
            quality_notes=quality_notes,
            calibration_profile_id=profile_id,
            window_frames=len(points_to_use),
        )

    def estimate_frame_speeds(
        self, frame_tracks: FrameTracks
    ) -> Dict[int, SpeedEstimate]:
        """Estimate speeds for all currently active vehicles in a frame.

        Args:
            frame_tracks: FrameTracks from tracker.

        Returns:
            Dict mapping track_id -> SpeedEstimate.
        """
        estimates: Dict[int, SpeedEstimate] = {}
        for vehicle in frame_tracks.active_tracks:
            estimates[vehicle.track_id] = self.estimate_track_speed(vehicle)
        return estimates

    def annotate_frame_with_speed(
        self,
        frame: np.ndarray,
        frame_tracks: FrameTracks,
        speed_estimates: Dict[int, SpeedEstimate],
        speed_limit_kmph: float = 60.0,
    ) -> np.ndarray:
        """Annotate frame with speed badges, violation alerts, and measurement zone.

        Args:
            frame: BGR frame.
            frame_tracks: Active tracks in frame.
            speed_estimates: Dict of SpeedEstimate objects.
            speed_limit_kmph: Configured legal road speed limit.

        Returns:
            Annotated BGR frame.
        """
        # 1. Render calibrated measurement zone polygon
        self.transformer.draw_calibration_zone(frame, color=(0, 220, 255), thickness=1, fill_alpha=0.06)

        # 2. Draw vehicle speed badges
        for vehicle in frame_tracks.active_tracks:
            curr_pt = vehicle.current_point
            if not curr_pt:
                continue

            est = speed_estimates.get(vehicle.track_id)
            if est and est.is_valid and est.speed_kmph > 0:
                is_over = est.is_overspeeding(speed_limit_kmph)
                if is_over:
                    # Red alert badge for overspeeding
                    color = (0, 0, 255)  # Bright Red
                    label = f"ID #{vehicle.track_id} | {est.speed_kmph:.1f} km/h [VIOLATION]"
                else:
                    # Green badge for legal speed
                    color = (0, 255, 0)  # Green
                    label = f"ID #{vehicle.track_id} | {est.speed_kmph:.1f} km/h"
            else:
                color = (220, 220, 220)  # Gray
                label = f"ID #{vehicle.track_id} | Calibrating..."

            draw_bounding_box(
                frame,
                bbox=curr_pt.int_bbox,
                label=label,
                color=color,
                thickness=2 if not (est and est.is_overspeeding(speed_limit_kmph)) else 3,
                fill_alpha=0.15 if not (est and est.is_overspeeding(speed_limit_kmph)) else 0.25,
            )

        return frame
