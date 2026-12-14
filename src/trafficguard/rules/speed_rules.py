"""Speed-limit rules, quality validation gates, and violation assessment."""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, Any
from trafficguard.speed.schema import SpeedEstimate


@dataclass
class SpeedLimitRule:
    """Configured speed limits for a specific camera location or road segment."""
    camera_id: str
    location_label: str = "Highway Sector 4"
    default_limit_kmph: float = 50.0
    class_limits: Dict[str, float] = field(default_factory=lambda: {
        "car": 60.0,
        "motorcycle": 50.0,
        "bus": 40.0,
        "truck": 40.0,
        "auto-rickshaw": 40.0,
    })

    def get_limit(self, vehicle_class: str) -> float:
        """Resolve applicable speed limit based on vehicle classification."""
        clean_class = (vehicle_class or "").lower().strip()
        return self.class_limits.get(clean_class, self.default_limit_kmph)


class QualityGate:
    """Multi-tier validation gate enforcing rigorous evidentiary standards before violation creation.
    
    Checks:
    1. Camera calibration profile is specified and valid.
    2. Vehicle track has sufficient observations (min_frames) to ensure tracking stability.
    3. Estimated speed is physically plausible (not stationary < 3 km/h and not outlier > 200 km/h).
    4. Duration is sufficiently long to reduce discretization noise.
    """

    def __init__(
        self,
        min_track_frames: int = 5,
        min_duration_sec: float = 0.2,
        min_speed_kmph: float = 5.0,
        max_speed_kmph: float = 200.0,
    ):
        self.min_track_frames = min_track_frames
        self.min_duration_sec = min_duration_sec
        self.min_speed_kmph = min_speed_kmph
        self.max_speed_kmph = max_speed_kmph

    def evaluate(
        self,
        speed_estimate: SpeedEstimate,
        calibration_valid: bool = True,
    ) -> Tuple[bool, str, str]:
        """Evaluate whether a speed measurement passes quality standards.
        
        Returns:
            (passes_gate, quality_status, rationale)
        """
        if not calibration_valid or not speed_estimate.calibration_profile_id:
            return False, "uncalibrated_camera", "Camera calibration profile missing or invalid."

        if speed_estimate.quality_status != "valid":
            return (
                False,
                speed_estimate.quality_status,
                f"Upstream speed quality status is '{speed_estimate.quality_status}'.",
            )

        if speed_estimate.window_frames < self.min_track_frames:
            return (
                False,
                "insufficient_track_length",
                f"Track has only {speed_estimate.window_frames} frames (minimum required: {self.min_track_frames}).",
            )

        if speed_estimate.duration_sec < self.min_duration_sec:
            return (
                False,
                "insufficient_duration",
                f"Track observation duration {speed_estimate.duration_sec:.2f}s is below {self.min_duration_sec}s threshold.",
            )

        if speed_estimate.speed_kmph < self.min_speed_kmph:
            return (
                False,
                "stationary_or_negligible",
                f"Speed {speed_estimate.speed_kmph:.1f} km/h is below active motion threshold.",
            )

        if speed_estimate.speed_kmph > self.max_speed_kmph:
            return (
                False,
                "implausible_outlier",
                f"Speed {speed_estimate.speed_kmph:.1f} km/h exceeds physical plausibility bound ({self.max_speed_kmph} km/h).",
            )

        return True, "valid", "Measurement meets all evidentiary quality requirements."


class SpeedRuleEngine:
    """Orchestrates speed limit lookup, quality gating, and violation determination."""

    def __init__(
        self,
        default_rule: Optional[SpeedLimitRule] = None,
        quality_gate: Optional[QualityGate] = None,
    ):
        self.rules: Dict[str, SpeedLimitRule] = {}
        self.default_rule = default_rule or SpeedLimitRule(camera_id="DEFAULT")
        self.quality_gate = quality_gate or QualityGate()

    def register_rule(self, rule: SpeedLimitRule) -> None:
        """Register location/camera-specific speed rule."""
        self.rules[rule.camera_id] = rule

    def get_rule_for_camera(self, camera_id: str) -> SpeedLimitRule:
        """Retrieve speed rule for camera, or fall back to default."""
        return self.rules.get(camera_id, self.default_rule)

    def assess_violation(
        self,
        speed_estimate: SpeedEstimate,
        camera_id: str,
        observation_id: str,
        event_timestamp: float,
        evidence_path: Optional[str] = None,
        calibration_valid: bool = True,
    ) -> Tuple[bool, Optional[Dict[str, Any]], str]:
        """Assess if an observation constitutes a qualified overspeeding violation.
        
        Returns:
            (is_violation, violation_dict_or_none, quality_notes)
        """
        passes, quality_status, rationale = self.quality_gate.evaluate(
            speed_estimate, calibration_valid=calibration_valid
        )

        rule = self.get_rule_for_camera(camera_id)
        speed_limit = rule.get_limit(speed_estimate.class_name)

        if not passes:
            return False, None, f"Quality gate rejected: {rationale}"

        if speed_estimate.speed_kmph <= speed_limit:
            return False, None, f"Within legal limit ({speed_estimate.speed_kmph:.1f} <= {speed_limit:.1f} km/h)"

        excess_speed = speed_estimate.speed_kmph - speed_limit

        violation_data = {
            "observation_id": observation_id,
            "speed_kmph": round(speed_estimate.speed_kmph, 2),
            "speed_limit_kmph": round(speed_limit, 1),
            "excess_speed_kmph": round(excess_speed, 2),
            "event_timestamp": round(event_timestamp, 3),
            "evidence_path": evidence_path,
            "calibration_profile_id": speed_estimate.calibration_profile_id,
            "measurement_quality": quality_status,
            "review_status": "pending_review",
            "reviewed_by": None,
            "reviewed_at": None,
            "review_notes": None,
            "api_lookup_status": "not_requested",
            "registered_owner": None,
            "complaint_pdf_path": None,
            "notice_status": "draft",
        }

        return True, violation_data, f"Overspeeding confirmed (+{excess_speed:.1f} km/h over {speed_limit:.1f} limit)"
