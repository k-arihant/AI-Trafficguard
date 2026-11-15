"""Class mapping and vehicle taxonomy configuration."""

from typing import Dict, List, Optional


# Standard COCO 80-class mapping for traffic vehicles
COCO_VEHICLE_CLASS_IDS: Dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Standardized AI TrafficGuard vehicle taxonomy
STANDARD_VEHICLE_CLASSES: List[str] = [
    "car",
    "motorcycle",
    "bus",
    "truck",
    "auto-rickshaw",
    "other_vehicle",
]


class VehicleClassMapper:
    """Maps model-specific class IDs and labels to AI TrafficGuard's canonical taxonomy."""

    def __init__(self, mapping: Optional[Dict[int, str]] = None):
        """Initialize mapper.

        Args:
            mapping: Optional custom dictionary mapping class_id -> canonical_class_name.
                     Defaults to COCO vehicle classes.
        """
        self._mapping = mapping if mapping is not None else dict(COCO_VEHICLE_CLASS_IDS)

    @property
    def target_class_ids(self) -> List[int]:
        """List of integer class IDs filtered by this mapper."""
        return list(self._mapping.keys())

    @property
    def target_class_names(self) -> List[str]:
        """List of canonical class names recognized by this mapper."""
        return list(set(self._mapping.values()))

    def map_class_id(self, class_id: int, raw_name: Optional[str] = None) -> Optional[str]:
        """Map a model class ID to canonical vehicle class name.

        Args:
            class_id: Model's numeric class ID.
            raw_name: Optional model label (e.g. 'auto_rickshaw', 'tuk_tuk').

        Returns:
            Canonical vehicle class name or None if not a tracked vehicle class.
        """
        if class_id in self._mapping:
            return self._mapping[class_id]

        # Name-based heuristic fallback for custom models
        if raw_name:
            norm = raw_name.lower().replace("-", "_").replace(" ", "_")
            if "rickshaw" in norm or "tuk" in norm or "auto" in norm:
                return "auto-rickshaw"
            if "car" in norm or "sedan" in norm or "suv" in norm:
                return "car"
            if "bike" in norm or "motor" in norm or "scooter" in norm:
                return "motorcycle"
            if "bus" in norm:
                return "bus"
            if "truck" in norm or "lorry" in norm:
                return "truck"

        return None
