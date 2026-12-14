"""Schemas for authorized vehicle registry lookup requests and responses."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, FrozenSet, Optional


ALLOWED_REGISTRY_ROLES: FrozenSet[str] = frozenset({"officer", "admin"})


@dataclass(frozen=True)
class RegistryLookupRequest:
    """Structured request for an authorized vehicle registration lookup."""

    violation_id: str
    plate_number: str
    requesting_user_id: str
    requesting_role: str
    violation_review_status: str
    purpose: str = "overspeeding_case_review"


@dataclass
class RegistryLookupResult:
    """Audit-ready response from a vehicle registry provider."""

    violation_id: str
    plate_submitted: str
    provider_name: str
    provider_reference: Optional[str]
    response_status: str  # successful, unavailable, denied, failed
    access_audit_reference: str
    request_timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    response_timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    registered_owner_name: Optional[str] = None
    permitted_vehicle_fields: Dict[str, Any] = field(default_factory=dict)
    is_simulation: bool = False
    error_detail: Optional[str] = None

    @property
    def succeeded(self) -> bool:
        """True when permitted registration fields were returned."""
        return self.response_status == "successful"
