"""Provider adapters and access-controlled service for vehicle registry lookups."""

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import hashlib
import os
import uuid
from typing import Dict, Optional

from trafficguard.registry.schema import (
    ALLOWED_REGISTRY_ROLES,
    RegistryLookupRequest,
    RegistryLookupResult,
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _new_audit_ref(violation_id: str) -> str:
    short_id = uuid.uuid4().hex[:10].upper()
    return f"AUD-REG-{violation_id}-{short_id}"


class VehicleRegistryAdapter(ABC):
    """Abstract interface for department vehicle registration providers."""

    provider_name: str = "UNSPECIFIED"
    is_simulation: bool = False

    @abstractmethod
    def lookup(self, plate_number: str, violation_id: str, audit_ref: str) -> RegistryLookupResult:
        """Look up permitted registration fields for a normalized plate number."""


class OfficialDepartmentRegistryAdapter(VehicleRegistryAdapter):
    """Adapter for an officially authorized vehicle-registration API.

    Disabled by default unless formal authorization and sandbox/production
    credentials are provided via environment variables:
      - TRAFFICGUARD_REGISTRY_AUTHORIZED=true
      - TRAFFICGUARD_REGISTRY_URL=<official-endpoint>
      - TRAFFICGUARD_REGISTRY_TOKEN=<bearer-token>
    """

    provider_name = "OFFICIAL_DEPARTMENT_API"
    is_simulation = False

    def __init__(
        self,
        api_url: Optional[str] = None,
        api_token: Optional[str] = None,
        authorized: Optional[bool] = None,
    ):
        self.api_url = api_url if api_url is not None else os.getenv("TRAFFICGUARD_REGISTRY_URL", "").strip()
        self.api_token = api_token if api_token is not None else os.getenv("TRAFFICGUARD_REGISTRY_TOKEN", "").strip()
        if authorized is None:
            self.authorized = os.getenv("TRAFFICGUARD_REGISTRY_AUTHORIZED", "false").lower() == "true"
        else:
            self.authorized = authorized

    def is_configured(self) -> bool:
        """Return True only when formal authorization and endpoint credentials exist."""
        return bool(self.authorized and self.api_url and self.api_token)

    def lookup(self, plate_number: str, violation_id: str, audit_ref: str) -> RegistryLookupResult:
        now = _utc_now()
        if not self.is_configured():
            return RegistryLookupResult(
                violation_id=violation_id,
                plate_submitted=plate_number,
                provider_name=self.provider_name,
                provider_reference=None,
                response_status="unavailable",
                access_audit_reference=audit_ref,
                request_timestamp=now,
                response_timestamp=now,
                is_simulation=False,
                error_detail=(
                    "Official department API lookup is disabled: formal authorization, "
                    "TRAFFICGUARD_REGISTRY_URL, and TRAFFICGUARD_REGISTRY_TOKEN are required."
                ),
            )

        # Official HTTP transport must implement the authority's signed API contract.
        return RegistryLookupResult(
            violation_id=violation_id,
            plate_submitted=plate_number,
            provider_name=self.provider_name,
            provider_reference=None,
            response_status="unavailable",
            access_audit_reference=audit_ref,
            request_timestamp=now,
            response_timestamp=now,
            is_simulation=False,
            error_detail="Official sandbox transport not bound to an authority contract yet.",
        )


class SyntheticMockRegistryAdapter(VehicleRegistryAdapter):
    """Clearly labelled synthetic demo adapter for prototype workflow validation.

    Never returns real personal data. Generates deterministic synthetic owner
    placeholders labelled '[SYNTHETIC DEMO]' for testing and demonstrations.
    """

    provider_name = "SYNTHETIC_DEMO_ADAPTER"
    is_simulation = True

    _DEMO_RECORDS: Dict[str, Dict[str, str]] = {
        "DL01AB1234": {
            "registered_owner_name": "Demo Owner A [SYNTHETIC DEMO]",
            "vehicle_make_model": "Sedan (Synthetic Sample)",
            "registration_state": "DL",
            "registration_status": "ACTIVE_DEMO",
        },
        "DL99XX9999": {
            "registered_owner_name": "Demo Owner B [SYNTHETIC DEMO]",
            "vehicle_make_model": "Hatchback (Synthetic Sample)",
            "registration_state": "DL",
            "registration_status": "ACTIVE_DEMO",
        },
    }

    def lookup(self, plate_number: str, violation_id: str, audit_ref: str) -> RegistryLookupResult:
        now = _utc_now()
        normalized = (plate_number or "").strip().upper()
        if not normalized or normalized == "UNREADABLE":
            return RegistryLookupResult(
                violation_id=violation_id,
                plate_submitted=normalized or "UNREADABLE",
                provider_name=self.provider_name,
                provider_reference=None,
                response_status="failed",
                access_audit_reference=audit_ref,
                request_timestamp=now,
                response_timestamp=now,
                is_simulation=True,
                error_detail="Valid reviewed plate text is required before registry lookup.",
            )

        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:8].upper()
        record = self._DEMO_RECORDS.get(
            normalized,
            {
                "registered_owner_name": f"Synthetic Owner #{digest[:4]} [SYNTHETIC DEMO]",
                "vehicle_make_model": "Registered Vehicle (Synthetic Demo)",
                "registration_state": normalized[:2] if len(normalized) >= 2 and normalized[:2].isalpha() else "XX",
                "registration_status": "ACTIVE_DEMO",
            },
        )

        return RegistryLookupResult(
            violation_id=violation_id,
            plate_submitted=normalized,
            provider_name=self.provider_name,
            provider_reference=f"SIM-REF-{digest}",
            response_status="successful",
            access_audit_reference=audit_ref,
            request_timestamp=now,
            response_timestamp=now,
            registered_owner_name=record["registered_owner_name"],
            permitted_vehicle_fields={
                "vehicle_make_model": record["vehicle_make_model"],
                "registration_state": record["registration_state"],
                "registration_status": record["registration_status"],
                "simulation_notice": "Synthetic test data only — not an official government record.",
            },
            is_simulation=True,
        )


class RegistryService:
    """Enforces review gates and role-based access control around registry lookups."""

    def __init__(self, adapter: Optional[VehicleRegistryAdapter] = None):
        self.adapter = adapter or OfficialDepartmentRegistryAdapter()

    def execute_lookup(self, request: RegistryLookupRequest) -> RegistryLookupResult:
        """Validate role and verification status before calling the configured adapter."""
        now = _utc_now()
        audit_ref = _new_audit_ref(request.violation_id)
        role = (request.requesting_role or "").strip().lower()

        if role not in ALLOWED_REGISTRY_ROLES:
            return RegistryLookupResult(
                violation_id=request.violation_id,
                plate_submitted=request.plate_number,
                provider_name=self.adapter.provider_name,
                provider_reference=None,
                response_status="denied",
                access_audit_reference=audit_ref,
                request_timestamp=now,
                response_timestamp=now,
                is_simulation=self.adapter.is_simulation,
                error_detail=(
                    f"Access denied for role '{request.requesting_role}'. "
                    f"Allowed roles: {sorted(ALLOWED_REGISTRY_ROLES)}."
                ),
            )

        if (request.violation_review_status or "").strip().lower() != "verified":
            return RegistryLookupResult(
                violation_id=request.violation_id,
                plate_submitted=request.plate_number,
                provider_name=self.adapter.provider_name,
                provider_reference=None,
                response_status="denied",
                access_audit_reference=audit_ref,
                request_timestamp=now,
                response_timestamp=now,
                is_simulation=self.adapter.is_simulation,
                error_detail=(
                    f"Violation must be 'verified' by an officer before registry lookup "
                    f"(current status: '{request.violation_review_status}')."
                ),
            )

        return self.adapter.lookup(
            plate_number=request.plate_number,
            violation_id=request.violation_id,
            audit_ref=audit_ref,
        )
