"""Authorized vehicle registry lookup adapters and RBAC guardrails."""

from trafficguard.registry.schema import (
    ALLOWED_REGISTRY_ROLES,
    RegistryLookupRequest,
    RegistryLookupResult,
)
from trafficguard.registry.adapter import (
    VehicleRegistryAdapter,
    OfficialDepartmentRegistryAdapter,
    SyntheticMockRegistryAdapter,
    RegistryService,
)

__all__ = [
    "ALLOWED_REGISTRY_ROLES",
    "RegistryLookupRequest",
    "RegistryLookupResult",
    "VehicleRegistryAdapter",
    "OfficialDepartmentRegistryAdapter",
    "SyntheticMockRegistryAdapter",
    "RegistryService",
]
