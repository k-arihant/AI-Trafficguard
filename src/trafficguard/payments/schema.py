"""Schemas and constants for authoritative fine and payment tracking."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import FrozenSet, Optional


ALLOWED_PAYMENT_ROLES: FrozenSet[str] = frozenset({"officer", "admin"})

NOTICE_STATUSES: FrozenSet[str] = frozenset(
    {"approved", "issued", "served", "cancelled", "disputed"}
)

PAYMENT_STATUSES: FrozenSet[str] = frozenset(
    {
        "pending",
        "paid",
        "partially_paid",
        "overdue",
        "disputed",
        "cancelled",
        "manually_recorded_unverified",
    }
)

AUTHORITATIVE_SOURCES: FrozenSet[str] = frozenset(
    {
        "official_payment_api",
        "department_record",
        "authorized_manual_confirmation",
    }
)


@dataclass(frozen=True)
class PaymentReconciliationRequest:
    """Request to record or reconcile a fine payment or notice status update."""

    notice_id: str
    notice_amount: float
    already_confirmed_paid: float
    submitted_amount: float
    requested_status: str  # paid, partially_paid, disputed, cancelled, overdue, pending
    reconciliation_source: str  # official_payment_api, department_record, authorized_manual_confirmation, unverified_manual
    payment_reference: Optional[str]
    payment_provider: str
    actor_id: str
    actor_role: str
    notes: Optional[str] = None


@dataclass
class PaymentReconciliationResult:
    """Outcome of authoritative payment reconciliation checks."""

    accepted: bool
    resulting_payment_status: str
    confirmed_amount_delta: float
    is_authoritative: bool
    resulting_notice_status: Optional[str] = None
    reconciled_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    detail: str = ""
