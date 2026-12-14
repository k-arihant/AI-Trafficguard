"""Authoritative fine and payment reconciliation service."""

from datetime import datetime, timezone
from typing import Iterable, Mapping, Tuple

from trafficguard.payments.schema import (
    ALLOWED_PAYMENT_ROLES,
    AUTHORITATIVE_SOURCES,
    PAYMENT_STATUSES,
    PaymentReconciliationRequest,
    PaymentReconciliationResult,
)


def compute_authoritative_balance(
    notice_amount: float,
    payment_records: Iterable[Mapping[str, object]],
) -> Tuple[float, float]:
    """Compute (confirmed_paid, outstanding_balance) from authoritative records only.

    Unverified manual records are deliberately excluded from confirmed_paid so
    that unverified UI clicks never reduce the authoritative balance owed.
    """
    confirmed = 0.0
    for rec in payment_records:
        is_auth = bool(rec.get("is_authoritative", False))
        status = str(rec.get("payment_status", "")).lower()
        if is_auth and status in {"paid", "partially_paid"}:
            confirmed += float(rec.get("amount") or 0.0)

    confirmed = round(min(confirmed, max(0.0, float(notice_amount))), 2)
    outstanding = round(max(0.0, float(notice_amount) - confirmed), 2)
    return confirmed, outstanding


class PaymentReconciliationService:
    """Enforces authoritative payment rules, RBAC, and valid status transitions."""

    def reconcile(self, req: PaymentReconciliationRequest) -> PaymentReconciliationResult:
        now = datetime.now(timezone.utc)
        role = (req.actor_role or "").strip().lower()
        source = (req.reconciliation_source or "").strip().lower()
        target_status = (req.requested_status or "").strip().lower()
        ref = (req.payment_reference or "").strip()

        if role not in ALLOWED_PAYMENT_ROLES:
            return PaymentReconciliationResult(
                accepted=False,
                resulting_payment_status="denied",
                confirmed_amount_delta=0.0,
                is_authoritative=False,
                reconciled_at=now,
                detail=(
                    f"Access denied for role '{req.actor_role}'. "
                    f"Only {sorted(ALLOWED_PAYMENT_ROLES)} may update fine/payment records."
                ),
            )

        if target_status not in PAYMENT_STATUSES:
            return PaymentReconciliationResult(
                accepted=False,
                resulting_payment_status="invalid",
                confirmed_amount_delta=0.0,
                is_authoritative=False,
                reconciled_at=now,
                detail=f"Unsupported payment status '{req.requested_status}'.",
            )

        # Administrative dispute / cancellation transitions
        if target_status in {"disputed", "cancelled"}:
            is_auth = source in AUTHORITATIVE_SOURCES
            return PaymentReconciliationResult(
                accepted=True,
                resulting_payment_status=target_status,
                confirmed_amount_delta=0.0,
                is_authoritative=is_auth,
                resulting_notice_status=target_status,
                reconciled_at=now,
                detail=f"Notice marked '{target_status}' via {source}.",
            )

        if target_status in {"pending", "overdue"}:
            return PaymentReconciliationResult(
                accepted=True,
                resulting_payment_status=target_status,
                confirmed_amount_delta=0.0,
                is_authoritative=True,
                reconciled_at=now,
                detail=f"Payment status updated to '{target_status}'.",
            )

        # Payment recording (paid / partially_paid / manually_recorded_unverified)
        if req.submitted_amount <= 0:
            return PaymentReconciliationResult(
                accepted=False,
                resulting_payment_status="invalid",
                confirmed_amount_delta=0.0,
                is_authoritative=False,
                reconciled_at=now,
                detail="Submitted payment amount must be greater than zero.",
            )

        # Critical guardrail: unverified manual entries NEVER mark a fine as confirmed paid.
        if source not in AUTHORITATIVE_SOURCES or target_status == "manually_recorded_unverified":
            return PaymentReconciliationResult(
                accepted=True,
                resulting_payment_status="manually_recorded_unverified",
                confirmed_amount_delta=0.0,
                is_authoritative=False,
                reconciled_at=now,
                detail=(
                    "Recorded as 'Manually Recorded — Awaiting Verification'. "
                    "An official payment API callback or verified department record is required "
                    "before marking the fine as paid."
                ),
            )

        if not ref:
            return PaymentReconciliationResult(
                accepted=False,
                resulting_payment_status="invalid",
                confirmed_amount_delta=0.0,
                is_authoritative=False,
                reconciled_at=now,
                detail="Authoritative reconciliation requires an official payment/transaction reference ID.",
            )

        remaining = max(0.0, round(req.notice_amount - req.already_confirmed_paid, 2))
        applied_delta = round(min(req.submitted_amount, remaining), 2)
        new_total_paid = round(req.already_confirmed_paid + applied_delta, 2)
        final_status = "paid" if new_total_paid >= round(req.notice_amount, 2) else "partially_paid"

        return PaymentReconciliationResult(
            accepted=True,
            resulting_payment_status=final_status,
            confirmed_amount_delta=applied_delta,
            is_authoritative=True,
            reconciled_at=now,
            detail=(
                f"Authoritatively reconciled {applied_delta:.2f} via {source} "
                f"(ref={ref}); status={final_status}."
            ),
        )
