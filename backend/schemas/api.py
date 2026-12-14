"""Pydantic validation schemas for AI TrafficGuard FastAPI endpoints."""

from typing import Literal, Optional
from pydantic import BaseModel, Field


class ViolationReviewRequest(BaseModel):
    """Officer/reviewer decision payload for a flagged violation."""

    new_status: Literal["verified", "rejected", "needs_remeasurement"]
    review_notes: Optional[str] = Field(default=None, max_length=1000)
    corrected_plate: Optional[str] = Field(default=None, max_length=32)


class RegistryLookupRequestBody(BaseModel):
    """Request body for authorized vehicle registration lookup."""

    adapter_mode: Literal["disabled", "synthetic"] = "disabled"


class ComplaintDraftRequestBody(BaseModel):
    """Request body for ReportLab draft complaint PDF generation."""

    output_dir: str = Field(default="storage/reports", min_length=1, max_length=300)


class NoticeIssueRequestBody(BaseModel):
    """Request body to record an officially issued fine notice."""

    official_notice_number: str = Field(..., min_length=2, max_length=100)
    amount: float = Field(..., gt=0.0, le=100000.0)
    due_days: int = Field(default=30, ge=1, le=365)
    currency: str = Field(default="INR", min_length=3, max_length=10)


class PaymentReconcileRequestBody(BaseModel):
    """Request body for authoritative payment reconciliation or status update."""

    notice_id: str = Field(..., min_length=3, max_length=50)
    submitted_amount: float = Field(..., ge=0.0, le=100000.0)
    requested_status: Literal["paid", "partially_paid", "disputed", "cancelled", "overdue", "pending"]
    reconciliation_source: Literal[
        "official_payment_api",
        "department_record",
        "authorized_manual_confirmation",
        "unverified_manual",
    ]
    payment_reference: Optional[str] = Field(default=None, max_length=120)
    payment_provider: str = Field(default="DEPARTMENT_TREASURY", min_length=2, max_length=100)
    notes: Optional[str] = Field(default=None, max_length=500)
