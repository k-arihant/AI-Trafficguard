"""FastAPI application exposing AI TrafficGuard observation, violation, registry, notice, and payment APIs."""

from pathlib import Path
import sys
from typing import Any, Dict, Optional
from fastapi import Depends, FastAPI, HTTPException, Query, status

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
SRC_DIR = WORKSPACE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backend.schemas.api import (
    ComplaintDraftRequestBody,
    NoticeIssueRequestBody,
    PaymentReconcileRequestBody,
    RegistryLookupRequestBody,
    ViolationReviewRequest,
)
from backend.security.auth import ActorContext, OWNER_DATA_ROLES, get_actor_context, require_roles
from database.connection import (
    approve_violation_notice_draft,
    compute_fines_summary,
    generate_violation_complaint_draft,
    get_notice_payments,
    get_observation_by_id,
    get_violation_audit_logs,
    get_violation_by_id,
    init_db,
    issue_official_notice,
    load_fines_ledger_dataframe,
    load_observations_dataframe,
    load_violations_dataframe,
    perform_registry_lookup,
    reconcile_notice_payment,
    update_violation_review,
)

app = FastAPI(
    title="AI TrafficGuard API",
    description="Role-secured backend API for vehicle monitoring, violation review, complaint drafts, and fine reconciliation.",
    version="1.0.0",
)


def _redact_owner_fields(record: Dict[str, Any], actor: ActorContext) -> Dict[str, Any]:
    """Ensure registered-owner fields are returned only to authorized roles."""
    if actor.role not in OWNER_DATA_ROLES and "registered_owner" in record:
        record = dict(record)
        record["registered_owner"] = "[RESTRICTED — AUTHORIZED OFFICER/ADMIN ONLY]"
    return record


@app.on_event("startup")
def _startup() -> None:
    init_db()


@app.get("/health")
def health_check() -> Dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok", "service": "ai-trafficguard-api"}


@app.get("/api/dashboard/summary")
def dashboard_summary(actor: ActorContext = Depends(get_actor_context)) -> Dict[str, Any]:
    """Return aggregate metrics across Dashboards 1, 2, and 3."""
    obs_df = load_observations_dataframe()
    viol_df = load_violations_dataframe()
    fines_summary = compute_fines_summary()

    return {
        "actor": {"user_id": actor.user_id, "role": actor.role},
        "observations": {
            "total": int(len(obs_df)),
            "verified": int((obs_df["review_status"] == "verified").sum()) if not obs_df.empty else 0,
        },
        "violations": {
            "total": int(len(viol_df)),
            "pending_review": int((viol_df["review_status"] == "pending_review").sum()) if not viol_df.empty else 0,
            "verified": int((viol_df["review_status"] == "verified").sum()) if not viol_df.empty else 0,
        },
        "fines": fines_summary,
    }


@app.get("/api/observations")
def list_observations(
    search: Optional[str] = Query(default=None),
    vehicle_class: Optional[str] = Query(default=None),
    review_status: Optional[str] = Query(default=None),
    actor: ActorContext = Depends(get_actor_context),
) -> Dict[str, Any]:
    """Search and filter Dashboard 1 vehicle observations."""
    df = load_observations_dataframe(search_query=search, class_filter=vehicle_class, status_filter=review_status)
    items = df.to_dict(orient="records") if not df.empty else []
    return {"count": len(items), "items": items}


@app.get("/api/observations/{observation_id}")
def get_observation(
    observation_id: str,
    actor: ActorContext = Depends(get_actor_context),
) -> Dict[str, Any]:
    """Fetch a single observation by ID."""
    record = get_observation_by_id(observation_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Observation {observation_id} not found.")
    return record


@app.get("/api/violations")
def list_violations(
    search: Optional[str] = Query(default=None),
    review_status: Optional[str] = Query(default=None),
    vehicle_class: Optional[str] = Query(default=None),
    min_excess_speed: float = Query(default=0.0, ge=0.0),
    actor: ActorContext = Depends(get_actor_context),
) -> Dict[str, Any]:
    """List potential and verified overspeeding cases (owner fields RBAC-filtered)."""
    df = load_violations_dataframe(
        search_query=search,
        status_filter=review_status,
        class_filter=vehicle_class,
        min_excess_speed=min_excess_speed,
    )
    items = [_redact_owner_fields(r, actor) for r in df.to_dict(orient="records")] if not df.empty else []
    return {"count": len(items), "items": items}


@app.get("/api/violations/{violation_id}")
def get_violation(
    violation_id: str,
    actor: ActorContext = Depends(get_actor_context),
) -> Dict[str, Any]:
    """Fetch full violation case details (owner fields RBAC-filtered)."""
    record = get_violation_by_id(violation_id)
    if not record:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Violation {violation_id} not found.")
    return _redact_owner_fields(record, actor)


@app.post("/api/violations/{violation_id}/review")
def review_violation(
    violation_id: str,
    body: ViolationReviewRequest,
    actor: ActorContext = Depends(require_roles("reviewer", "officer", "admin")),
) -> Dict[str, Any]:
    """Approve, reject, or request re-measurement on a violation case."""
    ok = update_violation_review(
        violation_id=violation_id,
        new_status=body.new_status,
        reviewed_by=actor.user_id,
        review_notes=body.review_notes,
        corrected_plate=body.corrected_plate,
    )
    if not ok:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Violation {violation_id} not found.")
    return {"status": "ok", "violation_id": violation_id, "review_status": body.new_status}


@app.post("/api/violations/{violation_id}/registry-lookup")
def registry_lookup(
    violation_id: str,
    body: RegistryLookupRequestBody,
    actor: ActorContext = Depends(require_roles("officer", "admin")),
) -> Dict[str, Any]:
    """Execute an authorized department vehicle registration lookup."""
    res = perform_registry_lookup(
        violation_id=violation_id,
        requesting_user_id=actor.user_id,
        requesting_role=actor.role,
        adapter_mode=body.adapter_mode,
    )
    if res["status"] == "denied":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=res["detail"])
    if res["status"] == "failed" and "not found" in res.get("detail", "").lower():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=res["detail"])
    return res


@app.post("/api/violations/{violation_id}/complaint-draft")
def create_complaint_draft(
    violation_id: str,
    body: ComplaintDraftRequestBody,
    actor: ActorContext = Depends(require_roles("officer", "admin")),
) -> Dict[str, Any]:
    """Generate a ReportLab DRAFT complaint PDF for a verified violation."""
    res = generate_violation_complaint_draft(
        violation_id=violation_id,
        generated_by=actor.user_id,
        requesting_role=actor.role,
        output_dir=body.output_dir,
    )
    if res["status"] == "denied":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=res["detail"])
    if res["status"] == "failed":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=res["detail"])
    return res


@app.post("/api/violations/{violation_id}/approve-draft")
def approve_complaint_draft(
    violation_id: str,
    actor: ActorContext = Depends(require_roles("officer", "admin")),
) -> Dict[str, Any]:
    """Approve a generated complaint PDF draft for official notice issuance."""
    res = approve_violation_notice_draft(
        violation_id=violation_id,
        approved_by=actor.user_id,
        requesting_role=actor.role,
    )
    if res["status"] == "denied":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=res["detail"])
    if res["status"] == "failed":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=res["detail"])
    return res


@app.post("/api/notices/{violation_id}/issue")
def issue_notice(
    violation_id: str,
    body: NoticeIssueRequestBody,
    actor: ActorContext = Depends(require_roles("officer", "admin")),
) -> Dict[str, Any]:
    """Record an officially issued fine notice for an approved violation draft."""
    res = issue_official_notice(
        violation_id=violation_id,
        official_notice_number=body.official_notice_number,
        amount=body.amount,
        issued_by=actor.user_id,
        requesting_role=actor.role,
        due_days=body.due_days,
        currency=body.currency,
    )
    if res["status"] == "denied":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=res["detail"])
    if res["status"] in {"invalid", "exists"}:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=res["detail"])
    if res["status"] == "failed":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=res["detail"])
    return res


@app.get("/api/notices")
def list_notices(
    search: Optional[str] = Query(default=None),
    payment_status: Optional[str] = Query(default=None),
    actor: ActorContext = Depends(get_actor_context),
) -> Dict[str, Any]:
    """Search issued fine notices and authoritative balances."""
    df = load_fines_ledger_dataframe(search_query=search, status_filter=payment_status)
    items = df.to_dict(orient="records") if not df.empty else []
    return {"count": len(items), "items": items}


@app.get("/api/payments")
def list_payments(
    notice_id: str = Query(..., min_length=3),
    actor: ActorContext = Depends(get_actor_context),
) -> Dict[str, Any]:
    """List payment and reconciliation entries for a notice."""
    items = get_notice_payments(notice_id)
    return {"notice_id": notice_id, "count": len(items), "items": items}


@app.post("/api/payments/reconcile")
def reconcile_payment(
    body: PaymentReconcileRequestBody,
    actor: ActorContext = Depends(require_roles("officer", "admin")),
) -> Dict[str, Any]:
    """Reconcile a payment or administrative status change through authoritative rules."""
    res = reconcile_notice_payment(
        notice_id=body.notice_id,
        submitted_amount=body.submitted_amount,
        requested_status=body.requested_status,
        reconciliation_source=body.reconciliation_source,
        payment_reference=body.payment_reference,
        actor_id=actor.user_id,
        actor_role=actor.role,
        payment_provider=body.payment_provider,
        notes=body.notes,
    )
    if res["status"] == "denied":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=res["detail"])
    if res["status"] == "invalid":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=res["detail"])
    if res["status"] == "failed":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=res["detail"])
    return res


@app.get("/api/audit-logs/{violation_id}")
def get_audit_logs(
    violation_id: str,
    actor: ActorContext = Depends(require_roles("reviewer", "officer", "admin")),
) -> Dict[str, Any]:
    """Retrieve immutable audit logs for a violation and its linked observation."""
    logs = get_violation_audit_logs(violation_id)
    return {"violation_id": violation_id, "count": len(logs), "items": logs}
