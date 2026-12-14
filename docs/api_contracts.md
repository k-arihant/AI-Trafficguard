# AI TrafficGuard — FastAPI Contracts

Implemented in [backend/main.py](file:///D:/desktop/Project/Ai%20Trafficguard/backend/main.py) with Pydantic schemas in [backend/schemas/api.py](file:///D:/desktop/Project/Ai%20Trafficguard/backend/schemas/api.py) and server-side RBAC in [backend/security/auth.py](file:///D:/desktop/Project/Ai%20Trafficguard/backend/security/auth.py).

## Authentication & RBAC Headers

All `/api/*` endpoints require:
- `X-User-Id`: Non-empty user/officer identifier (`401` if missing)
- `X-User-Role`: One of `admin`, `officer`, `reviewer`, `read_only` (`403` if missing/invalid)

`registered_owner` values returned on `/api/violations` are automatically redacted unless `X-User-Role` is `officer` or `admin`.

## Endpoints

| Method | Endpoint | Allowed Roles | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | Public | Liveness check |
| `GET` | `/api/dashboard/summary` | Any valid role | Aggregate observation, violation, and authoritative fine metrics |
| `GET` | `/api/observations` | Any valid role | Search/filter Dashboard 1 observations |
| `GET` | `/api/observations/{observation_id}` | Any valid role | Single observation detail |
| `GET` | `/api/violations` | Any valid role | List violations (owner field masked for non-officer/admin) |
| `GET` | `/api/violations/{violation_id}` | Any valid role | Single violation detail (owner field masked for non-officer/admin) |
| `POST` | `/api/violations/{violation_id}/review` | `reviewer`, `officer`, `admin` | Apply `verified`, `rejected`, or `needs_remeasurement` decision + optional plate correction |
| `POST` | `/api/violations/{violation_id}/registry-lookup` | `officer`, `admin` | Execute registry lookup (`disabled` or `synthetic` demo adapter) |
| `POST` | `/api/violations/{violation_id}/complaint-draft` | `officer`, `admin` | Generate ReportLab `DRAFT — NOT ISSUED` PDF |
| `POST` | `/api/violations/{violation_id}/approve-draft` | `officer`, `admin` | Mark draft `approved` for official dispatch |
| `POST` | `/api/notices/{violation_id}/issue` | `officer`, `admin` | Record officially issued notice in `notices` |
| `GET` | `/api/notices` | Any valid role | Search issued notices and authoritative balances |
| `GET` | `/api/payments` | Any valid role | List payment/reconciliation records for `notice_id` |
| `POST` | `/api/payments/reconcile` | `officer`, `admin` | Reconcile payment or dispute/cancellation status |
| `GET` | `/api/audit-logs/{violation_id}` | `reviewer`, `officer`, `admin` | Fetch immutable `audit_logs` entries for a case |
