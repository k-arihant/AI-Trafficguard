"""Server-side authentication and role-based access control (RBAC)."""

from dataclasses import dataclass
from typing import Callable, FrozenSet, Optional
from fastapi import Depends, Header, HTTPException, status


VALID_ROLES: FrozenSet[str] = frozenset({"admin", "officer", "reviewer", "read_only"})
OWNER_DATA_ROLES: FrozenSet[str] = frozenset({"admin", "officer"})


@dataclass(frozen=True)
class ActorContext:
    """Authenticated caller identity and server-verified role."""

    user_id: str
    role: str


def get_actor_context(
    x_user_id: Optional[str] = Header(default=None),
    x_user_role: Optional[str] = Header(default=None),
) -> ActorContext:
    """Validate caller identity headers on every protected route."""
    user_id = (x_user_id or "").strip()
    role = (x_user_role or "").strip().lower()

    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-User-Id authentication header.",
        )

    if role not in VALID_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Invalid or missing X-User-Role '{x_user_role}'. Allowed: {sorted(VALID_ROLES)}.",
        )

    return ActorContext(user_id=user_id, role=role)


def require_roles(*allowed_roles: str) -> Callable[[ActorContext], ActorContext]:
    """Dependency enforcing that the caller holds one of the allowed roles."""
    allowed = frozenset(r.lower() for r in allowed_roles)

    def _dependency(actor: ActorContext = Depends(get_actor_context)) -> ActorContext:
        if actor.role not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{actor.role}' is not permitted for this action. Required: {sorted(allowed)}.",
            )
        return actor

    return _dependency
