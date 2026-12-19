import json
from contextvars import ContextVar
from dataclasses import dataclass

from sqlmodel import Session, select

from src.config import settings
from src.models import USER_ROLES, Tenant, TenantMembership, User

DEFAULT_TENANT_SLUG = "default"
_LEGACY_ROLES = {"tenant_admin": "admin", "tenant_owner": "admin"}


@dataclass(frozen=True)
class TenantContext:
    tenant_id: int
    tenant_public_id: str
    user: User
    role: str
    monthly_token_limit: int | None = None

    @property
    def legacy_role(self) -> str:
        return _LEGACY_ROLES.get(self.role, self.role)


current_tenant: ContextVar[TenantContext | None] = ContextVar("current_tenant", default=None)


def tenant_work_key(key: str, *, user_id: int | None = None) -> str:
    """Separate process-local AI state by organization and by its owning user."""
    context = current_tenant.get()
    if context is None and settings.TENANT_ISOLATION_MODE == "enforced":
        raise PermissionError("Tenant context is required for AI state")
    tenant = context.tenant_id if context is not None else "unscoped"
    owner = user_id if user_id is not None else (context.user.id if context is not None else None)
    return f"t:{tenant}:u:{owner if owner is not None else 'system'}:{key}"


def resolve_default_tenant(session: Session, user: User) -> TenantContext | None:
    if not user.is_active:
        return None

    statement = (
        select(Tenant, TenantMembership)
        .outerjoin(TenantMembership, (TenantMembership.tenant_id == Tenant.id)
                   & (TenantMembership.user_id == user.id))
        .where(Tenant.slug == DEFAULT_TENANT_SLUG, Tenant.status == "active")
    )
    row = session.exec(statement).one_or_none()
    if row is None:
        return None
    tenant, membership = row
    if membership is None:
        if (user.role or "").lower() != "candidate":
            return None
        role = "candidate"
    else:
        if membership.status != "active":
            return None
        role = membership.role

    if _LEGACY_ROLES.get(role, role) not in USER_ROLES:
        return None
    # Legacy route/service checks receive the effective role without changing the database identity.
    actor = user.model_copy(update={"role": _LEGACY_ROLES.get(role, role)})
    ai_settings = json.loads(tenant.settings or "{}").get("ai") or {}
    return TenantContext(tenant.id, tenant.public_id, actor, role, ai_settings.get("monthly_token_limit"))
