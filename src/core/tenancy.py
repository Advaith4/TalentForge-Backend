import json
from contextvars import ContextVar
from dataclasses import dataclass

from sqlalchemy import or_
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
    tenant_slug: str = DEFAULT_TENANT_SLUG
    tenant_name: str = ""
    membership_id: int | None = None
    accent: str | None = None
    access_generation: int = 0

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


def tenant_switching_enabled() -> bool:
    return settings.TENANT_SWITCHING_ENABLED and settings.TENANT_ISOLATION_MODE == "enforced"


def _tenant_query(user: User):
    return (
        select(Tenant, TenantMembership)
        .outerjoin(TenantMembership, (TenantMembership.tenant_id == Tenant.id)
                   & (TenantMembership.user_id == user.id))
        .where(Tenant.status == "active")
    )


def resolve_tenant_context(session: Session, user: User, public_id: str | None = None) -> TenantContext | None:
    if not user.is_active:
        return None
    statement = _tenant_query(user)
    if public_id is None:
        statement = statement.where(Tenant.slug == DEFAULT_TENANT_SLUG)
    else:
        statement = statement.where(Tenant.public_id == public_id)
        if not tenant_switching_enabled():
            statement = statement.where(Tenant.slug == DEFAULT_TENANT_SLUG)
    row = session.exec(statement).one_or_none()
    return _context_for(user, *row) if row else None


def list_tenant_contexts(session: Session, user: User) -> list[TenantContext]:
    if not user.is_active:
        return []
    statement = _tenant_query(user)
    if tenant_switching_enabled():
        statement = statement.where(or_(Tenant.slug == DEFAULT_TENANT_SLUG, TenantMembership.status == "active"))
    else:
        statement = statement.where(Tenant.slug == DEFAULT_TENANT_SLUG)
    rows = session.exec(statement.order_by(Tenant.name, Tenant.public_id))
    return [context for tenant, membership in rows if (context := _context_for(user, tenant, membership))]


def resolve_default_tenant(session: Session, user: User) -> TenantContext | None:
    return resolve_tenant_context(session, user)


def _context_for(user: User, tenant: Tenant, membership: TenantMembership | None) -> TenantContext | None:
    if membership is None:
        if tenant.slug != DEFAULT_TENANT_SLUG or (user.role or "").lower() != "candidate":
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
    tenant_settings = json.loads(tenant.settings or "{}")
    ai_settings = tenant_settings.get("ai") or {}
    return TenantContext(
        tenant.id, tenant.public_id, actor, role, ai_settings.get("monthly_token_limit"), tenant.slug, tenant.name,
        membership.id if membership else None,
        (tenant_settings.get("branding") or {}).get("accent"),
        tenant.access_generation,
    )
