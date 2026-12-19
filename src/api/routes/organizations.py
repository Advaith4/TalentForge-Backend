import json
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlmodel import Session, select, text

from src.api.dependencies import get_tenant_context
from src.config import settings
from src.core.tenancy import TenantContext, tenant_switching_enabled
from src.database.connection import get_session
from src.models import AuditLog, Tenant, TenantMembership, User
from src.services import organizations
from src.shared.pagination import build_paginated_response, paginate_query

router = APIRouter(prefix="/api", tags=["organizations"])
Database = Annotated[Session, Depends(get_session)]
Actor = Annotated[TenantContext, Depends(get_tenant_context)]
StaffRole = Literal["tenant_admin", "hr", "manager", "employee"]


class OrganizationCreate(BaseModel):
    name: str = Field(min_length=2, max_length=200)
    slug: str = Field(min_length=3, max_length=63, pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


class InvitationCreate(BaseModel):
    email: str = Field(max_length=255, pattern=r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
    role: StaffRole


class InvitationAccept(BaseModel):
    token: str = Field(min_length=43, max_length=43, pattern=r"^[A-Za-z0-9_-]+$")


class MemberUpdate(BaseModel):
    role: StaffRole | None = None
    status: Literal["active", "disabled"] | None = None


class OrganizationSettings(BaseModel):
    name: str = Field(min_length=2, max_length=200)
    accent: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    monthly_token_limit: int | None = Field(default=None, ge=0, le=10**12)
    trace_retention_days: int | None = Field(default=None, ge=1, le=3650)


class DeletionRequest(BaseModel):
    confirm_slug: str = Field(min_length=1, max_length=63)


def require_organizations():
    if not tenant_switching_enabled():
        raise HTTPException(status_code=404, detail="Organization feature unavailable")


def organization_admin(context: Actor) -> TenantContext:
    require_organizations()
    if context.role not in {"tenant_owner", "tenant_admin"}:
        raise HTTPException(status_code=403, detail="Organization administrator required")
    return context


Administrator = Annotated[TenantContext, Depends(organization_admin)]


@router.post("/organizations/deletion", status_code=202)
def request_deletion(req: DeletionRequest, session: Database, context: Administrator):
    if not settings.TENANT_DELETION_REQUESTS_ENABLED:
        raise HTTPException(status_code=404, detail="Organization deletion requests are unavailable")
    if context.role != "tenant_owner":
        raise HTTPException(status_code=403, detail="Only an owner can request organization deletion")
    if req.confirm_slug != context.tenant_slug:
        raise HTTPException(status_code=422, detail="Enter the current organization URL slug to confirm")
    due_at = session.connection().execute(
        text("SELECT public.tf_schedule_organization_deletion(:slug)"), {"slug": req.confirm_slug},
    ).scalar_one()
    if due_at is None:
        raise HTTPException(status_code=409, detail="Organization deletion cannot be scheduled")
    session.add(AuditLog(user_id=context.user.id, action="ORGANIZATION_DELETION_REQUESTED",
                         resource_type="tenant", resource_id=context.tenant_id,
                         details=json.dumps({"deletion_due_at": due_at.isoformat()})))
    session.commit()
    return {"status": "pending_deletion", "deletion_due_at": due_at}


@router.post("/organizations", status_code=201)
def create_organization(req: OrganizationCreate, context: Actor):
    require_organizations()
    tenant = organizations.provision_organization(context.user, req.name, req.slug)
    return {"public_id": tenant.public_id, "slug": tenant.slug, "name": tenant.name}


@router.get("/organizations/members")
def list_members(session: Database, context: Administrator):
    rows = session.exec(
        select(TenantMembership, User.username).join(User, User.id == TenantMembership.user_id)
        .where(TenantMembership.tenant_id == context.tenant_id).order_by(User.username)
    )
    return [{"id": member.id, "username": username, "role": member.role, "status": member.status}
            for member, username in rows]


@router.patch("/organizations/members/{member_id}")
def change_member(member_id: int, req: MemberUpdate, session: Database, context: Administrator):
    member = organizations.update_member(session, context, member_id, req.role, req.status)
    result = {"id": member.id, "role": member.role, "status": member.status}
    session.add(AuditLog(user_id=context.user.id, action="MEMBERSHIP_UPDATED",
                         resource_type="membership", resource_id=member.id, details=json.dumps(result)))
    session.commit()
    return result


@router.post("/organizations/invitations", status_code=201)
def create_invitation(req: InvitationCreate, session: Database, context: Administrator):
    if req.role == "tenant_admin" and context.role != "tenant_owner":
        raise HTTPException(status_code=403, detail="Only an owner can invite administrators")
    token, invitation = organizations.invite_member(session, context, req.email, req.role)
    result = {"token": token, "expires_at": invitation.expires_at}
    session.add(AuditLog(user_id=context.user.id, action="MEMBER_INVITED",
                         resource_type="invitation", resource_id=invitation.id))
    session.commit()
    return result


@router.post("/organizations/invitations/accept")
def accept_invitation(req: InvitationAccept, session: Database, context: Actor):
    require_organizations()
    return {"public_id": organizations.accept_invitation(session, req.token)}


def _settings(tenant: Tenant) -> OrganizationSettings:
    values = json.loads(tenant.settings)
    return OrganizationSettings(name=tenant.name, accent=(values.get("branding") or {}).get("accent"),
                                monthly_token_limit=(values.get("ai") or {}).get("monthly_token_limit"),
                                trace_retention_days=(values.get("retention") or {}).get("trace_days"))


@router.get("/organizations/settings", response_model=OrganizationSettings)
def read_settings(session: Database, context: Administrator):
    return _settings(session.get(Tenant, context.tenant_id))


@router.put("/organizations/settings", response_model=OrganizationSettings)
def edit_settings(req: OrganizationSettings, session: Database, context: Administrator):
    if context.role != "tenant_owner":
        raise HTTPException(status_code=403, detail="Only an owner can update organization settings")
    if len(req.name.strip()) < 2:
        raise HTTPException(status_code=422, detail="Organization name is required")
    tenant = session.exec(select(Tenant).where(Tenant.id == context.tenant_id).with_for_update()).one()
    tenant.name = req.name.strip()
    values = json.loads(tenant.settings)
    values["branding"] = {**(values.get("branding") or {}), "accent": req.accent}
    values["ai"] = {**(values.get("ai") or {}), "monthly_token_limit": req.monthly_token_limit}
    if "trace_retention_days" in req.model_fields_set:
        values["retention"] = {**(values.get("retention") or {}), "trace_days": req.trace_retention_days}
    tenant.settings = json.dumps(values)
    session.add(AuditLog(user_id=context.user.id, action="ORGANIZATION_SETTINGS_UPDATED",
                         resource_type="tenant", resource_id=tenant.id))
    session.commit()
    return _settings(tenant)


@router.get("/organizations/audit")
def audit_history(
    session: Database, context: Administrator,
    page: Annotated[int | None, Query(ge=1)] = None,
    page_size: Annotated[int, Query(ge=1, le=100)] = 25,
    action: Annotated[str | None, Query(min_length=1, max_length=80)] = None,
):
    statement = select(AuditLog).where(AuditLog.tenant_id == context.tenant_id).order_by(AuditLog.id.desc())
    if action:
        statement = statement.where(AuditLog.action.startswith(action.strip().upper(), autoescape=True))
    if page is None:
        rows = session.exec(statement.limit(100)).all()
    else:
        rows, total = paginate_query(session, statement, page, page_size)
    items = [{"id": row.id, "action": row.action, "resource_type": row.resource_type,
              "resource_id": row.resource_id, "created_at": row.created_at} for row in rows]
    return items if page is None else build_paginated_response(items, total, page, page_size)


@router.get("/careers/{slug}")
def careers(slug: str, session: Database):
    if slug != "default":
        require_organizations()
    tenant = session.exec(select(Tenant).where(Tenant.slug == slug, Tenant.status == "active")).one_or_none()
    if tenant is None:
        raise HTTPException(status_code=404, detail="Careers page unavailable")
    return {"name": tenant.name, "slug": tenant.slug, "accent": _settings(tenant).accent,
            "jobs": organizations.list_public_openings(tenant)}
