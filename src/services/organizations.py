from datetime import timedelta
from hashlib import sha256
from secrets import token_urlsafe

from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select, text

from src.core.tenancy import TenantContext, current_tenant
from src.database.connection import tenant_session
from src.database.tenant_sessions import bind_tenant
from src.models import CompanyDocument, Department, JobPosting, OnboardingTask, OnboardingTemplate, Tenant, TenantMembership, User
from src.models.tenancy import TenantInvitation
from src.services.authentication import load_verified_identity
from src.services.rag.chroma_service import ChromaService
from src.services.rag.embedding_service import EmbeddingService
from src.shared.time import utc_now_naive

RESERVED_SLUGS = {"admin", "api", "app", "careers", "default", "login", "organizations", "www"}
WELCOME_POLICY = ("Your HR team maintains the organization policies. During onboarding, ask HR where to find your "
                  "approved policies for leave, workplace conduct, and information security.")


def provision_organization(actor: User, name: str, slug: str) -> Tenant:
    if slug in RESERVED_SLUGS:
        raise HTTPException(status_code=409, detail="Organization address is unavailable")
    tenant = Tenant(name=name.strip(), slug=slug)
    if not tenant.name:
        raise HTTPException(status_code=422, detail="Organization name is required")
    # A fresh session can bind to the new organization without changing the caller's context.
    with tenant_session(inherit_context=False) as provision:
        try:
            load_verified_identity(provision, actor.id)
            provision.add(tenant)
            provision.flush()
            context = TenantContext(tenant.id, tenant.public_id, actor, "tenant_owner")
            bind_tenant(provision, context)
            provision.add(TenantMembership(tenant_id=tenant.id, user_id=actor.id, role="tenant_owner"))
            provision.add(Department(name="General"))
            template = OnboardingTemplate(
                name="New employee onboarding", description="Review your organization policies and meet your team.",
                created_by=actor.id,
            )
            filename = "getting-started.txt"
            provision.add(CompanyDocument(category="policies", title="Getting started", filename=filename,
                                          content=WELCOME_POLICY))
            provision.add(template)
            provision.flush()
            provision.add(OnboardingTask(template_id=template.id, title="Review approved policies"))
            scope = current_tenant.set(context)
            try:
                source = f"company_docs:policies:{filename}"
                ChromaService().upsert_documents(
                    "company_policies", [f"company_policies:{source}:chunk:1"], [WELCOME_POLICY],
                    EmbeddingService().embed_texts([WELCOME_POLICY]),
                    [{"source_id": source, "doc_section": "policies", "doc_type": "company_document",
                      "source_collection": "company_policies", "access_role": "employee"}],
                    transaction=(provision.connection(), tenant.id),
                )
            finally:
                current_tenant.reset(scope)
            result = tenant.model_copy()
            provision.commit()
        except IntegrityError as exc:
            raise HTTPException(status_code=409, detail="Organization address is unavailable") from exc
    return result


def invite_member(session: Session, context: TenantContext, email: str, role: str) -> tuple[str, TenantInvitation]:
    token = token_urlsafe(32)
    invitation = TenantInvitation(
        tenant_id=context.tenant_id, invited_by=context.user.id, email=email.strip().lower(), role=role,
        token_hash=sha256(token.encode()).hexdigest(), expires_at=utc_now_naive() + timedelta(days=7),
    )
    session.add(invitation)
    session.flush()
    return token, invitation


def accept_invitation(session: Session, token: str) -> str:
    public_id = session.connection().execute(text("SELECT public.tf_accept_invitation(:digest)"),
                                             {"digest": sha256(token.encode()).hexdigest()}).scalar_one()
    if public_id is None:
        raise HTTPException(status_code=404, detail="Invitation unavailable")
    session.commit()
    return public_id


def update_member(session: Session, context: TenantContext, member_id: int, role: str | None, status: str | None):
    member = session.exec(select(TenantMembership).where(
        TenantMembership.tenant_id == context.tenant_id, TenantMembership.id == member_id,
    ).with_for_update()).one_or_none()
    if member is None:
        raise HTTPException(status_code=404, detail="Membership unavailable")
    if member.role == "tenant_owner" or member.user_id == context.user.id:
        raise HTTPException(status_code=403, detail="This membership cannot be changed here")
    if context.role != "tenant_owner" and ("tenant_admin" in (role, member.role)):
        raise HTTPException(status_code=403, detail="Only an owner can manage administrators")
    if role is not None:
        member.role = role
    if status is not None:
        member.status = status
    session.add(member)
    session.flush()
    return member


def list_public_openings(tenant: Tenant):
    # Public reads only project fields intended for the careers board.
    context = TenantContext(tenant.id, tenant.public_id, User(id=0, username="public"), "candidate")
    with tenant_session(context) as session:
        rows = session.exec(select(JobPosting.public_id, JobPosting.title, JobPosting.description, JobPosting.department,
                                   JobPosting.experience_required).where(JobPosting.status == "OPEN", JobPosting.is_public)
                            .order_by(JobPosting.created_at.desc()).limit(100))
        return [dict(row._mapping) for row in rows]
