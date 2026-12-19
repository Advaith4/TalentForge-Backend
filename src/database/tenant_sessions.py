from sqlalchemy import event, exists, inspect, or_, text
from sqlalchemy.orm import with_loader_criteria
from sqlalchemy.sql import visitors
from sqlalchemy.sql.elements import TextClause
from sqlmodel import Session

from src.core.tenancy import TenantContext
from src.config import settings
from src.models import CandidateApplication, CandidateDocument, CandidateProfile, Resume, TenantMembership, User
from src.models import CareerCoachMemory, MockInterviewSession
from src.models.tenant_owned import TenantScoped
from src.database.tenant_partition_v1 import TENANT_TABLES

_TENANT_TABLES = frozenset((*TENANT_TABLES, "candidate_profiles", "candidate_documents", "resumes",
                            "career_coach_memory", "mock_interview_sessions"))


class TenantSession(Session):
    """Session used by the API and tenant-aware service entry points."""


_SET_CONTEXT = text("""
    SELECT set_config('app.tenant_id', :tenant_id, true),
           set_config('app.user_id', :user_id, true),
           set_config('app.role', :role, true)
""")


def _write_context(connection, context: TenantContext) -> None:
    connection.execute(_SET_CONTEXT, {
        "tenant_id": str(context.tenant_id),
        "user_id": str(context.user.id),
        "role": context.role,
    })


def bind_tenant(session: TenantSession, context: TenantContext) -> None:
    active = session.info.get("tenant_context")
    if active is not None:
        if active != context:
            raise RuntimeError("Cannot change tenant context on an existing session")
        return
    session.info["tenant_context"] = context
    if session.in_transaction():
        _write_context(session.connection(), context)


@event.listens_for(TenantSession, "after_begin")
def _set_transaction_context(session, transaction, connection) -> None:
    context = session.info.get("tenant_context")
    if context is not None and not transaction.nested:
        _write_context(connection, context)


@event.listens_for(TenantSession, "do_orm_execute")
def _scope_statement(state) -> None:
    context = state.session.info.get("tenant_context")
    if context is None:
        if not state.session.info.get("legacy_system") and any(
            isinstance(node, TextClause) or getattr(node, "name", None) in _TENANT_TABLES
            for node in visitors.iterate(state.statement)
        ):
            raise PermissionError("Tenant context is required for this database query")
        return
    if not state.is_orm_statement:
        return
    if (state.is_insert or state.is_update) and state.bind_mapper and issubclass(
        state.bind_mapper.class_, TenantScoped,
    ):
        raise RuntimeError("Use unit-of-work writes for tenant-owned models")
    if state.is_select or state.is_update or state.is_delete:
        state.statement = state.statement.options(*(
            with_loader_criteria(model, model.tenant_id == context.tenant_id, include_aliases=True)
            for model in TenantScoped.__subclasses__()
        ))
    if state.is_select:
        state.statement = state.statement.options(with_loader_criteria(
            CandidateApplication, or_(CandidateApplication.withdrawn_at.is_(None),
                                      CandidateApplication.candidate_user_id == context.user.id),
            include_aliases=True,
        ))
    if state.is_select and settings.TENANT_ISOLATION_MODE == "enforced":
        state.statement = state.statement.options(*_identity_filters(context))


def _identity_filters(context: TenantContext):
    user_id = context.user.id
    tenant_id = context.tenant_id
    staff = context.role in {"hr", "manager", "tenant_owner", "tenant_admin"}

    def submitted(identity_column):
        return exists().where(
            CandidateApplication.candidate_user_id == identity_column,
            CandidateApplication.tenant_id == tenant_id,
            CandidateApplication.withdrawn_at.is_(None),
            CandidateApplication.status.not_in(("Rejected", "Hired")),
        )

    visible_user = User.id == user_id
    if context.role != "candidate":
        membership = exists().where(
            TenantMembership.user_id == User.id,
            TenantMembership.tenant_id == tenant_id,
        )
        if context.legacy_role != "admin":
            membership = membership.where(TenantMembership.status == "active")
        visible_user = or_(visible_user, membership.correlate(User))
    if staff:
        visible_user = or_(visible_user, submitted(User.id).correlate(User))
    yield with_loader_criteria(User, visible_user, include_aliases=True)
    for model in (CandidateProfile, Resume, CandidateDocument):
        visible = model.user_id == user_id
        if staff:
            visible = or_(visible, submitted(model.user_id).correlate(model))
        yield with_loader_criteria(model, visible, include_aliases=True)
    for model in (CareerCoachMemory, MockInterviewSession):
        yield with_loader_criteria(model, model.user_id == user_id, include_aliases=True)


@event.listens_for(TenantSession, "before_flush")
def _validate_tenant_writes(session, _flush_context, _instances) -> None:
    context = session.info.get("tenant_context")
    if context is None:
        if not session.info.get("legacy_system") and any(
            isinstance(row, TenantScoped) for row in session.new | session.dirty | session.deleted
        ):
            raise PermissionError("Tenant context is required for tenant-owned writes")
        return
    for row in session.new | session.dirty | session.deleted:
        if not isinstance(row, TenantScoped):
            continue
        if row in session.new and row.tenant_id is None:
            row.tenant_id = context.tenant_id
        previous = inspect(row).attrs.tenant_id.history.deleted
        if row.tenant_id != context.tenant_id or any(value != context.tenant_id for value in previous):
            raise ValueError("Tenant-owned row does not match the session tenant")
