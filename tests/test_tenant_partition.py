from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import aliased
from sqlmodel import SQLModel, Session, select

from src.core.tenancy import TenantContext
from src.database.connection import engine
from src.database.parallel import read_in_parallel
from src.database.tenant_partition_v1 import TENANT_TABLES
from src.database.tenant_relationships_v1 import TENANT_LINKS
from src.database.tenant_sessions import TenantSession, bind_tenant
from src.models import Department, JobPosting, Tenant, User
from src.models.tenant_owned import TenantScoped

pytestmark = pytest.mark.integration

GLOBAL_OR_CATALOG_TABLES = {
    "users", "resumes", "candidate_profiles", "candidate_documents", "career_coach_memory",
    "mock_interview_sessions", "tenants", "tenant_memberships", "tenant_invitations", "tenant_ai_usage",
    "browser_sessions",
}


def test_partition_registry_covers_orm_models():
    assert set(TENANT_TABLES) - {"rag_chunks"} == {
        model.__tablename__ for model in TenantScoped.__subclasses__()
    }
    assert set(SQLModel.metadata.tables) == GLOBAL_OR_CATALOG_TABLES | (set(TENANT_TABLES) - {"rag_chunks"})
    assert {
        (table.name, fk.parent.name, fk.column.table.name)
        for table in SQLModel.metadata.tables.values() if table.name in TENANT_TABLES
        for fk in table.foreign_keys
        if len(fk.constraint.elements) == 1 and fk.column.table.name in TENANT_TABLES
    } == {
        (child, column, parent) for child, links in TENANT_LINKS.items() for column, parent in links.items()
    }


def test_tenant_session_scopes_reads_and_writes_across_transactions():
    tag = uuid4().hex
    with Session(engine) as seed:
        first = Tenant(slug=f"first-{tag}", name="First")
        second = Tenant(slug=f"second-{tag}", name="Second")
        user = User(username=f"ts-{tag}", hashed_password="unused")
        seed.add_all([first, second, user])
        seed.flush()
        remote = Department(name=f"foreign-{tag}", tenant_id=second.id)
        seed.add(remote)
        seed.flush()
        remote_id, remote_tenant_id = remote.id, second.id
        context = TenantContext(first.id, first.public_id, user.model_copy(), "hr")
        seed.commit()

    with Session(engine) as unscoped:
        unscoped.add(JobPosting(
            title=f"invalid-{tag}", description="Invalid department linkage", created_by=context.user.id,
            tenant_id=context.tenant_id, department_id=remote_id,
        ))
        with pytest.raises(IntegrityError, match="fk_job_postings_tenant_department_id"):
            unscoped.flush()

    with TenantSession(engine) as scoped:
        bind_tenant(scoped, context)
        assert read_in_parallel(
            scoped,
            record=lambda worker: worker.get(Department, remote_id),
            tenant=lambda worker: worker.exec(text("SELECT current_setting('app.tenant_id', true)")).scalar_one(),
        ) == {"record": None, "tenant": str(context.tenant_id)}

    pooled = create_engine(engine.url, pool_size=1, max_overflow=0)
    try:
        with TenantSession(pooled) as scoped:
            with pytest.raises(PermissionError, match="Tenant context"):
                scoped.exec(select(Department)).all()
            scoped.connection().execute(text("SELECT 1"))
            bind_tenant(scoped, context)
            assert scoped.get(Department, remote_id) is None
            alias = aliased(Department)
            assert scoped.exec(select(alias).where(alias.id == remote_id)).first() is None
            local = Department(name=f"local-{tag}")
            scoped.add(local)
            scoped.commit()
            assert local.tenant_id == context.tenant_id
            assert scoped.exec(text("SELECT current_setting('app.tenant_id', true)")).scalar_one() == str(context.tenant_id)
            scoped.add(Department(name=f"invalid-{tag}", tenant_id=remote_tenant_id))
            with pytest.raises(ValueError, match="does not match"):
                scoped.flush()
            scoped.rollback()
        with pooled.connect() as connection:
            assert connection.execute(text("SELECT NULLIF(current_setting('app.tenant_id', true), '')")).scalar_one() is None
    finally:
        pooled.dispose()
