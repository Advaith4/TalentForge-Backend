import json
from datetime import date, timedelta
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, text
from sqlalchemy.exc import DBAPIError
from sqlmodel import Session

from scripts.inventory_routes import iter_routes
from scripts.prune_organization_traces import prune_traces
from scripts.restore_organization import restore_organization
from scripts.tenant_rls import verify_visibility
from src.app import factory
from src.api.routes import system
from src.config import settings
from src.core.security import create_access_token, hash_password
from src.core.tenancy import TenantContext, current_tenant
from src.database import connection as database
from src.database.tenant_rls import APP_TABLES, revoke_postgrest
from src.main import app
from src.models import (
    AuditLog, CandidateApplication, CandidateDocument, CandidateProfile, CompanyDocument, Department,
    Designation, Employee, EmployeeOnboarding, EmployeeOnboardingTask, EmployeeTicket,
    HRNotification, InterviewSession, JobPosting, LeaveRequest, LLMOpsTrace, MockInterviewSession,
    OnboardingRequiredDocument, OnboardingTask, OnboardingTemplate, Resume, Tenant, TenantMembership, User,
    TrainingAssignment, TrainingProgram,
)
from src.services.rag import chroma_service
from src.shared.time import utc_now_naive
from test_database_migrations import empty_database_url

pytestmark = pytest.mark.integration
FOREIGN_ID = 901001
SECRET = "foreign-tenant-private-marker"


@pytest.fixture
def enforced_api(monkeypatch, empty_database_url):
    from alembic import command
    from alembic.config import Config

    monkeypatch.setenv("DATABASE_URL", empty_database_url)
    monkeypatch.delenv("RAG_CHROMA_PATH", raising=False)
    command.upgrade(Config("alembic.ini"), "head")
    admin = create_engine(empty_database_url)
    runtime = create_engine(empty_database_url)

    @event.listens_for(runtime, "connect")
    def use_runtime_role(raw_connection, _record):
        with raw_connection.cursor() as cursor:
            cursor.execute("SET ROLE tf_app")
        raw_connection.commit()

    try:
        _seed(admin)
        with admin.connect() as connection:
            connection.exec_driver_sql("""
                DO $$ BEGIN
                    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'tf_app') THEN
                        CREATE ROLE tf_app LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
                    END IF;
                END $$;
            """)
            tables = ", ".join(f"public.{table}" for table in APP_TABLES)
            connection.exec_driver_sql("GRANT USAGE ON SCHEMA public TO tf_app")
            connection.exec_driver_sql(f"GRANT SELECT, INSERT, UPDATE, DELETE ON {tables} TO tf_app")
            connection.exec_driver_sql("GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO tf_app")
            connection.exec_driver_sql("GRANT SELECT ON public.alembic_version TO tf_app")
            connection.commit()
            verify_visibility(connection)
            connection.rollback()
            assert not connection.exec_driver_sql(
                "SELECT relrowsecurity FROM pg_class WHERE oid='public.departments'::regclass",
            ).scalar_one()
            connection.commit()
            verify_visibility(connection)
            connection.commit()

        monkeypatch.setattr(settings, "TENANT_ISOLATION_MODE", "enforced")
        monkeypatch.setattr(settings, "DATABASE_SCHEMA_MODE", "migrated")
        for module in (database, factory, system, chroma_service):
            monkeypatch.setattr(module, "engine", runtime)
        with TestClient(app) as client:
            yield client, admin, runtime
    finally:
        runtime.dispose()
        admin.dispose()


def _seed(engine):
    from sqlmodel import select

    fid = FOREIGN_ID
    with Session(engine) as session:
        default = session.exec(select(Tenant).where(Tenant.slug == "default")).one()
        other = Tenant(id=fid, slug="other-company", name="Second company")
        actor = User(username="tenant-admin", role="admin", hashed_password=hash_password("MatrixPassword!42"))
        foreign = User(id=fid, username=SECRET, role="employee", hashed_password="unused")
        candidate = User(id=fid + 1, username="shared-candidate", role="candidate", hashed_password="unused")
        session.add_all([other, actor, foreign, candidate])
        session.flush()
        session.add_all([
            TenantMembership(tenant_id=default.id, user_id=actor.id, role="tenant_admin"),
            TenantMembership(tenant_id=fid, user_id=foreign.id, role="employee"),
        ])
        scope = {"id": fid, "tenant_id": fid}

        session.add_all([
            Department(**scope, name=SECRET),
            Department(name="Shared department label", tenant_id=default.id),
            Department(name="Shared department label", tenant_id=fid),
            Resume(id=fid, user_id=fid + 1, raw_text=SECRET),
            CandidateProfile(id=fid, user_id=fid + 1, full_name=SECRET),
            CandidateDocument(id=fid, user_id=fid + 1, original_filename=f"{SECRET}.pdf",
                              document_type="Resume", file_data=SECRET.encode()),
            MockInterviewSession(id=fid, user_id=fid + 1, session_token=str(fid), role=SECRET),
            CompanyDocument(**scope, category="policies", filename=f"{SECRET}.txt", title=SECRET, content=SECRET),
            HRNotification(**scope, user_id=actor.id, title=SECRET, message=SECRET, event_type="fixture"),
            OnboardingTemplate(**scope, name=SECRET, created_by=fid),
            TrainingProgram(**scope, title=SECRET, created_by=fid),
        ])
        session.flush()
        session.add_all([
            Designation(**scope, name="Shared designation", description=SECRET, department_id=fid),
            Employee(**scope, user_id=fid, employee_code=SECRET, department_id=fid, full_name=SECRET),
            JobPosting(**scope, title=SECRET, description=SECRET, department_id=fid, created_by=fid),
            OnboardingTask(**scope, template_id=fid, title=SECRET),
            OnboardingRequiredDocument(**scope, template_id=fid, document_type=SECRET),
        ])
        session.flush()
        session.add_all([
            CandidateApplication(**scope, job_id=fid, candidate_user_id=fid + 1, resume_text=SECRET),
            EmployeeTicket(**scope, employee_id=fid, user_id=fid, title=SECRET, description=SECRET, category="Fixture"),
            LeaveRequest(**scope, employee_id=fid, user_id=fid, start_date=date.today(), end_date=date.today()),
            EmployeeOnboarding(**scope, employee_id=fid, template_id=fid, assigned_by=fid),
            TrainingAssignment(**scope, program_id=fid, employee_id=fid, assigned_by=fid),
        ])
        session.flush()
        session.add_all([
            InterviewSession(**scope, user_id=fid + 1, session_token=str(fid), application_id=fid, role=SECRET),
            EmployeeOnboardingTask(**scope, employee_onboarding_id=fid, task_title=SECRET),
        ])
        session.commit()


def test_all_routes_reject_a_token_with_another_tenant_claim(enforced_api):
    client, admin, _ = enforced_api
    login = client.post("/api/auth/login", json={"username": "tenant-admin", "password": "MatrixPassword!42"})
    assert login.status_code == 200, login.text
    with admin.connect() as connection:
        other = connection.execute(text("SELECT public_id FROM tenants WHERE id = :id"), {"id": FOREIGN_ID}).scalar_one()
    valid = {"Authorization": f"Bearer {login.json()['access_token']}"}
    bad_token = create_access_token(login.json()["user_id"], "tenant-admin", "admin", tenant_public_id=other)
    invalid = {"Authorization": f"Bearer {bad_token}"}
    schema = app.openapi()["paths"]
    replacements = {
        "category": "policies", "filename": f"{SECRET}.txt", "kind": "candidate",
        "document_type": "Resume", "candidate_id": str(FOREIGN_ID + 1),
    }
    failures = []
    scanned = set()
    for path, method, _route in iter_routes(app.routes):
        scanned.add((path, method.lower()))
        params = {part[1:-1] for part in path.split("/") if part.startswith("{")}
        resolved = path.format(**{param: replacements.get(param, str(FOREIGN_ID)) for param in params})
        secured = bool(schema.get(path, {}).get(method.lower(), {}).get("security"))
        deny = client.request(method, resolved, headers=invalid, json={})
        if secured and deny.status_code != 401:
            failures.append((method, path, "foreign claim", deny.status_code))
        if secured and (method == "GET" or params):
            payload = {"is_active": False} if path == "/api/admin/users/{user_id}" else {}
            response = client.request(method, resolved, headers=valid, json=payload)
            if response.status_code >= 500 or SECRET in response.text:
                failures.append((method, path, "foreign data", response.status_code))
            if params and response.status_code < 400:
                missing = path.format(**{param: replacements.get(param, str(FOREIGN_ID + 100)) for param in params})
                absent = client.request(method, missing, headers=valid, json=payload)
                if (response.status_code, response.content) != (absent.status_code, absent.content):
                    failures.append((method, path, "foreign resource", response.status_code))
    assert not failures, failures
    assert {(path, method) for path, operations in schema.items() for method in operations} <= scanned
    with admin.connect() as connection:
        assert connection.execute(text("SELECT is_active FROM users WHERE id=:id"), {"id": FOREIGN_ID}).scalar_one()
    assert client.post("/api/designations", headers=valid, json={"name": "Shared designation"}).status_code == 201
    assert client.post("/api/designations", headers=valid, json={"name": "Shared designation"}).status_code == 409
    assert client.post("/api/designations", headers=valid, json={
        "name": "Invalid linkage", "department_id": FOREIGN_ID,
    }).status_code == 404


def test_tenant_switch_revalidates_membership_and_scopes_the_new_token(enforced_api, monkeypatch):
    client, admin, _ = enforced_api
    login = client.post("/api/auth/login", json={"username": "tenant-admin", "password": "MatrixPassword!42"})
    assert login.status_code == 200
    account = login.json()
    original = {"Authorization": f"Bearer {account['access_token']}"}
    with Session(admin) as session:
        other = session.get(Tenant, FOREIGN_ID)
        target = {"tenant_public_id": other.public_id}
        invitation = TenantMembership(tenant_id=other.id, user_id=account["user_id"], role="hr", status="invited")
        session.add(invitation)
        session.commit()
        membership_id = invitation.id

    assert client.post("/api/auth/switch-tenant", headers=original, json=target).status_code == 403
    monkeypatch.setattr(settings, "TENANT_SWITCHING_ENABLED", True)
    assert client.post("/api/auth/switch-tenant", headers=original, json=target).status_code == 404
    with Session(admin) as session:
        membership = session.get(TenantMembership, membership_id)
        membership.status = "active"
        session.commit()

    tenants = client.get("/api/auth/tenants", headers=original).json()
    assert {tenant["slug"] for tenant in tenants} == {"default", "other-company"}
    switched = client.post("/api/auth/switch-tenant", headers=original, json=target)
    assert switched.status_code == 200, switched.text
    assert switched.json()["tenant"]["slug"] == "other-company"
    assert switched.json()["role"] == "hr"
    other_headers = {"Authorization": f"Bearer {switched.json()['access_token']}"}
    assert SECRET not in client.get("/api/departments", headers=original).text
    assert SECRET in client.get("/api/departments", headers=other_headers).text
    with Session(admin) as session:
        membership = session.get(TenantMembership, membership_id)
        membership.status = "disabled"
        session.commit()
    assert client.get("/api/departments", headers=other_headers).status_code == 401
    assert client.get("/api/departments", headers=original).status_code == 200


def test_browser_session_rotates_and_rejects_reuse(enforced_api, monkeypatch):
    client, admin, _ = enforced_api
    monkeypatch.setattr(settings, "AUTH_COOKIE_SECURE", False)
    headers = {"X-TalentForge-Browser": "1"}
    response = client.post("/api/auth/login", headers=headers,
                           json={"username": "tenant-admin", "password": "MatrixPassword!42"})
    assert response.status_code == 200, response.text
    assert response.json()["access_token"] is None
    assert all("HttpOnly" in value for value in response.headers.get_list("set-cookie"))
    old_refresh = response.cookies["tf_refresh"]
    assert client.get("/api/auth/session").status_code == 200
    assert client.get("/api/departments", headers={"X-TalentForge-Tenant": "other-company"}).status_code == 403
    assert client.post("/api/designations", json={"name": "CSRF"}).status_code == 403
    assert client.post("/api/auth/refresh", headers={**headers, "Origin": "https://unexpected.example"}).status_code == 403
    renewed = client.post("/api/auth/refresh", headers=headers)
    assert renewed.status_code == 200, renewed.text
    assert renewed.cookies["tf_refresh"] != old_refresh
    reused = client.post("/api/auth/refresh", headers={**headers, "Cookie": f"tf_refresh={old_refresh}"})
    assert reused.status_code == 401
    assert client.post("/api/auth/refresh", headers=headers).status_code == 401
    assert client.post("/api/auth/logout", headers=headers).status_code == 204
    assert client.get("/api/auth/session").status_code == 401
    assert client.post("/api/auth/login", headers=headers,
                       json={"username": "tenant-admin", "password": "MatrixPassword!42"}).status_code == 200
    with admin.begin() as connection:
        connection.execute(text("UPDATE public.users SET hashed_password=:verifier WHERE username='tenant-admin'"),
                           {"verifier": hash_password("NewPassword!42")})
    assert client.post("/api/auth/refresh", headers=headers).status_code == 401


def test_organization_provisioning_invitation_and_public_jobs(enforced_api, monkeypatch):
    client, admin, _ = enforced_api
    monkeypatch.setattr(settings, "TENANT_SWITCHING_ENABLED", True)
    login = client.post("/api/auth/login", json={"username": "tenant-admin", "password": "MatrixPassword!42"})
    original = {"Authorization": f"Bearer {login.json()['access_token']}"}
    legacy = create_access_token(login.json()["user_id"], "tenant-admin", "admin")
    assert client.get("/api/auth/session", headers={"Authorization": f"Bearer {legacy}"}).status_code == 401
    created = client.post("/api/organizations", headers=original, json={"name": "Acme", "slug": "acme"})
    assert created.status_code == 201, created.text
    target = {"tenant_public_id": created.json()["public_id"]}
    switched = client.post("/api/auth/switch-tenant", headers=original, json=target)
    assert switched.status_code == 200, switched.text
    owner = {"Authorization": f"Bearer {switched.json()['access_token']}"}
    assert switched.json()["tenant"]["role"] == "tenant_owner"
    assert "General" in client.get("/api/departments", headers=owner).text
    invited = client.post("/api/organizations/invitations", headers=owner,
                          json={"email": "invitee@example.com", "role": "hr"})
    assert invited.status_code == 201, invited.text
    new_user = client.post("/api/auth/register", json={"username": "invitee", "password": "CandidatePassword!42"})
    pending = {"Authorization": f"Bearer {new_user.json()['access_token']}"}
    accept = {"token": invited.json()["token"]}
    other_user = client.post("/api/auth/register", json={"username": "other-invitee", "password": "CandidatePassword!42"})
    other_headers = {"Authorization": f"Bearer {other_user.json()['access_token']}"}
    assert client.post("/api/organizations/invitations/accept", headers=other_headers, json=accept).status_code == 404
    with admin.begin() as connection:
        assert connection.execute(text("SELECT email FROM public.users WHERE username='other-invitee'")).scalar_one() is None
        connection.execute(text("UPDATE public.users SET email='Invitee@Example.com' WHERE username='invitee'"))
    assert client.post("/api/organizations/invitations/accept", headers=pending, json=accept).status_code == 200
    assert client.post("/api/organizations/invitations/accept", headers=pending, json=accept).status_code == 404
    switched_hr = client.post("/api/auth/switch-tenant", headers=pending, json=target)
    hr = {"Authorization": f"Bearer {switched_hr.json()['access_token']}"}
    assert switched_hr.json()["role"] == "hr"
    assert client.get("/api/organizations/members", headers=hr).status_code == 403
    with admin.begin() as connection:
        connection.execute(text("UPDATE public.job_postings SET is_public=true WHERE id=:id"), {"id": FOREIGN_ID})
    opening = client.get("/api/careers/other-company").json()["jobs"][0]
    assert opening["title"] == SECRET
    assert "id" not in opening
    assert UUID(opening["public_id"]).version == 4
    assert SECRET not in client.get("/api/careers/acme").text
    candidate_token = create_access_token(FOREIGN_ID + 1, "shared-candidate", tenant_public_id=login.json()["tenant"]["public_id"])
    candidate = {"Authorization": f"Bearer {candidate_token}"}
    application_form = {"job_public_id": opening["public_id"]}
    pdf = {"file": ("resume.pdf", b"%PDF-test", "application/pdf")}
    assert client.post("/api/applications/careers/acme/apply", headers=candidate,
                       data=application_form, files=pdf).status_code == 404
    assert client.post("/api/applications/careers/other-company/apply", headers=candidate,
                       data=application_form, files=pdf).status_code == 409
    history = client.get("/api/applications/me", headers=candidate)
    assert history.status_code == 200, history.text
    assert [(item["id"], item["tenant"]["slug"]) for item in history.json()] == [(FOREIGN_ID, "other-company")]
    assert client.post(f"/api/applications/{FOREIGN_ID}/withdraw", headers=candidate).status_code == 204
    assert client.get("/api/applications/me", headers=candidate).json()[0]["withdrawn_at"] is not None
    listed = client.get("/api/organizations/members", headers=owner).json()
    member = next(row for row in listed if row["username"] == "invitee")
    changed = client.patch(f"/api/organizations/members/{member['id']}", headers=owner, json={"status": "disabled"})
    assert changed.status_code == 200, changed.text
    assert client.get("/api/departments", headers=hr).status_code == 401
    with Session(admin) as session:
        session.add(AuditLog(tenant_id=FOREIGN_ID, action="MEMBER_INVITED", resource_type=SECRET))
        session.commit()
    response = client.get("/api/organizations/audit?page=1&page_size=1&action=member", headers=owner)
    assert response.status_code == 200, response.text
    audit = response.json()
    assert audit["total"] == 2
    assert audit["items"][0]["action"] == "MEMBERSHIP_UPDATED"
    older = client.get("/api/organizations/audit?page=2&page_size=1&action=member", headers=owner).json()
    assert older["items"][0]["resource_type"] == "invitation"
    assert client.get("/api/organizations/audit?page=1", headers=pending).status_code == 403
    configured = client.put("/api/organizations/settings", headers=owner,
                            json={"name": "Acme", "trace_retention_days": 30})
    assert configured.status_code == 200, configured.text
    assert configured.json()["trace_retention_days"] == 30
    public_id = UUID(target["tenant_public_id"])
    expired_at = utc_now_naive() - timedelta(days=31)
    with Session(admin) as session:
        tenant_id = session.connection().execute(text("SELECT id FROM public.tenants WHERE public_id=:public_id"),
                                                 {"public_id": str(public_id)}).scalar_one()
        session.add_all([
            LLMOpsTrace(tenant_id=tenant_id, request_id="acme-expired", agent="fixture", timestamp=expired_at),
            LLMOpsTrace(tenant_id=tenant_id, request_id="acme-recent", agent="fixture"),
            LLMOpsTrace(tenant_id=FOREIGN_ID, request_id="foreign-expired", agent="fixture", timestamp=expired_at),
        ])
        session.commit()
    with admin.begin() as connection:
        assert prune_traces(connection, public_id) == 1
        assert prune_traces(connection, public_id, apply=True) == 1
        assert prune_traces(connection, public_id, apply=True) == 0
        assert set(connection.execute(text("""
            SELECT request_id FROM public.llmops_traces
            WHERE request_id IN ('acme-expired', 'acme-recent', 'foreign-expired')
        """)).scalars()) == {
            "acme-recent", "foreign-expired",
        }
    deletion = "/api/organizations/deletion"
    assert client.post(deletion, headers=owner, json={"confirm_slug": "acme"}).status_code == 404
    monkeypatch.setattr(settings, "TENANT_DELETION_REQUESTS_ENABLED", True)
    assert client.post(deletion, headers=original, json={"confirm_slug": "default"}).status_code == 403
    assert client.post(deletion, headers=owner, json={"confirm_slug": "other-company"}).status_code == 422
    monkeypatch.setattr(settings, "AUTH_COOKIE_SECURE", False)
    browser_headers = {"X-TalentForge-Browser": "1"}
    browser = client.post("/api/auth/login", headers=browser_headers, json={
        "username": "tenant-admin", "password": "MatrixPassword!42", **target,
    })
    assert browser.status_code == 200, browser.text
    scheduled = client.post(deletion, headers=owner, json={"confirm_slug": "acme"})
    assert scheduled.status_code == 202, scheduled.text
    assert client.get("/api/departments", headers=owner).status_code == 401
    assert client.get("/api/careers/acme").status_code == 404
    assert client.get("/api/departments", headers=original).status_code == 200
    with admin.connect() as connection:
        state = connection.execute(text("""
            SELECT status, deletion_due_at - timezone('utc', now())
            FROM public.tenants WHERE slug = 'acme'
        """)).one()
        assert state.status == "pending_deletion"
        assert 29 < state[1].total_seconds() / 86400 <= 30
        assert connection.execute(text("SELECT count(*) FROM public.audit_logs WHERE action='ORGANIZATION_DELETION_REQUESTED'")).scalar_one() == 1
    with admin.begin() as connection:
        assert restore_organization(connection, public_id, "Verified owner recovery") == "acme"
        assert restore_organization(connection, public_id, "Repeated recovery") is None
        assert connection.execute(text("SELECT count(*) FROM public.audit_logs WHERE action='ORGANIZATION_DELETION_CANCELLED'")).scalar_one() == 1
    assert client.get("/api/departments", headers=owner).status_code == 401
    assert client.get("/api/auth/session").status_code == 401
    assert client.post("/api/auth/refresh", headers=browser_headers).status_code == 401
    renewed = client.post("/api/auth/login", json={
        "username": "tenant-admin", "password": "MatrixPassword!42", **target,
    })
    assert renewed.status_code == 200, renewed.text
    assert client.get("/api/departments", headers={
        "Authorization": f"Bearer {renewed.json()['access_token']}",
    }).status_code == 200


def test_runtime_consent_and_vector_isolation(enforced_api):
    _client, admin, runtime = enforced_api
    with admin.connect() as connection:
        default, public_id = connection.execute(text("SELECT id, public_id FROM tenants WHERE slug='default'")).one()
        actor_id = connection.execute(text("SELECT id FROM users WHERE username='tenant-admin'")).scalar_one()
        foreign_public_id = connection.execute(text("SELECT public_id FROM tenants WHERE id=:id"), {"id": FOREIGN_ID}).scalar_one()
        connection.exec_driver_sql("""
            DO $$ BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
                    CREATE ROLE anon NOLOGIN;
                END IF;
            END $$;
        """)
        connection.exec_driver_sql("GRANT SELECT ON public.rag_chunks TO anon")
        revoke_postgrest(connection)
        assert not connection.exec_driver_sql(
            "SELECT has_table_privilege('anon', 'public.rag_chunks', 'SELECT')",
        ).scalar_one()
    with runtime.connect() as connection:
        assert connection.execute(text("SELECT id FROM users")).all() == []
        with pytest.raises(DBAPIError, match="permission denied"), connection.begin_nested():
            connection.execute(text("SELECT hashed_password FROM users"))
        with pytest.raises(DBAPIError, match="permission denied"), connection.begin_nested():
            connection.execute(text("SELECT email FROM users"))
        assert connection.execute(text("SELECT count(*) FROM resumes")).scalar_one() == 0
        with pytest.raises(DBAPIError, match="Tenant context"), connection.begin_nested():
            connection.execute(text("""
                INSERT INTO departments (name, description, is_active, created_at, updated_at)
                VALUES ('missing-scope', '', true, now(), now())
            """))
        connection.execute(text("""
            SELECT set_config('app.tenant_id', :tenant, true), set_config('app.user_id', :user_id, true),
                   set_config('app.role', 'tenant_admin', true)
        """), {"tenant": str(default), "user_id": str(actor_id)})
        assert connection.execute(text("SELECT count(*) FROM resumes")).scalar_one() == 0
        connection.execute(text("SELECT set_config('app.tenant_id', :tid, true)"), {"tid": str(FOREIGN_ID)})
        assert connection.execute(text("SELECT raw_text FROM resumes")).scalar_one() == SECRET
        assert connection.execute(text("SELECT original_filename FROM candidate_documents")).scalar_one() == f"{SECRET}.pdf"
        assert connection.execute(text("UPDATE candidate_documents SET verification_status='Approved'")).rowcount == 0
        assert connection.execute(text("SELECT count(*) FROM mock_interview_sessions")).scalar_one() == 0
        assert connection.execute(text("UPDATE resumes SET raw_text='unauthorized'")).rowcount == 0
        connection.execute(text("""
            SELECT set_config('app.user_id', :uid, true), set_config('app.role', 'candidate', true)
        """), {"uid": str(FOREIGN_ID + 1)})
        assert connection.execute(text("SELECT raw_text FROM resumes")).scalar_one() == SECRET
        assert connection.execute(text("SELECT count(*) FROM mock_interview_sessions")).scalar_one() == 1

    vector = chroma_service.ChromaService()
    with pytest.raises(PermissionError, match="Tenant context"):
        vector.get_collection("company_policies").get()
    embedding = [1.0] + [0.0] * 383
    public = TenantContext(default, public_id, User(id=actor_id, username="tenant-admin", hashed_password=""), "tenant_admin")
    foreign = TenantContext(FOREIGN_ID, foreign_public_id, public.user, "tenant_admin")
    document_id = uuid4().hex
    for context, content in ((public, "visible content"), (foreign, SECRET)):
        token = current_tenant.set(context)
        try:
            vector.upsert_documents("company_policies", [document_id], [content], [embedding], [{}])
        finally:
            current_tenant.reset(token)
    token = current_tenant.set(public)
    try:
        assert [row["content"] for row in vector.query("company_policies", embedding)] == ["visible content"]
        vector.delete_ids("company_policies", [document_id])
    finally:
        current_tenant.reset(token)

    token = current_tenant.set(foreign)
    try:
        assert vector.get_collection("company_policies").get(ids=[document_id])["documents"] == [SECRET]
    finally:
        current_tenant.reset(token)


def test_registration_and_withdrawal_revoke_only_the_target_company(enforced_api):
    client, admin, runtime = enforced_api
    credentials = {"username": "withdrawal-candidate", "password": "réal-password!42"}
    registered = client.post("/api/auth/register", json=credentials)
    assert registered.status_code == 201, registered.text
    assert client.post("/api/auth/register", json=credentials).status_code == 409
    assert client.post("/api/auth/login", json={**credentials, "password": "wrong password"}).status_code == 401
    logged_in = client.post("/api/auth/login", json=credentials)
    assert logged_in.status_code == 200, logged_in.text
    user_id = logged_in.json()["user_id"]
    candidate_headers = {"Authorization": f"Bearer {logged_in.json()['access_token']}"}
    hr_login = client.post("/api/auth/login", json={"username": "tenant-admin", "password": "MatrixPassword!42"})
    hr_id = hr_login.json()["user_id"]
    hr_headers = {"Authorization": f"Bearer {hr_login.json()['access_token']}"}

    with Session(admin) as session:
        from sqlmodel import select
        default_id = session.exec(select(Tenant.id).where(Tenant.slug == "default")).one()
        job = JobPosting(title="Default team opening", description="Fixture", tenant_id=default_id, created_by=hr_id)
        doc = CandidateDocument(user_id=user_id, document_type="Resume", original_filename="owned.pdf", file_data=b"owned")
        session.add_all([job, doc, Resume(user_id=user_id, raw_text="shared by candidate")])
        session.flush()
        application = CandidateApplication(
            job_id=job.id, candidate_user_id=user_id, tenant_id=default_id, resume_text="Submitted copy",
        )
        session.add(application)
        session.add(CandidateApplication(
            job_id=FOREIGN_ID, candidate_user_id=user_id, tenant_id=FOREIGN_ID, resume_text="Second submission",
        ))
        session.flush()
        app_id, doc_id = application.id, doc.id
        session.execute(text("""
            INSERT INTO rag_chunks (tenant_id, id, collection_name, content, embedding, metadata)
            VALUES (:tenant_id, 'withdrawal-test', 'candidate_profiles', 'Shared vector',
                    CAST(:embedding AS vector), CAST(:metadata AS jsonb))
        """), {"tenant_id": default_id, "embedding": json.dumps([1] + [0] * 383),
               "metadata": json.dumps({"user_id": str(user_id), "entity_id": str(app_id)})})
        session.commit()

    def visible_vector_count():
        with runtime.connect() as connection:
            connection.execute(text("""
                SELECT set_config('app.tenant_id', :tid, true), set_config('app.role', 'tenant_admin', true),
                       set_config('app.user_id', :uid, true)
            """), {"tid": str(default_id), "uid": str(hr_id)})
            return connection.execute(text("SELECT count(*) FROM rag_chunks WHERE id='withdrawal-test'")).scalar_one()

    url = f"/api/profile/documents/candidate/{doc_id}"
    assert visible_vector_count() == 1
    assert client.get(f"{url}/download", headers=hr_headers).status_code == 200
    assert client.put(f"{url}/decision", headers=hr_headers, json={"status": "Approved"}).status_code == 403
    assert client.post(f"/api/applications/{app_id}/withdraw", headers=hr_headers).status_code == 404
    assert client.post(f"/api/applications/{app_id}/withdraw", headers=candidate_headers).status_code == 204
    assert client.post(f"/api/applications/{app_id}/withdraw", headers=candidate_headers).status_code == 204
    assert client.get(f"{url}/download", headers=hr_headers).status_code == 404
    assert visible_vector_count() == 0
    assert client.get(f"{url}/download", headers=candidate_headers).status_code == 200
    history = client.get("/api/applications/me", headers=candidate_headers).json()
    assert next(app for app in history if app["id"] == app_id)["status"] == "Withdrawn"
    with runtime.connect() as connection:
        connection.execute(text("""
            SELECT set_config('app.tenant_id', :tid, true), set_config('app.role', 'candidate', true),
                   set_config('app.user_id', :uid, true)
        """), {"tid": str(default_id), "uid": str(user_id)})
        with pytest.raises(DBAPIError, match="withdrawal cannot be reversed"), connection.begin_nested():
            connection.execute(text("UPDATE candidate_applications SET withdrawn_at=NULL WHERE id=:id"), {"id": app_id})
        connection.execute(text("""
            SELECT set_config('app.tenant_id', :tid, true), set_config('app.role', 'hr', true)
        """), {"tid": str(FOREIGN_ID)})
        assert connection.execute(text("SELECT user_id FROM candidate_documents WHERE id=:id"), {
            "id": doc_id,
        }).scalar_one() == user_id
