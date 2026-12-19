from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from src.core.security import create_access_token, decode_token, hash_password
from src.database.connection import engine
from src.main import app
from src.models import Tenant, TenantMembership, User

pytestmark = pytest.mark.integration


def test_default_membership_is_authoritative_and_other_tenant_tokens_are_rejected():
    password = "TenancyFixture!42"
    username = f"phase1-{uuid4().hex}"
    with Session(engine) as session:
        user = User(username=username, hashed_password=hash_password(password), role="employee")
        other = Tenant(slug=username, name="Secondary organization")
        default = session.exec(select(Tenant).where(Tenant.slug == "default")).one()
        session.add_all([user, other])
        session.flush()
        membership = session.exec(select(TenantMembership).where(
            TenantMembership.tenant_id == default.id, TenantMembership.user_id == user.id,
        )).one()
        assert membership.role == "employee"
        membership.role = "tenant_admin"
        session.add(TenantMembership(tenant_id=other.id, user_id=user.id, role="tenant_admin"))
        user_id, other_public_id, default_public_id = user.id, other.public_id, default.public_id
        session.commit()

    client = TestClient(app)
    login = client.post("/api/auth/login", json={"username": username, "password": password})
    assert login.status_code == 200
    assert login.json()["role"] == "admin"
    token = login.json()["access_token"]
    assert decode_token(token)["tid"] == default_public_id
    admin_headers = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/admin/users", headers=admin_headers).status_code == 200

    forged_scope = create_access_token(user_id, username, "admin", tenant_public_id=other_public_id)
    assert client.get("/api/admin/users", headers={"Authorization": f"Bearer {forged_scope}"}).status_code == 401
    legacy_token = create_access_token(user_id, username, "admin")
    assert client.get("/api/admin/users", headers={"Authorization": f"Bearer {legacy_token}"}).status_code == 200

    with Session(engine) as session:
        membership = session.exec(select(TenantMembership).join(Tenant).where(
            Tenant.slug == "default", TenantMembership.user_id == user_id,
        )).one()
        membership.status = "disabled"
        session.commit()

    assert client.get("/api/admin/users", headers=admin_headers).status_code == 401
    assert client.post("/api/auth/login", json={"username": username, "password": password}).status_code == 401
