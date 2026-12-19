"""Phase 7: the database itself stops membership role escalation (migration 0018)."""
import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlmodel import Session

from src.core.security import hash_password
from src.models import Tenant, TenantMembership, User
from test_database_migrations import empty_database_url  # noqa: F401  (pytest fixture)
from test_tenant_rls_cutover import enforced_api  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.integration


def _seed(admin):
    with Session(admin) as session:
        tenant = Tenant(slug="role-guard", name="Role guard")
        owner, staff, outsider = (
            User(username=f"rg-{name}", role="employee", hashed_password=hash_password("RoleGuard!42"))
            for name in ("owner", "staff", "outsider")
        )
        session.add_all([tenant, owner, staff, outsider])
        session.flush()
        owner_row = TenantMembership(tenant_id=tenant.id, user_id=owner.id, role="tenant_owner")
        staff_row = TenantMembership(tenant_id=tenant.id, user_id=staff.id, role="manager")
        session.add_all([owner_row, staff_row])
        session.commit()
        return tenant.id, owner.id, staff.id, outsider.id


def _as(connection, tenant_id, user_id, role):
    connection.execute(text(
        "SELECT set_config('app.tenant_id', :t, true), set_config('app.user_id', :u, true),"
        " set_config('app.role', :r, true)",
    ), {"t": str(tenant_id), "u": str(user_id), "r": role})


def _insert(connection, tenant_id, user_id, role):
    connection.execute(text(
        "INSERT INTO tenant_memberships (tenant_id, user_id, role, status, created_at)"
        " VALUES (:t, :u, :r, 'active', now())",
    ), {"t": tenant_id, "u": user_id, "r": role})


def _set_role(connection, tenant_id, user_id, role):
    return connection.execute(text(
        "UPDATE tenant_memberships SET role = :r WHERE tenant_id = :t AND user_id = :u",
    ), {"t": tenant_id, "u": user_id, "r": role}).rowcount


def test_membership_policies_block_role_escalation(enforced_api):  # noqa: F811
    _client, admin, runtime = enforced_api
    tenant_id, owner_id, staff_id, outsider_id = _seed(admin)

    for actor_role, target_role in (("hr", "tenant_owner"), ("hr", "tenant_admin"), ("hr", "manager"),
                                    ("tenant_admin", "tenant_owner")):
        with runtime.connect() as connection, pytest.raises(DBAPIError, match="row-level security"):
            _as(connection, tenant_id, staff_id, actor_role)
            _insert(connection, tenant_id, outsider_id, target_role)

    with runtime.connect() as connection:
        _as(connection, tenant_id, staff_id, "hr")
        assert _set_role(connection, tenant_id, owner_id, "employee") == 0, "HR changed the owner row"
        assert _set_role(connection, tenant_id, staff_id, "employee") == 0, "HR demoted a manager"
        _insert(connection, tenant_id, outsider_id, "employee")  # the hire flow still works
        connection.rollback()

    with runtime.connect() as connection:
        _as(connection, tenant_id, staff_id, "tenant_admin")
        assert _set_role(connection, tenant_id, owner_id, "employee") == 0, "admin changed the owner row"
        with pytest.raises(DBAPIError, match="row-level security"):
            _set_role(connection, tenant_id, staff_id, "tenant_owner")
        connection.rollback()

    with admin.connect() as connection, pytest.raises(DBAPIError, match="ck_tenant_invitations_not_owner"):
        connection.execute(text(
            "INSERT INTO tenant_invitations (tenant_id, email, role, token_hash, invited_by, expires_at, created_at)"
            " VALUES (:t, 'x@example.com', 'tenant_owner', repeat('a', 64), :u, now() + interval '1 day', now())",
        ), {"t": tenant_id, "u": owner_id})
