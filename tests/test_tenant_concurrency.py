"""Phase 7: concurrent multi-tenant traffic never crosses tenant context.

Runs the API as the restricted ``tf_app`` role with RLS forced (see ``enforced_api``)
and fires interleaved reads and writes for several tenants through one shared
connection pool. Transaction-local ``set_config`` must keep every request inside
its own tenant even when pooled connections are reused across tenants.
"""
import asyncio
import time

import httpx
import pytest
from sqlalchemy import text
from sqlmodel import Session

from src.config import settings
from src.core.security import create_access_token, hash_password
from src.main import app
from src.models import Department, Tenant, TenantMembership, User
from test_database_migrations import empty_database_url  # noqa: F401  (pytest fixture)
from test_tenant_rls_cutover import enforced_api  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.integration
TENANTS = 6
ROUNDS = 12


def _seed_tenants(admin):
    seeded = []
    with Session(admin) as session:
        for index in range(TENANTS):
            tenant = Tenant(slug=f"load-{index}", name=f"Load tenant {index}")
            user = User(username=f"load-hr-{index}", role="hr", hashed_password=hash_password("LoadPassword!42"))
            session.add_all([tenant, user])
            session.flush()
            session.add_all([
                TenantMembership(tenant_id=tenant.id, user_id=user.id, role="hr"),
                Department(tenant_id=tenant.id, name=f"tenant-{index}-marker"),
            ])
            seeded.append((index, tenant.public_id, user.id, user.username))
        session.commit()
    return seeded


async def _drive(seeded):
    transport = httpx.ASGITransport(app=app)
    latencies, failures = [], []

    async with httpx.AsyncClient(transport=transport, base_url="http://tenant-load") as client:
        async def act(index, public_id, user_id, username, round_no):
            token = create_access_token(user_id, username, "hr", tenant_public_id=public_id)
            headers = {"Authorization": f"Bearer {token}"}
            started = time.perf_counter()
            if round_no % 3 == 0:
                response = await client.post(
                    "/api/departments", headers=headers, json={"name": f"tenant-{index}-write-{round_no}"},
                )
                expected = {201}
            else:
                response = await client.get("/api/departments", headers=headers)
                expected = {200}
            latencies.append(time.perf_counter() - started)
            if response.status_code not in expected:
                failures.append((index, round_no, response.status_code, response.text[:200]))
                return
            foreign = [f"tenant-{other}-" for other in range(TENANTS) if other != index]
            if any(marker in response.text for marker in foreign):
                failures.append((index, round_no, "cross-tenant data", response.text[:200]))

        jobs = [
            act(index, public_id, user_id, username, round_no)
            for round_no in range(ROUNDS)
            for index, public_id, user_id, username in seeded
        ]
        await asyncio.gather(*jobs)
    return latencies, failures


def test_concurrent_tenants_never_share_context(enforced_api, monkeypatch):  # noqa: F811
    _client, admin, runtime = enforced_api
    monkeypatch.setattr(settings, "TENANT_SWITCHING_ENABLED", True)
    seeded = _seed_tenants(admin)

    latencies, failures = asyncio.run(_drive(seeded))

    assert not failures, failures[:10]
    assert len(latencies) == TENANTS * ROUNDS
    latencies.sort()
    p95 = latencies[int(len(latencies) * 0.95) - 1]
    print(f"\n{len(latencies)} requests across {TENANTS} tenants, p95 {p95 * 1000:.0f} ms")

    writes_per_tenant = len(range(0, ROUNDS, 3))
    with admin.connect() as connection:
        rows = connection.execute(text(
            "SELECT t.slug, d.name FROM departments d JOIN tenants t ON t.id = d.tenant_id "
            "WHERE t.slug LIKE 'load-%'",
        )).all()
    for index in range(TENANTS):
        names = [name for slug, name in rows if slug == f"load-{index}"]
        assert len(names) == writes_per_tenant + 1
        assert all(name.startswith(f"tenant-{index}-") for name in names), names

    with runtime.connect() as connection:
        leaked = connection.execute(text("SELECT current_setting('app.tenant_id', true)")).scalar()
    assert leaked in (None, ""), f"pooled connection kept tenant setting {leaked!r}"
