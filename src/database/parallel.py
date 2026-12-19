"""Run independent read queries at the same time.

The database is far from the app, so each query costs a network round trip. Reads that don't depend on each other
can share that wait instead of queueing behind each other.
"""
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from sqlmodel import Session

from src.database.tenant_sessions import TenantSession, bind_tenant

# Each worker holds its own pooled connection, so keep this well below DB_POOL_SIZE + DB_MAX_OVERFLOW.
MAX_PARALLEL_READS = 4


def read_in_parallel(session: Session, **queries: Callable[[Session], Any]) -> dict[str, Any]:
    """Run each query in its own session on the same database as `session` and return the results by name.

    Use only for reads of committed data: the extra sessions can't see uncommitted changes in `session`.
    """
    bind = session.get_bind()
    tenant = session.info.get("tenant_context")

    def run(query: Callable[[Session], Any]) -> Any:
        with TenantSession(bind) as own_session:
            if tenant is not None:
                bind_tenant(own_session, tenant)
            elif session.info.get("legacy_system") or not isinstance(session, TenantSession):
                own_session.info["legacy_system"] = True
            return query(own_session)

    with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL_READS, len(queries))) as pool:
        futures = {name: pool.submit(run, query) for name, query in queries.items()}
        return {name: future.result() for name, future in futures.items()}
