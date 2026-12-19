"""Inspect or apply the configured AI trace retention for one organization."""

import argparse
import json
import os
from uuid import UUID

from sqlalchemy import Connection, create_engine, text

from src.database.migration_state import verify_migrations

BATCH_SIZE = 1000


def prune_traces(connection: Connection, public_id: UUID, *, apply: bool = False) -> int | None:
    tenant = connection.execute(text("""
        SELECT id, settings FROM public.tenants
        WHERE public_id = :public_id AND status = 'active' FOR SHARE
    """), {"public_id": str(public_id)}).one_or_none()
    if tenant is None:
        return None
    retention = (json.loads(tenant.settings).get("retention") or {}).get("trace_days")
    if type(retention) is not int or not 1 <= retention <= 3650:
        return None
    connection.execute(text("SELECT set_config('app.tenant_id', :tenant_id, true)"),
                       {"tenant_id": str(tenant.id)})
    params = {"tenant_id": tenant.id, "days": retention, "batch": BATCH_SIZE}
    eligible = """
        tenant_id = :tenant_id
        AND timestamp < timezone('utc', statement_timestamp()) - make_interval(days => :days)
    """
    if not apply:
        return connection.execute(text(f"SELECT count(*) FROM public.llmops_traces WHERE {eligible}"), params).scalar_one()
    deleted = connection.execute(text(f"""
        WITH expired AS (
            SELECT id FROM public.llmops_traces WHERE {eligible}
            ORDER BY timestamp, id LIMIT :batch FOR UPDATE SKIP LOCKED
        )
        DELETE FROM public.llmops_traces traces USING expired
        WHERE traces.tenant_id = :tenant_id AND traces.id = expired.id
    """), params).rowcount
    if deleted:
        connection.execute(text("""
            INSERT INTO public.audit_logs (tenant_id, action, resource_type, resource_id, details, created_at)
            VALUES (:tenant_id, 'AI_TRACE_RETENTION_APPLIED', 'tenant', :tenant_id, :details, timezone('utc', now()))
        """), {"tenant_id": tenant.id, "details": json.dumps({"deleted": deleted, "retention_days": retention})})
    return deleted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tenant_public_id", type=UUID)
    parser.add_argument("--apply", action="store_true", help="Delete one bounded batch of expired traces")
    args = parser.parse_args()
    url = os.environ.get("DATABASE_URL")
    if not url:
        parser.error("Export the administrative PostgreSQL DATABASE_URL explicitly.")
    engine = create_engine(url)
    try:
        verify_migrations(engine)
        with engine.begin() as connection:
            if connection.exec_driver_sql("SELECT current_user").scalar_one() != "tf_migrator":
                parser.error("Run trace retention with the tf_migrator database role.")
            count = prune_traces(connection, args.tenant_public_id, apply=args.apply)
        if count is None:
            parser.exit(1, "No active organization with a trace retention policy was found.\n")
        print(f"{'Deleted' if args.apply else 'Eligible'} traces: {count}")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
