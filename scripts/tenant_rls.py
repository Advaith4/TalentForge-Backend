"""Run the tenant RLS shadow comparison or apply the verified cutover."""

import argparse
import os

from sqlalchemy import create_engine, text

from src.database.migration_state import verify_migrations
from src.database.tenant_partition_v1 import TENANT_TABLES
from src.database.tenant_rls import assert_runtime_role, revoke_postgrest, set_enforcement


def verify_visibility(connection):
    connection.exec_driver_sql("SET LOCAL row_security = off")
    tenants = connection.execute(text("SELECT id FROM public.tenants ORDER BY id")).scalars().all()
    if not tenants:
        raise RuntimeError("The tenant catalog is empty")

    expected = {}
    scoped_tables = (*TENANT_TABLES, "tenant_ai_usage")
    for table in scoped_tables:
        counts = connection.exec_driver_sql(
            f"SELECT tenant_id, count(*) FROM public.{table} GROUP BY tenant_id",
        ).all()
        expected[table] = dict(counts)

    set_enforcement(connection, True)
    connection.exec_driver_sql("SET LOCAL row_security = on")
    connection.exec_driver_sql("SET LOCAL ROLE tf_app")
    assert_runtime_role(connection)
    for tenant_id in (None, *tenants):
        connection.execute(text("SELECT set_config('app.tenant_id', :tid, true)"), {
            "tid": "" if tenant_id is None else str(tenant_id),
        })
        for table in scoped_tables:
            actual = connection.exec_driver_sql(f"SELECT count(*) FROM public.{table}").scalar_one()
            wrong_tenant = connection.execute(text(
                f"SELECT count(*) FROM public.{table} WHERE tenant_id IS DISTINCT FROM :tid",
            ), {"tid": tenant_id}).scalar_one()
            if actual != expected[table].get(tenant_id, 0) or wrong_tenant:
                raise RuntimeError(f"Shadow mismatch for {table} and tenant {tenant_id}")
    connection.exec_driver_sql("RESET ROLE")
    print(f"Verified {len(scoped_tables)} tables across {len(tenants)} tenant(s) and the missing-context case.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("shadow", "enable"))
    args = parser.parse_args()
    url = os.environ.get("DATABASE_URL")
    if not url:
        parser.error("Export the administrative PostgreSQL DATABASE_URL explicitly.")
    engine = create_engine(url)
    try:
        verify_migrations(engine)
        with engine.connect() as connection:
            transaction = connection.begin()
            try:
                # A repeatable snapshot keeps concurrent writes from skewing the comparison.
                connection.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
                verify_visibility(connection)
                if args.action == "enable":
                    revoke_postgrest(connection)
                    transaction.commit()
                else:
                    transaction.rollback()
            except BaseException:
                transaction.rollback()
                raise
        print("RLS enabled." if args.action == "enable" else "Shadow comparison rolled back.")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
