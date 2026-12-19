"""Cancel pending organization deletion while its grace period is active."""

import argparse
import json
import os
from uuid import UUID

from sqlalchemy import Connection, create_engine, text

from src.database.migration_state import verify_migrations


def restore_organization(connection: Connection, public_id: UUID, reason: str) -> str | None:
    """Update state and write the recovery audit record in the caller's transaction."""
    restored = connection.execute(text("""
        UPDATE public.tenants
        SET status = 'active', deletion_due_at = NULL, access_generation = access_generation + 1
        WHERE public_id = :public_id AND slug <> 'default' AND status = 'pending_deletion'
          AND deletion_due_at > timezone('utc', clock_timestamp())
        RETURNING id, slug
    """), {"public_id": str(public_id)}).one_or_none()
    if restored is None:
        return None
    connection.execute(text("SELECT set_config('app.tenant_id', :tenant_id, true)"),
                       {"tenant_id": str(restored.id)})
    connection.execute(text("""
        INSERT INTO public.audit_logs (tenant_id, action, resource_type, resource_id, details, created_at)
        VALUES (:tenant_id, 'ORGANIZATION_DELETION_CANCELLED', 'tenant', :tenant_id, :details, timezone('utc', now()))
    """), {"tenant_id": restored.id, "details": json.dumps({"reason": reason})})
    return restored.slug


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tenant_public_id", type=UUID)
    parser.add_argument("--reason", required=True, help="Operator ticket reference or recovery reason")
    args = parser.parse_args()
    reason = args.reason.strip()
    if not 1 <= len(reason) <= 300:
        parser.error("Provide a recovery reason of 1 to 300 characters.")
    url = os.environ.get("DATABASE_URL")
    if not url:
        parser.error("Export the administrative PostgreSQL DATABASE_URL explicitly.")
    engine = create_engine(url)
    try:
        verify_migrations(engine)
        with engine.begin() as connection:
            if connection.exec_driver_sql("SELECT current_user").scalar_one() != "tf_migrator":
                parser.error("Run recovery with the tf_migrator database role.")
            slug = restore_organization(connection, args.tenant_public_id, reason)
        if slug is None:
            parser.exit(1, "No organization is eligible for recovery under that ID.\n")
        print(f"Restored {slug}. Members must sign in again.")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
