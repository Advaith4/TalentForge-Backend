"""Define tenant row policies for separate, verified activation."""

from alembic import op

from src.database.tenant_partition_v1 import TENANT_TABLES

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    predicate = "tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::bigint"
    for table in TENANT_TABLES:
        op.execute(
            f"CREATE POLICY tenant_isolation ON public.{table} "
            f"USING ({predicate}) WITH CHECK ({predicate})"
        )


def downgrade() -> None:
    for table in reversed(TENANT_TABLES):
        op.execute(f"DROP POLICY tenant_isolation ON public.{table}")
