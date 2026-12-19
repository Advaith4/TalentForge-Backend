"""Backfill and constrain tenant IDs on existing organization-owned records."""

from alembic import op

from src.database.tenant_partition_v1 import TENANT_TABLES, WRITE_TENANT_FUNCTION, partition_statements
from src.database.tenant_relationships_v1 import relationship_constraints

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(WRITE_TENANT_FUNCTION)
    for table in TENANT_TABLES:
        for statement in partition_statements(table):
            op.execute(statement)
    for table, name, definition in relationship_constraints():
        op.execute(f"ALTER TABLE public.{table} ADD CONSTRAINT {name} {definition}")


def downgrade() -> None:
    for table, name, _ in reversed(tuple(relationship_constraints())):
        op.drop_constraint(name, table, schema="public")
    for table in reversed(TENANT_TABLES):
        op.drop_column(table, "tenant_id", schema="public")
    op.execute("DROP FUNCTION public.tf_write_tenant_id()")
