"""Prepare candidate ownership and consent policies for the RLS cutover."""

from alembic import op

from src.database.default_tenant_v1 import SCOPED_SYNC_FUNCTION, SYNC_FUNCTION
from src.database.tenant_partition_v1 import WRITE_TENANT_FUNCTION
from src.database.tenant_rls import CONSENT_TABLES, OWNER_TABLES, STRICT_DEFAULT, consent_policy_statements

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(STRICT_DEFAULT)
    op.execute(SCOPED_SYNC_FUNCTION)
    for statement in consent_policy_statements():
        op.execute(statement)


def downgrade() -> None:
    for table in (*CONSENT_TABLES, *OWNER_TABLES):
        for policy in ("tenant_read", "owner_insert", "owner_update", "owner_delete"):
            op.execute(f"DROP POLICY {policy} ON public.{table}")
    op.execute(WRITE_TENANT_FUNCTION)
    op.execute(SYNC_FUNCTION)
