"""Store shared, tenant-scoped monthly AI token usage in PostgreSQL."""

from alembic import op
import sqlalchemy as sa

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "tenant_ai_usage",
        sa.Column("tenant_id", sa.BigInteger(), sa.ForeignKey("tenants.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("month", sa.Date(), primary_key=True),
        sa.Column("used_tokens", sa.BigInteger(), nullable=False),
        sa.CheckConstraint("used_tokens >= 0", name="ck_tenant_ai_usage_nonnegative"),
    )
    op.execute("""
        CREATE POLICY tenant_ai_usage_scope ON public.tenant_ai_usage
        USING (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::bigint)
        WITH CHECK (tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::bigint)
    """)


def downgrade():
    op.drop_table("tenant_ai_usage")
