"""Add an owner-authorized organization deletion grace period."""

import sqlalchemy as sa
from alembic import op

revision = "0015"
down_revision = "0014"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("tenants", sa.Column("deletion_due_at", sa.DateTime(), nullable=True))
    op.execute("""
        CREATE FUNCTION public.tf_schedule_organization_deletion(confirmed_slug text)
        RETURNS timestamp LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
        DECLARE
            tenant_key bigint := NULLIF(current_setting('app.tenant_id', true), '')::bigint;
            actor bigint := NULLIF(current_setting('app.user_id', true), '')::bigint;
            due_at timestamp;
        BEGIN
            PERFORM 1 FROM public.tenant_memberships
            WHERE tenant_id = tenant_key AND user_id = actor
              AND role = 'tenant_owner' AND status = 'active'
            FOR SHARE;
            IF NOT FOUND THEN RETURN NULL; END IF;
            UPDATE public.tenants
            SET status = 'pending_deletion', deletion_due_at = timezone('utc', now()) + interval '30 days'
            WHERE id = tenant_key AND slug = confirmed_slug AND slug <> 'default' AND status = 'active'
            RETURNING deletion_due_at INTO due_at;
            RETURN due_at;
        END $$;
        REVOKE ALL ON FUNCTION public.tf_schedule_organization_deletion(text) FROM PUBLIC;
        DO $$
        DECLARE role_name text;
        BEGIN
            FOREACH role_name IN ARRAY ARRAY['anon', 'authenticated'] LOOP
                IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = role_name) THEN
                    EXECUTE format('REVOKE ALL ON FUNCTION public.tf_schedule_organization_deletion(text) FROM %I',
                                   role_name);
                END IF;
            END LOOP;
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'tf_app') THEN
                GRANT EXECUTE ON FUNCTION public.tf_schedule_organization_deletion(text) TO tf_app;
            END IF;
        END $$;
    """)


def downgrade():
    op.execute("DROP FUNCTION public.tf_schedule_organization_deletion(text)")
    op.drop_column("tenants", "deletion_due_at")
