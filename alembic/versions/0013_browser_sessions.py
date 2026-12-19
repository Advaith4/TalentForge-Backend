"""Persist rotating browser sessions."""

import sqlalchemy as sa
from alembic import op

revision = "0013"
down_revision = "0012"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "browser_sessions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("tenant_id", sa.Integer, sa.ForeignKey("tenants.id", ondelete="CASCADE"), nullable=False),
        sa.Column("token_hash", sa.String(64), nullable=False),
        sa.Column("expires_at", sa.DateTime, nullable=False),
        sa.Column("revoked_at", sa.DateTime),
    )
    op.create_index("ix_browser_sessions_user_id", "browser_sessions", ["user_id"])
    op.create_index("ix_browser_sessions_tenant_id", "browser_sessions", ["tenant_id"])
    op.execute("""
        ALTER TABLE public.browser_sessions ENABLE ROW LEVEL SECURITY;
        CREATE POLICY browser_session_identity ON public.browser_sessions
          USING (user_id = NULLIF(current_setting('app.user_id', true), '')::bigint)
          WITH CHECK (user_id = NULLIF(current_setting('app.user_id', true), '')::bigint);
        REVOKE ALL ON public.browser_sessions FROM PUBLIC;
        DO $$
        DECLARE role_name text;
        BEGIN
            FOREACH role_name IN ARRAY ARRAY['anon', 'authenticated', 'tf_app'] LOOP
                IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = role_name) THEN
                    EXECUTE format('REVOKE ALL ON public.browser_sessions FROM %I', role_name);
                    IF role_name = 'tf_app' THEN
                        GRANT SELECT, INSERT, UPDATE ON public.browser_sessions TO tf_app;
                    END IF;
                END IF;
            END LOOP;
        END $$;
        CREATE FUNCTION public.tf_revoke_password_sessions() RETURNS trigger LANGUAGE plpgsql
        SECURITY DEFINER SET search_path = pg_catalog AS $$
        BEGIN
            UPDATE public.browser_sessions SET revoked_at = timezone('utc', now())
            WHERE user_id = NEW.id AND revoked_at IS NULL;
            RETURN NEW;
        END $$;
        REVOKE ALL ON FUNCTION public.tf_revoke_password_sessions() FROM PUBLIC;
        CREATE TRIGGER tf_revoke_password_sessions AFTER UPDATE OF hashed_password, is_active ON public.users
          FOR EACH ROW WHEN (OLD.hashed_password IS DISTINCT FROM NEW.hashed_password
                             OR (OLD.is_active AND NOT NEW.is_active))
          EXECUTE FUNCTION public.tf_revoke_password_sessions();
    """)


def downgrade():
    op.execute("DROP TRIGGER tf_revoke_password_sessions ON public.users")
    op.execute("DROP FUNCTION public.tf_revoke_password_sessions()")
    op.drop_table("browser_sessions")
