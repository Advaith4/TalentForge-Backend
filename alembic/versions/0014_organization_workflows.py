"""Constrain invitation visibility and expose the email-bound acceptance command."""

from alembic import op
import sqlalchemy as sa

revision = "0014"
down_revision = "0013"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("job_postings", sa.Column("is_public", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.execute("""
        ALTER TABLE public.tenants ENABLE ROW LEVEL SECURITY;
        CREATE POLICY organization_read ON public.tenants FOR SELECT USING (true);
        CREATE POLICY organization_create ON public.tenants FOR INSERT WITH CHECK (
            NULLIF(current_setting('app.user_id', true), '') IS NOT NULL AND status = 'active'
        );
        CREATE POLICY organization_edit ON public.tenants FOR UPDATE USING (
            id = NULLIF(current_setting('app.tenant_id', true), '')::bigint
            AND current_setting('app.role', true) = 'tenant_owner'
        ) WITH CHECK (id = NULLIF(current_setting('app.tenant_id', true), '')::bigint AND status = 'active');
        ALTER TABLE public.tenant_memberships ENABLE ROW LEVEL SECURITY;
        CREATE POLICY membership_read ON public.tenant_memberships FOR SELECT USING (
            user_id = NULLIF(current_setting('app.user_id', true), '')::bigint
            OR tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::bigint
        );
        CREATE POLICY membership_create ON public.tenant_memberships FOR INSERT WITH CHECK (
            tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::bigint
            AND current_setting('app.role', true) IN ('tenant_owner', 'tenant_admin', 'hr')
        );
        CREATE POLICY membership_edit ON public.tenant_memberships FOR UPDATE USING (
            tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::bigint
            AND current_setting('app.role', true) IN ('tenant_owner', 'tenant_admin', 'hr')
        );
        CREATE POLICY audit_no_update ON public.audit_logs AS RESTRICTIVE FOR UPDATE USING (false);
        CREATE POLICY audit_no_delete ON public.audit_logs AS RESTRICTIVE FOR DELETE USING (false);
        CREATE POLICY candidate_own_application_history ON public.candidate_applications FOR SELECT
          USING (current_setting('app.role', true) = 'candidate'
                 AND candidate_user_id = NULLIF(current_setting('app.user_id', true), '')::bigint);
        ALTER TABLE public.tenant_invitations ENABLE ROW LEVEL SECURITY;
        CREATE POLICY invitation_admin ON public.tenant_invitations
        USING (
            tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::bigint
            AND current_setting('app.role', true) IN ('tenant_owner', 'tenant_admin')
        );
        CREATE FUNCTION public.tf_accept_invitation(digest text) RETURNS text
        LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
        DECLARE
            actor bigint := NULLIF(current_setting('app.user_id', true), '')::bigint;
            invitation public.tenant_invitations%ROWTYPE;
            public_id text;
        BEGIN
            SELECT i.* INTO invitation
            FROM public.tenant_invitations i
            JOIN public.tenants t ON t.id = i.tenant_id AND t.status = 'active'
            WHERE i.token_hash = digest AND i.accepted_at IS NULL
              AND i.expires_at > timezone('utc', now())
            FOR UPDATE OF i;
            IF NOT FOUND OR actor IS NULL THEN RETURN NULL; END IF;
            PERFORM 1 FROM public.users
            WHERE id = actor AND is_active AND lower(email) = lower(invitation.email)
            FOR SHARE;
            IF NOT FOUND THEN RETURN NULL; END IF;
            INSERT INTO public.tenant_memberships (tenant_id, user_id, role, status, invited_by, created_at)
            VALUES (invitation.tenant_id, actor, invitation.role, 'active', invitation.invited_by, timezone('utc', now()))
            ON CONFLICT (tenant_id, user_id) DO NOTHING;
            IF NOT FOUND THEN RETURN NULL; END IF;
            UPDATE public.tenant_invitations SET accepted_at = timezone('utc', now()) WHERE id = invitation.id;
            SELECT t.public_id INTO public_id FROM public.tenants t WHERE t.id = invitation.tenant_id;
            RETURN public_id;
        END $$;
        REVOKE ALL ON FUNCTION public.tf_accept_invitation(text) FROM PUBLIC;
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'tf_app') THEN
                GRANT EXECUTE ON FUNCTION public.tf_accept_invitation(text) TO tf_app;
            END IF;
        END $$;
        CREATE FUNCTION public.tf_end_organization_sessions() RETURNS trigger
        LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $$
        BEGIN
            IF TG_TABLE_NAME = 'tenants' THEN
                UPDATE public.browser_sessions SET revoked_at = timezone('utc', now())
                WHERE tenant_id = OLD.id AND revoked_at IS NULL;
            ELSE
                UPDATE public.browser_sessions SET revoked_at = timezone('utc', now())
                WHERE tenant_id = OLD.tenant_id AND user_id = OLD.user_id AND revoked_at IS NULL;
            END IF;
            RETURN NULL;
        END $$;
        REVOKE ALL ON FUNCTION public.tf_end_organization_sessions() FROM PUBLIC;
        CREATE TRIGGER tf_end_suspended_sessions AFTER UPDATE OF status ON public.tenants
          FOR EACH ROW WHEN (OLD.status = 'active' AND NEW.status <> 'active')
          EXECUTE FUNCTION public.tf_end_organization_sessions();
        CREATE TRIGGER tf_end_disabled_sessions AFTER UPDATE OF status ON public.tenant_memberships
          FOR EACH ROW WHEN (OLD.status = 'active' AND NEW.status <> 'active')
          EXECUTE FUNCTION public.tf_end_organization_sessions();
    """)


def downgrade():
    op.execute("DROP POLICY candidate_own_application_history ON public.candidate_applications")
    op.execute("DROP POLICY audit_no_delete ON public.audit_logs")
    op.execute("DROP POLICY audit_no_update ON public.audit_logs")
    op.execute("DROP POLICY membership_edit ON public.tenant_memberships")
    op.execute("DROP POLICY membership_create ON public.tenant_memberships")
    op.execute("DROP POLICY membership_read ON public.tenant_memberships")
    op.execute("ALTER TABLE public.tenant_memberships DISABLE ROW LEVEL SECURITY")
    op.execute("DROP POLICY organization_edit ON public.tenants")
    op.execute("DROP POLICY organization_create ON public.tenants")
    op.execute("DROP POLICY organization_read ON public.tenants")
    op.execute("ALTER TABLE public.tenants DISABLE ROW LEVEL SECURITY")
    op.execute("DROP TRIGGER tf_end_disabled_sessions ON public.tenant_memberships")
    op.execute("DROP TRIGGER tf_end_suspended_sessions ON public.tenants")
    op.execute("DROP FUNCTION public.tf_end_organization_sessions()")
    op.execute("DROP FUNCTION public.tf_accept_invitation(text)")
    op.execute("DROP POLICY invitation_admin ON public.tenant_invitations")
    op.execute("ALTER TABLE public.tenant_invitations DISABLE ROW LEVEL SECURITY")
    op.drop_column("job_postings", "is_public")
