"""Limit which memberships each staff role can create or change (Phase 7 review).

Owners manage every membership. Admins manage every membership except owner rows.
HR may only add or update plain employee memberships (the hire flow). Invitations can
never grant ownership.
"""

from alembic import op

revision = "0018"
down_revision = "0017"
branch_labels = None
depends_on = None

_TENANT = "tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::bigint"
_ALLOWED = """(
    current_setting('app.role', true) = 'tenant_owner'
    OR (current_setting('app.role', true) = 'tenant_admin' AND role <> 'tenant_owner')
    OR (current_setting('app.role', true) = 'hr' AND role = 'employee')
)"""
# HR may promote an existing candidate membership to employee during hire.
_EDITABLE = _ALLOWED.replace("AND role = 'employee')", "AND role IN ('candidate', 'employee'))")


def upgrade():
    op.execute(f"""
        DROP POLICY membership_create ON public.tenant_memberships;
        DROP POLICY membership_edit ON public.tenant_memberships;
        CREATE POLICY membership_create ON public.tenant_memberships FOR INSERT
            WITH CHECK ({_TENANT} AND {_ALLOWED});
        CREATE POLICY membership_edit ON public.tenant_memberships FOR UPDATE
            USING ({_TENANT} AND {_EDITABLE})
            WITH CHECK ({_TENANT} AND {_ALLOWED});
        ALTER TABLE public.tenant_invitations
            ADD CONSTRAINT ck_tenant_invitations_not_owner CHECK (role <> 'tenant_owner');
    """)


def downgrade():
    op.execute("""
        ALTER TABLE public.tenant_invitations DROP CONSTRAINT ck_tenant_invitations_not_owner;
        DROP POLICY membership_create ON public.tenant_memberships;
        DROP POLICY membership_edit ON public.tenant_memberships;
        CREATE POLICY membership_create ON public.tenant_memberships FOR INSERT WITH CHECK (
            tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::bigint
            AND current_setting('app.role', true) IN ('tenant_owner', 'tenant_admin', 'hr')
        );
        CREATE POLICY membership_edit ON public.tenant_memberships FOR UPDATE USING (
            tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::bigint
            AND current_setting('app.role', true) IN ('tenant_owner', 'tenant_admin', 'hr')
        );
    """)
