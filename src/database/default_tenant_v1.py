"""Stable PostgreSQL DDL and backfill shared by revision 0006 and legacy startup."""

SEED_TENANT = """
INSERT INTO public.tenants (public_id, slug, name, status, plan, settings, created_at)
VALUES (gen_random_uuid()::text, 'default', 'TalentForge AI', 'active', 'free', '{}',
        timezone('utc', now()))
ON CONFLICT (slug) DO NOTHING
"""

BACKFILL_MEMBERSHIPS = """
INSERT INTO public.tenant_memberships (tenant_id, user_id, role, status, created_at)
SELECT t.id, u.id, CASE WHEN lower(u.role) = 'admin' THEN 'tenant_admin' ELSE lower(u.role) END,
       'active', timezone('utc', now())
FROM public.users AS u CROSS JOIN public.tenants AS t
WHERE t.slug = 'default' AND lower(u.role) IN ('admin', 'hr', 'manager', 'employee')
ON CONFLICT (tenant_id, user_id) DO NOTHING
"""

SYNC_FUNCTION = """
CREATE OR REPLACE FUNCTION public.tf_sync_default_membership() RETURNS trigger
LANGUAGE plpgsql SET search_path = pg_catalog AS $$
BEGIN
    IF TG_OP = 'UPDATE' AND lower(NEW.role) IS NOT DISTINCT FROM lower(OLD.role) THEN
        RETURN NEW;
    END IF;

    IF lower(NEW.role) IN ('admin', 'hr', 'manager', 'employee') THEN
        INSERT INTO public.tenant_memberships (tenant_id, user_id, role, status, created_at)
        SELECT id, NEW.id, CASE WHEN lower(NEW.role) = 'admin' THEN 'tenant_admin' ELSE lower(NEW.role) END,
               'active', timezone('utc', now())
        FROM public.tenants WHERE slug = 'default'
        ON CONFLICT (tenant_id, user_id) DO UPDATE SET role = EXCLUDED.role;
    ELSIF TG_OP = 'UPDATE' THEN
        UPDATE public.tenant_memberships
        SET role = 'candidate'
        WHERE user_id = NEW.id AND tenant_id = (SELECT id FROM public.tenants WHERE slug = 'default');
    END IF;
    RETURN NEW;
END;
$$
"""

SYNC_TRIGGER = """
CREATE OR REPLACE TRIGGER tf_sync_default_membership
AFTER INSERT OR UPDATE OF role ON public.users
FOR EACH ROW EXECUTE FUNCTION public.tf_sync_default_membership()
"""

SCOPED_SYNC_FUNCTION = SYNC_FUNCTION.replace(
    "BEGIN\n",
    """BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM public.tenants
        WHERE slug = 'default' AND id = NULLIF(current_setting('app.tenant_id', true), '')::bigint
    ) THEN
        RETURN NEW;
    END IF;
""",
    1,
)

INSTALL_STATEMENTS = (SEED_TENANT, SYNC_FUNCTION, SYNC_TRIGGER, BACKFILL_MEMBERSHIPS)
