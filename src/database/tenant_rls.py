"""Policy catalog and guarded PostgreSQL rollout for tenant isolation."""

from sqlalchemy import text

from src.database.tenant_partition_v1 import TENANT_TABLES

CONSENT_TABLES = ("candidate_profiles", "candidate_documents", "resumes")
OWNER_TABLES = ("career_coach_memory", "mock_interview_sessions")
RLS_TABLES = (*TENANT_TABLES, *CONSENT_TABLES, *OWNER_TABLES, "users", "tenant_ai_usage")
APP_TABLES = (*RLS_TABLES, "tenants", "tenant_memberships", "tenant_invitations")
TENANT_ID = "NULLIF(current_setting('app.tenant_id', true), '')::bigint"
USER_ID = "NULLIF(current_setting('app.user_id', true), '')::bigint"
STRICT_DEFAULT = """
CREATE OR REPLACE FUNCTION public.tf_write_tenant_id() RETURNS bigint
LANGUAGE plpgsql STABLE SET search_path = pg_catalog AS $$
DECLARE
    active_id bigint := NULLIF(current_setting('app.tenant_id', true), '')::bigint;
BEGIN
    IF active_id IS NULL THEN
        RAISE EXCEPTION 'Tenant context is required for tenant-owned writes' USING ERRCODE = '42501';
    END IF;
    RETURN active_id;
END;
$$
"""


def consent_policy_statements():
    for table in (*CONSENT_TABLES, *OWNER_TABLES):
        own = f"({TENANT_ID} IS NOT NULL AND user_id = {USER_ID})"
        visible = own
        if table in CONSENT_TABLES:
            visible += (
                " OR (current_setting('app.role', true) IN ('hr', 'manager', 'tenant_admin', 'tenant_owner')"
                " AND EXISTS (SELECT 1 FROM public.candidate_applications a"
                f" WHERE a.tenant_id = {TENANT_ID} AND a.candidate_user_id = {table}.user_id))"
            )
        yield f"CREATE POLICY tenant_read ON public.{table} FOR SELECT USING ({visible})"
        yield f"CREATE POLICY owner_insert ON public.{table} FOR INSERT WITH CHECK ({own})"
        edit = visible if table == "candidate_documents" else own
        yield f"CREATE POLICY owner_update ON public.{table} FOR UPDATE USING ({edit}) WITH CHECK ({edit})"
        yield f"CREATE POLICY owner_delete ON public.{table} FOR DELETE USING ({own})"


def assert_runtime_role(connection):
    role = connection.execute(text("""
        SELECT current_user, rolsuper, rolbypassrls, rolcreaterole
        FROM pg_roles WHERE rolname = current_user
    """)).one()
    if role[0] != "tf_app" or any(role[1:]):
        raise RuntimeError("Enforced tenant isolation requires the non-privileged tf_app login")
    if connection.execute(text("""
        SELECT EXISTS (
            SELECT 1 FROM pg_auth_members m JOIN pg_roles r ON r.oid = m.member
            WHERE r.rolname = current_user
        )
    """)).scalar_one():
        raise RuntimeError("tf_app must not inherit or assume other database roles")
    unsafe = connection.execute(text("""
        SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'public' AND c.relname = ANY(:tables)
          AND (NOT c.relrowsecurity OR NOT c.relforcerowsecurity OR pg_has_role(c.relowner, 'MEMBER'))
    """), {"tables": list(RLS_TABLES)}).scalars().all()
    if unsafe:
        raise RuntimeError(f"Tenant RLS is not enforced for: {', '.join(sorted(unsafe))}")
    if connection.execute(text("SELECT has_schema_privilege(current_user, 'public', 'CREATE')")).scalar_one():
        raise RuntimeError("tf_app must not have CREATE permission on the application schema")
    if connection.execute(text("""
        SELECT has_column_privilege(current_user, 'public.users', 'hashed_password', 'SELECT')
            OR has_column_privilege(current_user, 'public.users', 'email', 'SELECT')
    """)).scalar_one():
        raise RuntimeError("tf_app must not be able to select account email addresses or password hashes")


def restrict_identity_access(connection):
    connection.exec_driver_sql("REVOKE ALL PRIVILEGES ON public.users FROM tf_app")
    connection.exec_driver_sql("REVOKE SELECT (hashed_password, email) ON public.users FROM tf_app")
    connection.exec_driver_sql("""
        GRANT SELECT (id, username, role, target_role, location, experience, is_active, created_at)
        ON public.users TO tf_app
    """)
    connection.exec_driver_sql("GRANT EXECUTE ON FUNCTION public.tf_verify_login(text, text) TO tf_app")
    connection.exec_driver_sql("GRANT EXECUTE ON FUNCTION public.tf_register_candidate(text, text) TO tf_app")


def set_enforcement(connection, enabled: bool):
    for table in RLS_TABLES:
        if enabled:
            connection.exec_driver_sql(f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY")
            connection.exec_driver_sql(f"ALTER TABLE public.{table} FORCE ROW LEVEL SECURITY")
        else:
            connection.exec_driver_sql(f"ALTER TABLE public.{table} NO FORCE ROW LEVEL SECURITY")
            connection.exec_driver_sql(f"ALTER TABLE public.{table} DISABLE ROW LEVEL SECURITY")
    connection.exec_driver_sql(STRICT_DEFAULT)
    if enabled:
        restrict_identity_access(connection)


def revoke_postgrest(connection):
    roles = connection.execute(text("""
        SELECT rolname FROM pg_roles WHERE rolname IN ('anon', 'authenticated')
    """)).scalars().all()
    if not roles:
        return
    principals = ", ".join(roles)
    tables = ", ".join(f"public.{table}" for table in APP_TABLES)
    connection.exec_driver_sql(f"REVOKE ALL PRIVILEGES ON TABLE {tables} FROM {principals}")
    exposed = connection.execute(text("""
        SELECT DISTINCT t.name FROM unnest(CAST(:tables AS text[])) AS t(name)
        CROSS JOIN unnest(CAST(:roles AS text[])) AS r(name)
        WHERE has_table_privilege(r.name, format('public.%I', t.name),
                                  'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER')
           OR has_any_column_privilege(r.name, format('public.%I', t.name), 'SELECT,INSERT,UPDATE,REFERENCES')
    """), {"tables": list(APP_TABLES), "roles": roles}).scalars().all()
    if exposed:
        raise RuntimeError(f"Indirect PostgREST grants remain for: {', '.join(sorted(exposed))}")
    identity_functions = (
        "public.tf_verify_login(text,text)", "public.tf_register_candidate(text,text)",
    )
    if connection.execute(text("""
        SELECT EXISTS (
            SELECT 1 FROM unnest(CAST(:roles AS text[])) AS r(name)
            CROSS JOIN unnest(CAST(:functions AS text[])) AS f(name)
            WHERE has_function_privilege(r.name, f.name, 'EXECUTE')
        )
    """), {"roles": roles, "functions": list(identity_functions)}).scalar_one():
        raise RuntimeError("PostgREST roles can execute a restricted account function")
