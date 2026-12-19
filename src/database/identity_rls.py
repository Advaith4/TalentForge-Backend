"""Database-side identity and consent policy definitions for revision 0011."""

from src.database.tenant_rls import CONSENT_TABLES, TENANT_ID, USER_ID


def install_identity_policies():
    yield "CREATE EXTENSION IF NOT EXISTS pgcrypto"
    own = f"id = {USER_ID}"
    role = "current_setting('app.role', true)"
    member = (
        f"({role} IN ('employee', 'hr', 'manager', 'tenant_admin', 'tenant_owner')"
        " AND EXISTS (SELECT 1 FROM public.tenant_memberships m"
        f" WHERE m.tenant_id = {TENANT_ID} AND m.user_id = users.id"
        f" AND (m.status = 'active' OR {role} IN ('tenant_admin', 'tenant_owner'))))"
    )
    yield "CREATE POLICY identity_maintenance ON public.users TO CURRENT_USER USING (true) WITH CHECK (true)"
    yield f"CREATE POLICY identity_read ON public.users FOR SELECT USING ({own} OR {member} OR {_consent('users.id')})"
    for table in CONSENT_TABLES:
        yield f"ALTER POLICY tenant_read ON public.{table} USING (({TENANT_ID} IS NOT NULL AND user_id = {USER_ID}) OR {_consent(f'{table}.user_id')})"
    owner = f"{TENANT_ID} IS NOT NULL AND user_id = {USER_ID}"
    yield f"ALTER POLICY owner_update ON public.candidate_documents USING ({owner}) WITH CHECK ({owner})"
    yield f"""
CREATE POLICY application_withdrawal_scope ON public.candidate_applications AS RESTRICTIVE
FOR SELECT USING (withdrawn_at IS NULL OR candidate_user_id = {USER_ID})
"""
    yield f"""
CREATE POLICY application_withdrawal_write ON public.candidate_applications AS RESTRICTIVE
FOR UPDATE USING (withdrawn_at IS NULL OR candidate_user_id = {USER_ID})
WITH CHECK (withdrawn_at IS NULL OR candidate_user_id = {USER_ID})
"""
    yield """
CREATE FUNCTION public.tf_keep_withdrawal() RETURNS trigger
LANGUAGE plpgsql SET search_path = pg_catalog, pg_temp AS $$
BEGIN
    IF OLD.withdrawn_at IS NOT NULL AND NEW.withdrawn_at IS DISTINCT FROM OLD.withdrawn_at THEN
        RAISE EXCEPTION 'Application withdrawal cannot be reversed' USING ERRCODE = '42501';
    END IF;
    RETURN NEW;
END;
$$
"""
    yield """
CREATE TRIGGER tf_keep_withdrawal BEFORE UPDATE OF withdrawn_at ON public.candidate_applications
FOR EACH ROW EXECUTE FUNCTION public.tf_keep_withdrawal()
"""
    yield f"""
CREATE POLICY candidate_vector_consent ON public.rag_chunks AS RESTRICTIVE FOR SELECT USING (
    collection_name NOT IN ('candidate_profiles', 'interview_reports')
    OR metadata->>'user_id' = ({USER_ID})::text
    OR {_consent("NULLIF(CASE WHEN metadata->>'user_id' ~ '^[0-9]{1,10}$' THEN metadata->>'user_id' END, '')::bigint",
                app_id_sql="COALESCE(metadata->>'application_id', CASE WHEN collection_name = 'candidate_profiles' THEN metadata->>'entity_id' END)")}
)
"""
    yield """
DO $install$
DECLARE
    crypto_schema text;
BEGIN
    SELECT n.nspname INTO STRICT crypto_schema
    FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace
    WHERE e.extname = 'pgcrypto';
    EXECUTE format($ddl$
        CREATE FUNCTION public.tf_verify_login(login_name text, supplied_password text)
        RETURNS integer
        LANGUAGE plpgsql SECURITY DEFINER
        SET search_path = pg_catalog, pg_temp AS $body$
        DECLARE
            uid integer;
            verifier text;
            active boolean;
            verified boolean;
        BEGIN
            SELECT u.id, u.hashed_password, u.is_active INTO uid, verifier, active
            FROM public.users u WHERE u.username = login_name;
            -- pgcrypto accepts $2a$ bcrypt verifiers. Existing Python bcrypt
            -- records use $2b$; their bounded password semantics are the same.
            IF verifier IS NULL OR left(verifier, 4) NOT IN ('$2a$', '$2b$') OR length(verifier) <> 60 THEN
                uid := NULL;
                verifier := '$2a$12$Nr3YhZsdnkefIhnXsUxjmeJF0hmaoCtatxB.rLv133rbpskmJCoUS';
            END IF;
            verifier := '$2a$' || substr(verifier, 5);
            verified := %I.crypt(supplied_password, verifier) = verifier;
            IF verified AND active THEN
                RETURN uid;
            END IF;
            RETURN NULL;
        EXCEPTION WHEN invalid_parameter_value THEN
            RETURN NULL;
        END;
        $body$
    $ddl$, crypto_schema);
END
$install$
"""
    yield """
CREATE FUNCTION public.tf_register_candidate(login_name text, verifier text)
RETURNS integer
LANGUAGE sql SECURITY DEFINER
SET search_path = pg_catalog, pg_temp AS $$
    INSERT INTO public.users (username, hashed_password, role, is_active, location, experience, created_at)
    VALUES (login_name, verifier, 'candidate', true, 'India', 'Entry-level', timezone('utc', now()))
    ON CONFLICT (username) DO NOTHING
    RETURNING id
$$
"""
    yield "REVOKE ALL ON FUNCTION public.tf_verify_login(text, text) FROM PUBLIC"
    yield "REVOKE ALL ON FUNCTION public.tf_register_candidate(text, text) FROM PUBLIC"
    yield """
DO $$
DECLARE
    principal text;
BEGIN
    FOR principal IN SELECT rolname FROM pg_roles WHERE rolname IN ('anon', 'authenticated') LOOP
        EXECUTE format('REVOKE ALL ON FUNCTION public.tf_verify_login(text, text) FROM %I', principal);
        EXECUTE format('REVOKE ALL ON FUNCTION public.tf_register_candidate(text, text) FROM %I', principal);
    END LOOP;
END
$$
"""


def _consent(user_column, *, app_id_sql=None):
    same_application = f" AND a.id::text = {app_id_sql}" if app_id_sql else ""
    return (
        "(current_setting('app.role', true) IN ('hr', 'manager', 'tenant_admin', 'tenant_owner')"
        " AND EXISTS (SELECT 1 FROM public.candidate_applications a"
        f" WHERE a.tenant_id = {TENANT_ID} AND a.candidate_user_id = {user_column}"
        f" AND a.withdrawn_at IS NULL AND a.status NOT IN ('Rejected', 'Hired'){same_application}))"
    )
