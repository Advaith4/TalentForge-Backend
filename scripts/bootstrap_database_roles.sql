-- Run through psql as a database administrator. Set login passwords separately.
BEGIN;
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'tf_migrator') THEN
        CREATE ROLE tf_migrator LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'tf_app') THEN
        CREATE ROLE tf_app LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION NOBYPASSRLS;
    END IF;
    IF EXISTS (
        SELECT 1 FROM pg_roles
        WHERE rolname IN ('tf_app', 'tf_migrator')
          AND (rolsuper OR rolcreatedb OR rolcreaterole OR rolreplication OR rolbypassrls)
    ) OR EXISTS (
        SELECT 1 FROM pg_auth_members
        WHERE member = (SELECT oid FROM pg_roles WHERE rolname = 'tf_app')
    ) THEN
        RAISE EXCEPTION 'Existing TalentForge roles have unexpected privileges or memberships';
    END IF;
END;
$$;
GRANT USAGE, CREATE ON SCHEMA public TO tf_migrator;
GRANT USAGE ON SCHEMA public TO tf_app;
DO $$
BEGIN
    IF has_schema_privilege('tf_app', 'public', 'CREATE') THEN
        RAISE EXCEPTION 'tf_app can create objects in public; review schema ownership and PUBLIC grants';
    END IF;
END;
$$;
ALTER DEFAULT PRIVILEGES FOR ROLE tf_migrator IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO tf_app;
ALTER DEFAULT PRIVILEGES FOR ROLE tf_migrator IN SCHEMA public
    GRANT USAGE ON SEQUENCES TO tf_app;
COMMIT;
