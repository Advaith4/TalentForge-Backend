import os
from pathlib import Path
from uuid import uuid4

import pytest
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError

from alembic import command
from src.database.migration_state import verify_migrations


@pytest.fixture
def empty_database_url():
    """Create an empty database next to the test database, and drop it afterwards."""
    base = make_url(os.environ["DATABASE_URL"])
    name = f"{base.database}_migrations"
    admin = create_engine(base, isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text(f'DROP DATABASE IF EXISTS "{name}"'))
        connection.execute(text(f'CREATE DATABASE "{name}"'))
    try:
        yield base.set(database=name).render_as_string(hide_password=False)
    finally:
        with admin.connect() as connection:
            connection.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


@pytest.mark.integration
def test_versioned_schema_requires_upgrade_and_matches_models(monkeypatch, empty_database_url):
    monkeypatch.setenv("DATABASE_URL", empty_database_url)
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    engine = create_engine(empty_database_url)
    try:
        with pytest.raises(RuntimeError, match="Database schema revision is out of date"):
            verify_migrations(engine)

        command.upgrade(config, "0005")
        with engine.begin() as connection:
            connection.execute(text("""
                INSERT INTO users (username, hashed_password, role, is_active, created_at)
                VALUES ('legacy_admin', 'unused', 'admin', true, now()),
                       ('legacy_candidate', 'unused', 'candidate', true, now())
            """))
        command.upgrade(config, "0006")
        with engine.begin() as connection:
            connection.execute(text("""
                INSERT INTO departments (name, description, is_active, created_at, updated_at)
                VALUES ('Before partitioning', '', true, now(), now())
            """))
        command.upgrade(config, "head")
        command.upgrade(config, "head")
        verify_migrations(engine)
        command.check(config)
        indexes = inspect(engine).get_indexes("candidate_applications")
        assert any(
            index["name"] == "idx_candidate_applications_candidate_job_unique" and index["unique"]
            for index in indexes
        )
        with engine.connect() as connection:
            assert connection.execute(text("""
                SELECT t.slug, t.status, u.username, m.role, m.status
                FROM tenant_memberships m
                JOIN tenants t ON t.id = m.tenant_id
                JOIN users u ON u.id = m.user_id
            """)).all() == [("default", "active", "legacy_admin", "tenant_admin", "active")]
            assert connection.execute(text("""
                SELECT t.slug FROM departments d JOIN tenants t ON t.id = d.tenant_id
                WHERE d.name = 'Before partitioning'
            """)).scalar_one() == "default"
            assert connection.execute(text("""
                SELECT count(*) FROM pg_policies
                WHERE schemaname = 'public' AND policyname = 'tenant_isolation'
            """)).scalar_one() == 34
            assert connection.execute(text("""
                SELECT relrowsecurity FROM pg_class WHERE oid = 'public.departments'::regclass
            """)).scalar_one() is False

        with engine.connect() as connection:
            default_id = connection.execute(text("SELECT id FROM tenants WHERE slug = 'default'")).scalar_one()
            other_id = connection.execute(text("""
                INSERT INTO tenants (public_id, slug, name, status, plan, settings, created_at)
                VALUES (gen_random_uuid()::text, 'second', 'Second', 'active', 'free', '{}', now())
                RETURNING id
            """)).scalar_one()
            connection.execute(text("""
                INSERT INTO departments (name, description, is_active, created_at, updated_at, tenant_id)
                VALUES ('Other tenant', '', true, now(), now(), :tid)
            """), {"tid": other_id})
            # Activate one policy in the disposable database and exercise it as a non-owner.
            role = f"tf_policy_test_{uuid4().hex}"
            connection.exec_driver_sql(f"CREATE ROLE {role} NOLOGIN NOBYPASSRLS")
            connection.exec_driver_sql(f"GRANT USAGE ON SCHEMA public TO {role}")
            connection.exec_driver_sql(f"GRANT SELECT, INSERT ON departments TO {role}")
            connection.exec_driver_sql(f"GRANT USAGE ON SEQUENCE departments_id_seq TO {role}")
            connection.exec_driver_sql("ALTER TABLE departments ENABLE ROW LEVEL SECURITY")
            connection.exec_driver_sql("ALTER TABLE departments FORCE ROW LEVEL SECURITY")
            connection.exec_driver_sql(f"SET LOCAL ROLE {role}")
            assert connection.execute(text("SELECT name FROM departments")).all() == []
            connection.execute(text("SELECT set_config('app.tenant_id', :tid, true)"), {"tid": str(default_id)})
            assert connection.execute(text("SELECT name FROM departments")).all() == [("Before partitioning",)]
            with pytest.raises(DBAPIError, match="row-level security"), connection.begin_nested():
                connection.execute(text("""
                    INSERT INTO departments (name, description, is_active, created_at, updated_at, tenant_id)
                    VALUES ('Wrong tenant', '', true, now(), now(), :tid)
                """), {"tid": other_id})
    finally:
        engine.dispose()
