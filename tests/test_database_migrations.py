import os
from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url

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
    finally:
        engine.dispose()
