import os

import psycopg2
import pytest

from sqlalchemy.engine import make_url

os.environ["AUTH_THROTTLE_ENABLED"] = "false"
os.environ["SECRET_KEY"] = "test-secret-key-for-talentforge"
os.environ["PGSSLMODE"] = "disable"
# The test network has no AI providers: guard checks use their built-in rules only.
os.environ.setdefault("GUARD_INJECTION_MODELS", "")
os.environ.setdefault("GUARD_ANSWER_MODELS", "")
os.environ.setdefault("GUARD_DEEP_INJECTION_MODELS", "")
pg_test_url = os.getenv("TEST_DATABASE_URL") or os.getenv("POSTGRES_TEST_URL")
if not pg_test_url:
    raise pytest.UsageError(
        "Set TEST_DATABASE_URL to a throwaway PostgreSQL database. "
        "Start one with: docker compose --profile test up -d postgres-test"
    )
# The session start drops every table, so refuse anything that is not clearly a test database.
if "test" not in (make_url(pg_test_url).database or ""):
    raise pytest.UsageError("TEST_DATABASE_URL must name a database whose name contains 'test'.")
os.environ["DATABASE_URL"] = pg_test_url
# Tests build their tables with create_all instead of Alembic.
os.environ["DATABASE_SCHEMA_MODE"] = "legacy"


def pytest_sessionstart(session):
    session.config._pg_available = False
    if not pg_test_url:
        return
    try:
        conn = psycopg2.connect(pg_test_url)
        conn.set_session(autocommit=True)
        cur = conn.cursor()
        cur.execute("DROP SCHEMA public CASCADE")
        cur.execute("CREATE SCHEMA public")
        cur.close()
        conn.close()
        session.config._pg_available = True
        print("[conftest] PostgreSQL test database reset: talentforge_test")
    except Exception as e:
        print(
            "[conftest] PostgreSQL test database unavailable; skipping schema reset. "
            f"Integration tests requiring DB will fail. Error: {type(e).__name__}"
        )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: marks tests that require PostgreSQL (deselect with '-m \"not integration\"')",
    )


def pytest_collection_modifyitems(config, items):
    if getattr(config, "_pg_available", False):
        return
    skip_db = pytest.mark.skip(reason="PostgreSQL test database not available")
    for item in items:
        if item.get_closest_marker("integration"):
            item.add_marker(skip_db)


@pytest.fixture(scope="session", autouse=True)
def engineering_department(request):
    """Jobs need a department; tests that post jobs name this one."""
    if not getattr(request.config, "_pg_available", False):
        return None
    os.environ.setdefault("AUTO_CREATE_DB_SCHEMA", "true")
    from sqlmodel import Session, select

    from src.database.connection import create_db_and_tables, engine
    from src.models import Department

    create_db_and_tables()
    with Session(engine) as session:
        dept = session.exec(select(Department).where(Department.name == "Engineering")).first()
        if dept is None:
            dept = Department(name="Engineering")
            session.add(dept)
            session.commit()
            session.refresh(dept)
        return dept.id
