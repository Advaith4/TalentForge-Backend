import os
from uuid import uuid4

import psycopg2
import pytest

os.environ["AUTH_THROTTLE_ENABLED"] = "false"
os.environ["PGSSLMODE"] = "disable"
pg_test_url = os.getenv("TEST_DATABASE_URL") or os.getenv("POSTGRES_TEST_URL")
if pg_test_url:
    os.environ["DATABASE_URL"] = pg_test_url
    os.environ["PGSSLMODE"] = os.getenv("PGSSLMODE", "disable")
else:
    # Default to isolated SQLite DB for testing if PostgreSQL is not configured
    os.environ["DATABASE_URL"] = f"sqlite:///data/test_{uuid4().hex}.db"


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
