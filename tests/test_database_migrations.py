from pathlib import Path

import pytest
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from alembic import command
from src.database.migration_state import verify_migrations


def test_versioned_sqlite_schema_requires_upgrade_and_matches_models(monkeypatch, tmp_path):
    database_url = f"sqlite:///{(tmp_path / 'migration.sqlite3').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    engine = create_engine(database_url)
    try:
        with pytest.raises(RuntimeError, match="Database schema revision is out of date"):
            verify_migrations(engine)

        command.upgrade(config, "head")
        command.upgrade(config, "head")
        verify_migrations(engine)
        command.check(config)
        indexes = inspect(engine).get_indexes("candidate_applications")
        assert any(
            index["name"] == "idx_candidate_applications_candidate_job_unique" and index["unique"]
            for index in indexes
        )
    finally:
        engine.dispose()
