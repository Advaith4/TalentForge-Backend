import os

from sqlalchemy import create_engine, pool
from sqlmodel import SQLModel

import src.models  # noqa: F401 - register the complete application schema
from alembic import context

MIGRATION_MANAGED_INDEXES = {
    "idx_candidate_applications_candidate_job_unique",
    "idx_interview_sessions_application_unique",
    "idx_interview_sessions_user_status_created",
    "idx_credibility_candidate_created",
    "idx_intelligence_candidate_status_score",
}


def include_object(_object, name: str, kind: str, _reflected: bool, _compare_to) -> bool:
    if kind == "index":
        return name not in MIGRATION_MANAGED_INDEXES
    return True


def include_name(name: str | None, kind: str, _parents) -> bool:
    return kind != "table" or name != "rag_chunks"


def database_url() -> str:
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("Set DATABASE_URL explicitly to the database you intend to migrate.")
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql://", 1)
    return url


def run_migrations() -> None:
    options = {
        "target_metadata": SQLModel.metadata,
        "compare_type": True,
        "include_object": include_object,
        "include_name": include_name,
    }
    if context.is_offline_mode():
        context.configure(url=database_url(), literal_binds=True, **options)
        with context.begin_transaction():
            context.run_migrations()
        return

    engine = create_engine(database_url(), poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            context.configure(connection=connection, **options)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


run_migrations()
