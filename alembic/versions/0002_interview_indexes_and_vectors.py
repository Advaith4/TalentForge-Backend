"""Version the application integrity indexes and PostgreSQL vector storage."""

import sqlalchemy as sa

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "idx_candidate_applications_candidate_job_unique",
        "candidate_applications",
        ["candidate_user_id", "job_id"],
        unique=True,
    )
    application_present = sa.text("application_id IS NOT NULL")
    op.create_index(
        "idx_interview_sessions_application_unique",
        "interview_sessions",
        ["application_id"],
        unique=True,
        postgresql_where=application_present,
        sqlite_where=application_present,
    )
    op.create_index(
        "idx_interview_sessions_user_status_created",
        "interview_sessions",
        ["user_id", "status", "created_at"],
    )
    op.create_index("idx_credibility_candidate_created", "candidate_credibility_reports", ["candidate_id", "created_at"])
    op.create_index(
        "idx_intelligence_candidate_status_score",
        "interview_intelligence_reports",
        ["candidate_id", "status", "overall_score"],
    )

    if op.get_context().dialect.name == "postgresql":
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")
        op.execute("""
            CREATE TABLE rag_chunks (
                id TEXT NOT NULL,
                collection_name TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding vector(384) NOT NULL,
                metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY (collection_name, id)
            )
        """)
        op.create_index("idx_rag_chunks_collection", "rag_chunks", ["collection_name"])
        op.execute("CREATE INDEX idx_rag_chunks_embedding_cosine ON rag_chunks USING hnsw (embedding vector_cosine_ops)")


def downgrade() -> None:
    if op.get_context().dialect.name == "postgresql":
        op.drop_table("rag_chunks")
    op.drop_index("idx_intelligence_candidate_status_score", table_name="interview_intelligence_reports")
    op.drop_index("idx_credibility_candidate_created", table_name="candidate_credibility_reports")
    op.drop_index("idx_interview_sessions_user_status_created", table_name="interview_sessions")
    op.drop_index("idx_interview_sessions_application_unique", table_name="interview_sessions")
    op.drop_index("idx_candidate_applications_candidate_job_unique", table_name="candidate_applications")
