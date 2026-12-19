"""Give existing and new job postings public UUID identifiers."""

import sqlalchemy as sa
from alembic import op

revision = "0017"
down_revision = "0016"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("job_postings", sa.Column("public_id", sa.String(36),
                  server_default=sa.text("gen_random_uuid()::text"), nullable=False))
    op.create_index("ix_job_postings_public_id", "job_postings", ["public_id"], unique=True)


def downgrade():
    op.drop_index("ix_job_postings_public_id", table_name="job_postings")
    op.drop_column("job_postings", "public_id")
