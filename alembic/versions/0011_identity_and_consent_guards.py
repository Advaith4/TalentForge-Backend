"""Protect global identities, make shared documents read-only, and honor withdrawn consent."""

from alembic import op
import sqlalchemy as sa

from src.database.identity_rls import install_identity_policies

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("candidate_applications", sa.Column("withdrawn_at", sa.DateTime()))
    for statement in install_identity_policies():
        op.execute(statement)


def downgrade() -> None:
    raise RuntimeError("Revision 0011 protects account credentials and withdrawn consent. Roll forward to repair it.")
