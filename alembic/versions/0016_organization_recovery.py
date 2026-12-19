"""Track tenant access-token generations across deletion recovery."""

import sqlalchemy as sa
from alembic import op

revision = "0016"
down_revision = "0015"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("tenants", sa.Column("access_generation", sa.Integer(), nullable=False, server_default="0"))


def downgrade():
    op.drop_column("tenants", "access_generation")
