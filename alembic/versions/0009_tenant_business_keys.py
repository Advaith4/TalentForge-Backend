"""Business uniqueness and vector document keys include their tenant."""

from alembic import op

from src.database.tenant_keys import TENANT_KEYS, install_tenant_keys

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for statement in install_tenant_keys():
        op.execute(statement)


def downgrade() -> None:
    op.drop_constraint("rag_chunks_pkey", "rag_chunks", type_="primary")
    op.create_primary_key("rag_chunks_pkey", "rag_chunks", ["collection_name", "id"])
    for table, column in TENANT_KEYS:
        op.drop_index(f"ux_{table}_tenant_{column}", table_name=table)
    op.create_unique_constraint("departments_name_key", "departments", ["name"])
    for table, column in TENANT_KEYS:
        if table in {"employees", "employee_profiles"}:
            op.drop_index(f"ix_{table}_{column}", table_name=table)
            op.create_index(f"ix_{table}_{column}", table, [column], unique=True)
