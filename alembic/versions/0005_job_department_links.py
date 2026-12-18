"""link jobs to departments and hiring managers

Jobs get department_id and hiring_manager_id. Jobs and employees whose department text exactly matches one
department's name (ignoring case and surrounding spaces) are linked to it; the rest stay unlinked for HR to assign
on the Departments screen. The free-text `department` columns stay as display copies of the name.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-18 12:08:13.251826

"""
from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '0005'
down_revision: str | Sequence[str] | None = '0004'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# A department name that one department has, compared ignoring case and surrounding spaces.
_UNIQUE_MATCH = """
    SELECT d.id, d.name, lower(btrim(d.name)) AS key FROM departments d
    WHERE (SELECT count(*) FROM departments o WHERE lower(btrim(o.name)) = lower(btrim(d.name))) = 1
"""


def upgrade() -> None:
    """Upgrade schema."""
    op.create_index(op.f('ix_employees_department_id'), 'employees', ['department_id'], unique=False)
    op.add_column('job_postings', sa.Column('department_id', sa.Integer(), nullable=True))
    op.add_column('job_postings', sa.Column('hiring_manager_id', sa.Integer(), nullable=True))
    op.create_index(op.f('ix_job_postings_department_id'), 'job_postings', ['department_id'], unique=False)
    op.create_index(op.f('ix_job_postings_hiring_manager_id'), 'job_postings', ['hiring_manager_id'], unique=False)
    op.create_foreign_key('job_postings_hiring_manager_id_fkey', 'job_postings', 'users',
                          ['hiring_manager_id'], ['id'])
    op.create_foreign_key('job_postings_department_id_fkey', 'job_postings', 'departments',
                          ['department_id'], ['id'])

    for table in ('job_postings', 'employees'):
        op.execute(f"""
            UPDATE {table} t SET department_id = m.id, department = m.name
            FROM ({_UNIQUE_MATCH}) m
            WHERE t.department_id IS NULL AND lower(btrim(t.department)) = m.key
        """)


def downgrade() -> None:
    """Downgrade schema. Employee department links made by the upgrade are kept (that column predates it)."""
    op.drop_constraint('job_postings_department_id_fkey', 'job_postings', type_='foreignkey')
    op.drop_constraint('job_postings_hiring_manager_id_fkey', 'job_postings', type_='foreignkey')
    op.drop_index(op.f('ix_job_postings_hiring_manager_id'), table_name='job_postings')
    op.drop_index(op.f('ix_job_postings_department_id'), table_name='job_postings')
    op.drop_column('job_postings', 'hiring_manager_id')
    op.drop_column('job_postings', 'department_id')
    op.drop_index(op.f('ix_employees_department_id'), table_name='employees')
