"""Phase 7 static guards: new code cannot silently bypass tenant isolation."""
import re
from pathlib import Path

from sqlmodel import SQLModel

import src.models  # noqa: F401  (registers every table)
from src.database.tenant_rls import APP_TABLES

SRC = Path(__file__).resolve().parents[2] / "src"

# Tables outside APP_TABLES that have their own reviewed row-level security policy.
REVIEWED_OUTSIDE_APP_TABLES = {
    "browser_sessions": "RLS keyed by app.user_id (migration 0013)",
}


def test_every_mapped_table_is_classified_for_rls():
    unclassified = set(SQLModel.metadata.tables) - set(APP_TABLES) - set(REVIEWED_OUTSIDE_APP_TABLES)
    assert not unclassified, (
        f"Add {sorted(unclassified)} to the tenant partition/RLS lists, or review it and "
        "list it in REVIEWED_OUTSIDE_APP_TABLES with the policy that protects it."
    )


def test_no_unscoped_sessions_outside_database_package():
    pattern = re.compile(r"\bSession\(\s*(?:\w+\.)?engine\b")
    offenders = [
        f"{path.relative_to(SRC.parent)}:{number}"
        for path in SRC.rglob("*.py")
        if "database" not in path.relative_to(SRC).parts[:1]
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert not offenders, f"Use tenant_session()/get_session instead of Session(engine): {offenders}"
