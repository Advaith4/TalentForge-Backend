from math import ceil
from typing import Any, Sequence

from sqlalchemy import func
from sqlmodel import Session, select


def build_paginated_response(
    items: Sequence[Any],
    total: int,
    page: int,
    page_size: int,
) -> dict[str, Any]:
    """Return a consistent paginated envelope for list endpoints."""
    safe_page_size = max(1, page_size)
    total_pages = max(1, ceil(total / safe_page_size)) if total > 0 else 1
    return {
        "items": list(items),
        "total": total,
        "page": page,
        "page_size": safe_page_size,
        "total_pages": total_pages,
    }


def paginate_query(
    session: Session,
    stmt: Any,
    page: int,
    page_size: int,
) -> tuple[list[Any], int]:
    """Execute a SQLModel/SQLAlchemy select statement with COUNT(*) and OFFSET/LIMIT."""
    count_stmt = select(func.count()).select_from(stmt.order_by(None).subquery())
    total = int(session.exec(count_stmt).one() or 0)
    offset = (page - 1) * page_size
    rows = list(session.exec(stmt.offset(offset).limit(page_size)).all())
    return rows, total


def paginate_sequence(
    items: Sequence[Any],
    page: int,
    page_size: int,
) -> dict[str, Any]:
    """Paginate an already-assembled sequence into the standard response envelope."""
    total = len(items)
    offset = (page - 1) * page_size
    sliced = list(items[offset : offset + page_size])
    return build_paginated_response(sliced, total, page, page_size)
