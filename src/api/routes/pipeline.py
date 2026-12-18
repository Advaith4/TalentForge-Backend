"""Hiring pipeline board. Moving a card is POST /api/applications/{id}/stage."""
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlmodel import Session

from src.api.dependencies import require_roles
from src.services.recruitment import scope
from src.database.connection import get_session
from src.models import User
from src.services.recruitment.queries import pipeline_board

router = APIRouter(prefix="/api/pipeline", tags=["pipeline"])


@router.get("")
def get_pipeline_board(
    session: Annotated[Session, Depends(get_session)],
    current_user: Annotated[User, Depends(require_roles("hr", "manager"))],
    job_id: int | None = None,
    q: Annotated[str, Query(max_length=100)] = "",
    sort: str = "recent",
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
    stage: str | None = None,
):
    """Stages in board order, each with its total count and `limit` cards from `offset`.

    Pass `stage` to page through one column: only that column gets cards.
    """
    return pipeline_board(session, job_id=job_id, query=q, sort=sort, limit=limit, offset=offset, stage=stage,
                          job_condition=scope.job_condition(session, current_user))
