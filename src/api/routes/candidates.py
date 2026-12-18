from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlmodel import Session, select

from src.api.dependencies import require_roles
from src.services.recruitment import scope
from src.database.connection import get_session
from src.models import CandidateApplication, User
from src.services.recruitment_ai import application_payload
from src.shared.pagination import build_paginated_response, paginate_query

router = APIRouter(prefix="/api/candidates", tags=["candidates"])


@router.get("")
def list_candidates(
    search: str | None = None,
    page: int | None = Query(default=None, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager")),
):
    stmt = (
        select(User)
        .where(User.role == "candidate")
        .order_by(User.created_at.desc(), User.id.desc())
    )
    visible = scope.visible_candidate_ids(session, current_user)
    if visible is not None:
        stmt = stmt.where(User.id.in_(visible or [-1]))
    if search and search.strip():
        stmt = stmt.where(User.username.ilike(f"%{search.strip()}%"))
    if page is not None:
        candidates, total = paginate_query(session, stmt, page, page_size)
        return build_paginated_response(
            [_candidate_payload(session, candidate, viewer=current_user) for candidate in candidates],
            total,
            page,
            page_size,
        )
    candidates = session.exec(stmt).all()
    return [_candidate_payload(session, candidate, viewer=current_user) for candidate in candidates]


@router.get("/{candidate_id}")
def get_candidate(
    candidate_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager")),
):
    candidate = session.get(User, candidate_id)
    if not candidate or candidate.role != "candidate":
        raise HTTPException(status_code=404, detail="Candidate not found")
    scope.require_candidate(session, current_user, candidate_id)
    return _candidate_payload(session, candidate, include_applications=True, viewer=current_user)


def _candidate_payload(session: Session, candidate: User, include_applications: bool = False,
                       viewer: User | None = None) -> dict[str, Any]:
    stmt = (
        select(CandidateApplication)
        .where(CandidateApplication.candidate_user_id == candidate.id)
        .order_by(CandidateApplication.application_date.desc())
    )
    job_ids = scope.visible_job_ids(session, viewer) if viewer else None
    if job_ids is not None:  # a manager sees only applications to their department's jobs
        stmt = stmt.where(CandidateApplication.job_id.in_(job_ids or [-1]))
    applications = session.exec(stmt).all()
    payload = {
        "id": candidate.id,
        "username": candidate.username,
        "role": candidate.role,
        "target_role": candidate.target_role,
        "location": candidate.location,
        "experience": candidate.experience,
        "created_at": candidate.created_at.isoformat() if candidate.created_at else None,
        "application_count": len(applications),
    }
    if include_applications:
        payload["applications"] = [application_payload(session, application) for application in applications]
    return payload
