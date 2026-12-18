"""Read side of the hiring pipeline: the board and an application's stage history."""
from fastapi import HTTPException
from sqlalchemy import func
from sqlmodel import Session, select

from src.database.parallel import read_in_parallel
from src.models import (
    APPLICATION_STAGES,
    ApplicationAIAnalysis,
    ApplicationStageEvent,
    CandidateApplication,
    CandidateProfile,
    JobPosting,
    User,
)
from src.shared.time import utc_now_naive

from .pipeline import ALLOWED_MOVES, canonical_stage

BOARD_SORTS = ("recent", "fit")


def pipeline_board(session: Session, *, job_id: int | None = None, query: str = "", sort: str = "recent",
                   limit: int = 50, offset: int = 0, stage: str | None = None, job_condition=None) -> dict:
    """Every stage with its count and `limit` cards from `offset`, filtered by job and by a name or job-title search.

    With `stage`, only that column gets cards (to page through it); counts still cover every stage.

    Three reads, run at the same time: counts, cards (ranked per stage in the database) and the jobs to filter by.
    """
    if sort not in BOARD_SORTS:
        raise HTTPException(status_code=422, detail=f"Sort by one of: {', '.join(BOARD_SORTS)}.")
    column = canonical_stage(stage) if stage else None

    filters = [] if job_condition is None else [job_condition]  # a manager: their department's jobs only
    if job_id is not None:
        filters.append(CandidateApplication.job_id == job_id)
    if query.strip():
        term = query.strip()
        filters.append(User.username.icontains(term, autoescape=True)
                       | CandidateProfile.full_name.icontains(term, autoescape=True)
                       | JobPosting.title.icontains(term, autoescape=True))
    order = (
        [ApplicationAIAnalysis.fit_score.desc().nulls_last()] if sort == "fit"
        else [func.coalesce(CandidateApplication.stage_changed_at, CandidateApplication.application_date).desc()]
    ) + [CandidateApplication.id.desc()]

    def joined(statement):
        return (statement.join(User, User.id == CandidateApplication.candidate_user_id)
                .outerjoin(CandidateProfile, CandidateProfile.user_id == CandidateApplication.candidate_user_id)
                .outerjoin(JobPosting, JobPosting.id == CandidateApplication.job_id)
                .outerjoin(ApplicationAIAnalysis, ApplicationAIAnalysis.application_id == CandidateApplication.id))

    ranked = joined(
        select(CandidateApplication.id.label("id"), CandidateApplication.status.label("status"),
               func.row_number().over(partition_by=CandidateApplication.status, order_by=order).label("rank"))
        .select_from(CandidateApplication)
    ).where(*filters).subquery()

    rows = read_in_parallel(
        session,
        counts=lambda s: dict(s.exec(select(ranked.c.status, func.count()).group_by(ranked.c.status)).all()),
        cards=lambda s: s.exec(joined(
            select(CandidateApplication, User.username, CandidateProfile.full_name, JobPosting.title,
                   JobPosting.department, ApplicationAIAnalysis.fit_score, ApplicationAIAnalysis.recommendation)
            .select_from(CandidateApplication)
            .join(ranked, ranked.c.id == CandidateApplication.id)
        ).where(ranked.c.rank > offset, ranked.c.rank <= offset + limit,
                *([ranked.c.status == column] if column else [])).order_by(ranked.c.rank)).all(),
        jobs=lambda s: s.exec(
            select(JobPosting.id, JobPosting.title)
            .where(JobPosting.id.in_(select(CandidateApplication.job_id)),
                   *([] if job_condition is None else [job_condition]))
            .order_by(JobPosting.title, JobPosting.id)
        ).all(),
    )

    now = utc_now_naive()
    cards_by_stage: dict[str, list[dict]] = {stage: [] for stage in APPLICATION_STAGES}
    for application, username, full_name, job_title, department, fit_score, recommendation in rows["cards"]:
        since = application.stage_changed_at or application.application_date
        cards_by_stage.setdefault(application.status, []).append({
            "id": application.id,
            "version": application.version,
            "candidate_user_id": application.candidate_user_id,
            "candidate_name": full_name or username,
            "candidate_username": username,
            "job_id": application.job_id,
            "job_title": job_title or "",
            "department": department or "",
            "application_date": application.application_date.isoformat() if application.application_date else None,
            "stage_changed_at": since.isoformat() if since else None,
            "days_in_stage": max((now - since).days, 0) if since else None,
            "fit_score": fit_score,
            "recommendation": recommendation,
        })

    counts = rows["counts"]
    stages = [{
        "stage": stage,
        "count": counts.get(stage, 0),
        "cards": cards_by_stage[stage],
        "has_more": counts.get(stage, 0) > offset + len(cards_by_stage[stage]),
    } for stage in APPLICATION_STAGES]
    return {
        "stages": stages,
        "total": sum(counts.values()),
        "limit": limit,
        "offset": offset,
        "stage": column,
        "sort": sort,
        "jobs": [{"id": job_id_, "title": title} for job_id_, title in rows["jobs"]],
        # The board's drag-and-drop rules, so the frontend doesn't keep its own copy. Hired is reached by hiring.
        "moves": {stage: [to for to in APPLICATION_STAGES if to in ALLOWED_MOVES[stage]] for stage in APPLICATION_STAGES},
    }


def stage_history(session: Session, application_id: int) -> list[dict]:
    """An application's stage changes, newest first, with who made each one."""
    if not session.get(CandidateApplication, application_id):
        raise HTTPException(status_code=404, detail="Application not found")
    events = session.exec(
        select(ApplicationStageEvent, User.username)
        .outerjoin(User, User.id == ApplicationStageEvent.actor_user_id)
        .where(ApplicationStageEvent.application_id == application_id)
        .order_by(ApplicationStageEvent.created_at.desc(), ApplicationStageEvent.id.desc())
    ).all()
    return [{
        "id": event.id,
        "from_stage": event.from_stage,
        "to_stage": event.to_stage,
        "source": event.source,
        "reason": event.reason,
        "actor_user_id": event.actor_user_id,
        "actor_username": username,
        "created_at": event.created_at.isoformat(),
    } for event, username in events]
