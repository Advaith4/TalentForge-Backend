from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlmodel import Session

from src.api.dependencies import ai_rate_limit, get_current_user
from src.database.connection import get_session
from src.models import InterviewSession, User
from src.services.interview_intelligence import commands, queries
from src.services.recruitment import scope
from src.shared.pagination import paginate_sequence

router = APIRouter()


class CompareReq(BaseModel):
    candidate_ids: list[int]


@router.get("/intelligence/leaderboard")
def intelligence_leaderboard(
    search: str | None = None,
    sort_by: str | None = None,
    sort_dir: str = "desc",
    page: int | None = Query(default=None, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role not in ("hr", "manager", "admin"):
        raise HTTPException(status_code=403, detail="HR/manager access required")
    rows = queries.intelligence_leaderboard(db, scope.visible_job_ids(db, current_user))
    if search and search.strip():
        q = search.strip().lower()
        rows = [
            r for r in rows
            if q in str(r.get("candidate_name", "")).lower()
            or q in str(r.get("job_title", "")).lower()
        ]
    if sort_by in ("resume_score", "interview_score", "credibility_score", "overall_score"):
        reverse = sort_dir.lower() != "asc"
        rows = sorted(rows, key=lambda r: float(r.get(sort_by) or 0), reverse=reverse)
    if page is not None:
        return paginate_sequence(rows, page, page_size)
    return rows


@router.get("/intelligence/report/{candidate_id}")
def intelligence_candidate_report(
    candidate_id: int,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role not in ("hr", "manager", "admin"):
        raise HTTPException(status_code=403, detail="HR/manager access required")
    scope.require_candidate(db, current_user, candidate_id)
    return queries.intelligence_candidate_report(candidate_id, db, scope.visible_job_ids(db, current_user))


@router.post("/intelligence/compare")
def intelligence_compare(
    req: CompareReq,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role not in ("hr", "manager", "admin"):
        raise HTTPException(status_code=403, detail="HR/manager access required")
    return queries.intelligence_compare(req.candidate_ids, db, scope.visible_job_ids(db, current_user))


@router.post("/intelligence/{session_id}/advance")
def intelligence_advance_candidate(
    session_id: int,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role not in ("hr", "admin"):
        raise HTTPException(status_code=403, detail="HR admin access required")
    return commands.intelligence_advance_candidate(session_id, db, current_user.id)


@router.post("/intelligence/{session_id}/reject")
def intelligence_reject_candidate(
    session_id: int,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role not in ("hr", "admin"):
        raise HTTPException(status_code=403, detail="HR admin access required")
    return commands.intelligence_reject_candidate(session_id, db, current_user.id)


@router.post("/intelligence/{session_id}/reanalyze", status_code=202, dependencies=[Depends(ai_rate_limit("analysis"))])
def intelligence_reanalyze(
    session_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    """Run the AI interview analysis again, for example after it failed. Runs in the background."""
    if current_user.role not in ("hr", "admin"):
        raise HTTPException(status_code=403, detail="HR admin access required")
    from src.services.hiring_intelligence import compile_hiring_intelligence
    from src.services.interview_status import INTERVIEW_STATUS_ANALYZING, INTERVIEW_STATUS_COMPLETED

    interview = db.get(InterviewSession, session_id)
    if interview is None:
        raise HTTPException(status_code=404, detail="Interview not found")
    if interview.status == INTERVIEW_STATUS_ANALYZING:
        return {"session_id": session_id, "status": INTERVIEW_STATUS_ANALYZING}
    if interview.status != INTERVIEW_STATUS_COMPLETED and interview.status != "analyzed":
        raise HTTPException(status_code=409, detail="Only completed interviews can be analysed")
    interview.status = INTERVIEW_STATUS_COMPLETED  # an analysed interview is re-run from scratch
    interview.competency_scores = None
    db.add(interview)
    db.commit()
    background_tasks.add_task(compile_hiring_intelligence, session_id, db.info["tenant_context"])
    return {"session_id": session_id, "status": INTERVIEW_STATUS_ANALYZING}


@router.get("/intelligence/top-candidates")
def intelligence_top_candidates(
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role not in ("hr", "manager", "admin"):
        raise HTTPException(status_code=403, detail="HR/manager access required")
    return queries.intelligence_top_candidates(db, scope.visible_job_ids(db, current_user))


@router.get("/intelligence/followup-questions/{session_id}")
def intelligence_followup_questions(
    session_id: int,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role not in ("hr", "manager", "admin"):
        raise HTTPException(status_code=403, detail="HR/manager access required")
    scope.require_interview(db, current_user, session_id)
    return queries.intelligence_followup_questions(session_id, db)
