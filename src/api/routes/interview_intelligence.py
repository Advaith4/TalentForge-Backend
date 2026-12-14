from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlmodel import Session

from src.api.dependencies import get_current_user
from src.database.connection import get_session
from src.models import User
from src.services.interview_intelligence import commands, queries

router = APIRouter()


class CompareReq(BaseModel):
    candidate_ids: list[int]


@router.get("/intelligence/leaderboard")
def intelligence_leaderboard(
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role not in ("hr", "manager", "admin"):
        raise HTTPException(status_code=403, detail="HR/manager access required")
    return queries.intelligence_leaderboard(db)


@router.get("/intelligence/report/{candidate_id}")
def intelligence_candidate_report(
    candidate_id: int,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role not in ("hr", "manager", "admin"):
        raise HTTPException(status_code=403, detail="HR/manager access required")
    return queries.intelligence_candidate_report(candidate_id, db)


@router.post("/intelligence/compare")
def intelligence_compare(
    req: CompareReq,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role not in ("hr", "manager", "admin"):
        raise HTTPException(status_code=403, detail="HR/manager access required")
    return queries.intelligence_compare(req.candidate_ids, db)


@router.post("/intelligence/{session_id}/advance")
def intelligence_advance_candidate(
    session_id: int,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role not in ("hr", "admin"):
        raise HTTPException(status_code=403, detail="HR admin access required")
    return commands.intelligence_advance_candidate(session_id, db)


@router.post("/intelligence/{session_id}/reject")
def intelligence_reject_candidate(
    session_id: int,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role not in ("hr", "admin"):
        raise HTTPException(status_code=403, detail="HR admin access required")
    return commands.intelligence_reject_candidate(session_id, db)


@router.get("/intelligence/top-candidates")
def intelligence_top_candidates(
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role not in ("hr", "manager", "admin"):
        raise HTTPException(status_code=403, detail="HR/manager access required")
    return queries.intelligence_top_candidates(db)


@router.get("/intelligence/followup-questions/{session_id}")
def intelligence_followup_questions(
    session_id: int,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    if current_user.role not in ("hr", "manager", "admin"):
        raise HTTPException(status_code=403, detail="HR/manager access required")
    return queries.intelligence_followup_questions(session_id, db)
