from fastapi import HTTPException
from sqlmodel import Session

from src.models import InterviewSession, JobPosting
from src.services.recruitment.pipeline import REJECTED, SHORTLISTED, UNDER_REVIEW, move_stage


def _job_title(db: Session, app) -> str | None:
    job = db.get(JobPosting, app.job_id)
    return job.title if job else None


def intelligence_advance_candidate(session_id: int, db: Session, actor_user_id: int | None = None):
    'Advance a candidate to the next stage (HR only).'
    session = db.get(InterviewSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    from src.models import CandidateApplication
    app = db.get(CandidateApplication, session.application_id) if session.application_id else None

    if app and app.status == UNDER_REVIEW:
        move_stage(db, app, SHORTLISTED, actor_user_id=actor_user_id, source="interview", job_title=_job_title(db, app))
        db.commit()
        return {"success": True, "message": "Candidate advanced to Shortlisted", "status": app.status}

    if app and app.status == "Applied":
        move_stage(db, app, UNDER_REVIEW, actor_user_id=actor_user_id, source="interview")
        db.commit()
        return {"success": True, "message": "Candidate advanced to Under Review", "status": app.status}

    return {"success": True, "message": f"Candidate already at {app.status if app else 'unknown'} stage", "status": app.status if app else "unknown"}


def intelligence_reject_candidate(session_id: int, db: Session, actor_user_id: int | None = None):
    'Reject a candidate (HR only).'
    session = db.get(InterviewSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    from src.models import CandidateApplication
    app = db.get(CandidateApplication, session.application_id) if session.application_id else None

    if app:
        move_stage(db, app, REJECTED, actor_user_id=actor_user_id, source="interview",
                   reason="Rejected after interview review", job_title=_job_title(db, app))
        db.commit()
        return {"success": True, "message": "Candidate rejected", "status": "Rejected"}

    return {"success": True, "message": "No application found, but recorded as rejected"}
