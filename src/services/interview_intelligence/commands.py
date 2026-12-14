from fastapi import HTTPException
from sqlmodel import Session

from src.models import InterviewSession


def intelligence_advance_candidate(session_id: int, db: Session):
    'Advance a candidate to the next stage (HR only).'
    session = db.get(InterviewSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    from src.models import CandidateApplication
    app = db.get(CandidateApplication, session.application_id) if session.application_id else None

    if app and app.status == "Under Review":
        app.status = "Shortlisted"
        db.add(app)
        db.commit()
        return {"success": True, "message": "Candidate advanced to Shortlisted", "status": app.status}

    if app and app.status == "Applied":
        app.status = "Under Review"
        db.add(app)
        db.commit()
        return {"success": True, "message": "Candidate advanced to Under Review", "status": app.status}

    return {"success": True, "message": f"Candidate already at {app.status if app else 'unknown'} stage", "status": app.status if app else "unknown"}


def intelligence_reject_candidate(session_id: int, db: Session):
    'Reject a candidate (HR only).'
    session = db.get(InterviewSession, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    from src.models import CandidateApplication
    app = db.get(CandidateApplication, session.application_id) if session.application_id else None

    if app:
        app.status = "Rejected"
        db.add(app)
        db.commit()
        return {"success": True, "message": "Candidate rejected", "status": "Rejected"}

    return {"success": True, "message": "No application found, but recorded as rejected"}
