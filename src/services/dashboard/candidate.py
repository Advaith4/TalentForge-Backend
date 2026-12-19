from sqlmodel import Session, select

from src.models import CandidateApplication, JobPosting, Resume
from src.services.interview_status import (
    INTERVIEW_STATUS_ACTIVE,
    INTERVIEW_STATUS_ANALYZED,
    INTERVIEW_STATUS_ANALYZING,
    INTERVIEW_STATUS_COMPLETED,
)
from src.services.recruitment_ai import analysis_payload

from .applications import application_details, job_payload


def candidate_projection(session: Session, user_id: int):
    """
    Single endpoint returning jobs + my applications + resume status.
    Replaces 3 separate API calls (listJobs, getMyApplications, getMyResume).
    """
    # ── 1. Candidate-visible jobs; archived jobs are hidden ──────────────────
    jobs = session.exec(
        select(JobPosting)
        .where(JobPosting.status != "ARCHIVED")
        .order_by(JobPosting.created_at.desc())
    ).all()

    # ── 2. This candidate's applications ─────────────────────────────────────
    my_apps = session.exec(
        select(CandidateApplication)
        .where(CandidateApplication.candidate_user_id == user_id)
        .order_by(CandidateApplication.application_date.desc())
    ).all()

    # ── 3. Batch-fetch jobs + analyses for my applications (no N+1) ───────────
    app_ids = [a.id for a in my_apps]

    jobs_by_id: dict[int, JobPosting] = {j.id: j for j in jobs}
    analyses_by_app, sessions_by_app = application_details(session, app_ids)

    # ── 4. Resume status ──────────────────────────────────────────────────────
    resume = session.exec(
        select(Resume).where(Resume.user_id == user_id)
    ).first()

    # ── Build payloads ────────────────────────────────────────────────────────
    apps_payload = []
    for app in my_apps:
        job = jobs_by_id.get(app.job_id)
        analysis = analyses_by_app.get(app.id)
        sess = sessions_by_app.get(app.id)

        apps_payload.append({
            "id": app.id,
            "job_id": app.job_id,
            "job_title": job.title if job else "",
            "department": job.department if job else "",
            "application_date": app.application_date.isoformat() if app.application_date else None,
            "status": "Withdrawn" if app.withdrawn_at else app.status,
            "ai_analysis": analysis_payload(analysis) if analysis else None,
            "interview_status": sess.status if sess else None,
            "interview_session_id": sess.id if sess else None,
            "can_start_interview": app.withdrawn_at is None and sess is None,
            "can_resume_interview": app.withdrawn_at is None and sess is not None and sess.status == INTERVIEW_STATUS_ACTIVE,
            "interview_completed": sess is not None and sess.status in {INTERVIEW_STATUS_COMPLETED, INTERVIEW_STATUS_ANALYZED},
            "interview_analyzing": sess is not None and sess.status == INTERVIEW_STATUS_ANALYZING,
            "interview_score": sess.avg_score if sess else None,
        })

    return {
        "jobs": [job_payload(j) for j in jobs],
        "applications": apps_payload,
        "has_resume": resume is not None,
        "resume": {
            "id": resume.id,
            "raw_text": resume.raw_text[:500] if resume else "",
            "updated_at": resume.updated_at.isoformat() if resume and resume.updated_at else None,
        } if resume else None,
    }
