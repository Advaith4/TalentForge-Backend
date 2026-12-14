from sqlmodel import Session, select

from src.models import (
    CandidateApplication,
    InterviewIntelligenceReport,
    JobPosting,
    User,
)
from src.services.recruitment_ai import analysis_payload

from .applications import application_details, job_payload


def hr_projection(session: Session):
    """
    Single endpoint that returns jobs + applications + candidates together.
    Replaces 3 separate API calls with 5 optimised batch queries.
    """
    # ── 1. Jobs ───────────────────────────────────────────────────────────────
    jobs = session.exec(select(JobPosting).order_by(JobPosting.created_at.desc())).all()

    # ── 2. Applications ───────────────────────────────────────────────────────
    applications = session.exec(
        select(CandidateApplication).order_by(CandidateApplication.application_date.desc())
    ).all()

    # Batch-load application details, candidates and reports.
    cand_ids = list({a.candidate_user_id for a in applications if a.candidate_user_id})
    app_ids = [a.id for a in applications]

    jobs_by_id: dict[int, JobPosting] = {j.id: j for j in jobs}
    users_by_id: dict[int, User] = {}
    analyses_by_app, sessions_by_app = application_details(session, app_ids)
    reports_by_app: dict[int, InterviewIntelligenceReport] = {}

    if cand_ids:
        users_by_id = {
            user.id: user for user in session.exec(select(User).where(User.id.in_(cand_ids))).all()
        }
    if app_ids:
        for report in session.exec(
            select(InterviewIntelligenceReport).where(InterviewIntelligenceReport.application_id.in_(app_ids))
        ).all():
            reports_by_app[report.application_id] = report

    # ── 4. Candidates list ────────────────────────────────────────────────────
    all_candidates = session.exec(
        select(User).where(User.role == "candidate").order_by(User.created_at.desc())
    ).all()

    # ── Build payloads ────────────────────────────────────────────────────────
    apps_payload = []
    for app in applications:
        job = jobs_by_id.get(app.job_id)
        candidate = users_by_id.get(app.candidate_user_id)
        analysis = analyses_by_app.get(app.id)
        sess = sessions_by_app.get(app.id)
        report = reports_by_app.get(app.id)

        interview_analysis = None
        if sess:
            interview_analysis = {
                "status": sess.status,
                "avg_score": sess.avg_score,
                "completed_at": sess.updated_at.isoformat() if sess.updated_at and sess.status in ["completed", "analyzed"] else None,
                "competency_scores": sess.competency_scores,
                "job_fit_report": sess.job_fit_report,
                "ai_summary": report.executive_summary if report else None,
                "overall_score": report.overall_score if report else None,
                "recommendation": report.recommendation if report else None,
                "report_id": report.id if report else None,
            }

        apps_payload.append({
            "id": app.id,
            "candidate_user_id": app.candidate_user_id,
            "candidate_username": candidate.username if candidate else "",
            "job_id": app.job_id,
            "job_title": job.title if job else "",
            "department": job.department if job else "",
            "application_date": app.application_date.isoformat() if app.application_date else None,
            "status": app.status,
            "ai_analysis": analysis_payload(analysis) if analysis else None,
            "interview_analysis": interview_analysis,
        })

    jobs_payload = [job_payload(j) for j in jobs]

    candidates_payload = [
        {
            "id": u.id,
            "username": u.username,
            "role": u.role,
            "target_role": u.target_role,
            "location": u.location,
            "created_at": u.created_at.isoformat() if u.created_at else None,
        }
        for u in all_candidates
    ]

    return {
        "jobs": jobs_payload,
        "applications": apps_payload,
        "candidates": candidates_payload,
    }
