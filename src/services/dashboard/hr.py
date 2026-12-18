import json

from sqlmodel import Session, select

from src.database.parallel import read_in_parallel

from src.models import (
    ApplicationAIAnalysis,
    CandidateApplication,
    InterviewSession,
    InterviewIntelligenceReport,
    JobPosting,
    User,
)
from src.services.recruitment_ai import analysis_payload

from .applications import job_payload


def hr_projection(session: Session, job_condition=None):
    """
    Single endpoint that returns jobs + applications + candidates together.
    Replaces 3 separate API calls with 5 optimised batch queries.

    ``job_condition`` limits everything to jobs matching it (a manager sees their own department's jobs only);
    candidates are then only those who applied to those jobs.
    """
    # Related rows are selected through subqueries rather than lists of ids, so no read waits for another and
    # all of them run at the same time (see read_in_parallel).
    job_ids = select(JobPosting.id) if job_condition is None else select(JobPosting.id).where(job_condition)
    application_ids = select(CandidateApplication.id).where(CandidateApplication.job_id.in_(job_ids))
    applicant_ids = select(CandidateApplication.candidate_user_id).where(CandidateApplication.job_id.in_(job_ids))
    rows = read_in_parallel(
        session,
        jobs=lambda s: s.exec(
            select(JobPosting).where(JobPosting.id.in_(job_ids)).order_by(JobPosting.created_at.desc())
        ).all(),
        applications=lambda s: s.exec(
            select(CandidateApplication).where(CandidateApplication.id.in_(application_ids))
            .order_by(CandidateApplication.application_date.desc())
        ).all(),
        applicants=lambda s: s.exec(select(User).where(User.id.in_(applicant_ids))).all(),
        analyses=lambda s: s.exec(
            select(ApplicationAIAnalysis).where(ApplicationAIAnalysis.application_id.in_(application_ids))
        ).all(),
        interviews=lambda s: s.exec(
            select(InterviewSession)
            .where(InterviewSession.application_id.in_(application_ids))
            .order_by(InterviewSession.created_at.desc())
        ).all(),
        reports=lambda s: s.exec(
            select(InterviewIntelligenceReport).where(InterviewIntelligenceReport.application_id.in_(application_ids))
        ).all(),
        candidates=lambda s: s.exec(
            select(User).where(User.role == "candidate",
                               *([] if job_condition is None else [User.id.in_(applicant_ids)]))
            .order_by(User.created_at.desc())
        ).all(),
    )
    jobs = rows["jobs"]
    applications = rows["applications"]
    all_candidates = rows["candidates"]

    jobs_by_id: dict[int, JobPosting] = {j.id: j for j in jobs}
    users_by_id: dict[int, User] = {user.id: user for user in rows["applicants"]}
    analyses_by_app = {analysis.application_id: analysis for analysis in rows["analyses"]}
    sessions_by_app: dict[int, InterviewSession] = {}
    for interview in rows["interviews"]:  # newest first, so the first one seen is the latest
        sessions_by_app.setdefault(interview.application_id, interview)
    reports_by_app: dict[int, InterviewIntelligenceReport] = {
        report.application_id: report for report in rows["reports"]
    }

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
            job_fit = _json_object(sess.job_fit_report)
            interview_analysis = {
                "session_id": sess.id,
                "status": sess.status,
                "avg_score": sess.avg_score,
                "completed_at": sess.updated_at.isoformat() if sess.updated_at and sess.status in ["completed", "analyzed"] else None,
                "competency_scores": _json_object(sess.competency_scores),
                "job_fit_report": job_fit if "jobFit" in job_fit else None,
                # "failed" when the AI report could not be produced; HR can re-run it.
                "analysis_status": job_fit.get("analysis_status") or ("analyzed" if sess.status == "analyzed" else None),
                "analysis_error": job_fit.get("analysis_error"),
                "report_source": report.source if report else None,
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
            "version": app.version,
            "stage_changed_at": app.stage_changed_at.isoformat() if app.stage_changed_at else None,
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


def _json_object(raw) -> dict:
    """Stored JSON text to a dict; anything unreadable becomes an empty dict."""
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}
