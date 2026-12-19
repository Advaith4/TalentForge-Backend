from typing import Any

from sqlmodel import Session, select

from src.models import ApplicationAIAnalysis, InterviewSession, JobPosting


def application_details(
    session: Session,
    application_ids: list[int],
) -> tuple[dict[int, ApplicationAIAnalysis], dict[int, InterviewSession]]:
    if not application_ids:
        return {}, {}

    analyses = session.exec(
        select(ApplicationAIAnalysis).where(ApplicationAIAnalysis.application_id.in_(application_ids))
    ).all()
    interviews = session.exec(
        select(InterviewSession)
        .where(InterviewSession.application_id.in_(application_ids))
        .order_by(InterviewSession.created_at.desc())
    ).all()
    latest_interviews = {}
    for interview in interviews:
        latest_interviews.setdefault(interview.application_id, interview)
    return {analysis.application_id: analysis for analysis in analyses}, latest_interviews


def job_payload(job: JobPosting) -> dict[str, Any]:
    return {
        "id": job.id,
        "title": job.title,
        "description": job.description,
        "required_skills": job.required_skills,
        "department": job.department,
        "department_id": job.department_id,
        "hiring_manager_id": job.hiring_manager_id,
        "salary_range": job.salary_range,
        "experience_required": job.experience_required,
        "status": job.status or "OPEN",
        "is_public": job.is_public,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "created_by": job.created_by,
    }
