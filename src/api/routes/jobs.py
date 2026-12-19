import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from src.api.dependencies import require_roles
from src.services.dashboard.applications import job_payload
from src.services.recruitment import scope
from src.services.workforce import departments as dept_service
from src.database.connection import get_session
from src.models import CandidateApplication, JobPosting, User
from src.services.rag.sync_service import RAGSyncService
from src.shared.time import utc_now_naive

router = APIRouter(prefix="/api/jobs", tags=["jobs"])
logger = logging.getLogger(__name__)

JOB_STATUS_OPEN = "OPEN"
JOB_STATUS_CLOSED = "CLOSED"
JOB_STATUS_ARCHIVED = "ARCHIVED"
JOB_DELETE_BLOCKED_MESSAGE = "This job contains applicant history and cannot be deleted. Close or archive the job instead."


class JobCreateReq(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1, max_length=20000)
    required_skills: str = Field(default="", max_length=2000)
    # Give department_id. `department` (an existing department's exact name) is accepted for older clients.
    department_id: int | None = None
    department: str = Field(default="", max_length=120)
    hiring_manager_id: int | None = None
    salary_range: str = Field(default="", max_length=120)
    experience_required: str = Field(default="", max_length=120)
    is_public: bool = False


class JobUpdateReq(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, min_length=1, max_length=20000)
    required_skills: str | None = Field(default=None, max_length=2000)
    department_id: int | None = None
    department: str | None = Field(default=None, max_length=120)
    hiring_manager_id: int | None = None  # send null to remove the hiring manager
    salary_range: str | None = Field(default=None, max_length=120)
    experience_required: str | None = Field(default=None, max_length=120)
    is_public: bool | None = None


@router.get("")
def list_jobs(
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("candidate", "hr", "manager")),
):
    query = select(JobPosting)
    if current_user.role == "candidate":
        query = query.where(JobPosting.status != JOB_STATUS_ARCHIVED)
    condition = scope.job_condition(session, current_user)
    if condition is not None:  # a manager sees their own department's jobs
        query = query.where(condition)
    jobs = session.exec(query.order_by(JobPosting.created_at.desc())).all()
    return [_job_payload(job) for job in jobs]


@router.get("/{job_id}")
def get_job(
    job_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("candidate", "hr", "manager")),
):
    job = session.get(JobPosting, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if current_user.role == "candidate" and job.status == JOB_STATUS_ARCHIVED:
        raise HTTPException(status_code=404, detail="Job not found")
    return _job_payload(job)


@router.post("", status_code=201)
def create_job(
    req: JobCreateReq,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr")),
):
    dept = dept_service.resolve(session, req.department_id, req.department)
    job = JobPosting(
        title=req.title.strip(),
        description=req.description.strip(),
        required_skills=req.required_skills.strip(),
        department_id=dept.id,
        department=dept.name,
        hiring_manager_id=dept_service.check_hiring_manager(session, req.hiring_manager_id),
        salary_range=req.salary_range.strip(),
        experience_required=req.experience_required.strip(),
        status=JOB_STATUS_OPEN,
        created_by=current_user.id,
        is_public=req.is_public,
        created_at=utc_now_naive(),
    )
    session.add(job)
    session.commit()
    session.refresh(job)
    _sync_job_to_rag(job)
    return _job_payload(job)


@router.put("/{job_id}")
def update_job(
    job_id: int,
    req: JobUpdateReq,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr")),
):
    job = session.get(JobPosting, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    changes = req.model_dump(exclude_unset=True)
    department_id, department = changes.pop("department_id", None), changes.pop("department", None)
    if department_id is not None or department is not None:
        dept_service.assign(job, dept_service.resolve(session, department_id, department))
    if "hiring_manager_id" in changes:
        job.hiring_manager_id = dept_service.check_hiring_manager(session, changes.pop("hiring_manager_id"))
    for field, value in changes.items():
        if value is None:
            continue  # the text fields can't be cleared to null
        setattr(job, field, value.strip() if isinstance(value, str) else value)

    session.add(job)
    session.commit()
    session.refresh(job)
    _sync_job_to_rag(job)
    return _job_payload(job)


@router.delete("/{job_id}")
def delete_job(
    job_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager")),
):
    job = scope.require_job(session, current_user, job_id)
    application = session.exec(
        select(CandidateApplication).where(CandidateApplication.job_id == job_id)
    ).first()
    if application:
        raise HTTPException(status_code=409, detail=JOB_DELETE_BLOCKED_MESSAGE)
    session.delete(job)
    session.commit()
    _delete_job_from_rag(job_id)
    return {"success": True, "message": "Job deleted"}


@router.post("/{job_id}/close")
def close_job(
    job_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager")),
):
    job = scope.require_job(session, current_user, job_id)
    if job.status == JOB_STATUS_ARCHIVED:
        raise HTTPException(status_code=409, detail="Archived jobs cannot be reopened or closed.")
    job.status = JOB_STATUS_CLOSED
    session.add(job)
    session.commit()
    session.refresh(job)
    _sync_job_to_rag(job)
    return _job_payload(job)


@router.post("/{job_id}/archive")
def archive_job(
    job_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager")),
):
    job = scope.require_job(session, current_user, job_id)
    job.status = JOB_STATUS_ARCHIVED
    session.add(job)
    session.commit()
    session.refresh(job)
    _sync_job_to_rag(job)
    return _job_payload(job)


def _sync_job_to_rag(job: JobPosting) -> None:
    try:
        RAGSyncService().sync_job(job)
    except Exception as exc:  # noqa: BLE001
        logger.warning("RAG job sync failed job_id=%s error=%s", job.id, exc)


def _delete_job_from_rag(job_id: int) -> None:
    try:
        RAGSyncService().delete_job(job_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("RAG job delete sync failed job_id=%s error=%s", job_id, exc)


def _job_payload(job: JobPosting) -> dict[str, Any]:
    return job_payload(job)
