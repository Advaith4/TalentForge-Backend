"""Which hiring data a user may see.

HR and admins see everything. A manager sees a job, and its applications, candidates and interviews, when:
- the job is in the manager's department (the department_id on their employee profile),
- the job is in a department the manager heads (Department.head_user_id), or
- the manager is the job's hiring manager (JobPosting.hiring_manager_id).
A manager with none of these sees no hiring data; HR's list at GET /api/departments/unlinked shows who that is.

Out-of-scope records answer 404, the same as missing ones, so their existence isn't revealed.
"""
from __future__ import annotations

from dataclasses import dataclass

from fastapi import HTTPException
from sqlalchemy import or_
from sqlmodel import Session, select

from src.models import CandidateApplication, Department, Employee, InterviewSession, JobPosting, User


@dataclass(frozen=True)
class ManagerScope:
    user_id: int
    department_ids: frozenset[int]

    def allows(self, job: JobPosting) -> bool:
        return job.hiring_manager_id == self.user_id or job.department_id in self.department_ids


def manager_scope(session: Session, user: User) -> ManagerScope | None:
    """What limits a manager's hiring data; None for roles that see everything."""
    if user.role != "manager":
        return None
    own = session.exec(select(Employee.department_id).where(Employee.user_id == user.id)).first()
    headed = session.exec(select(Department.id).where(Department.head_user_id == user.id,
                                                      Department.is_active == True)).all()  # noqa: E712
    return ManagerScope(user.id, frozenset(d for d in [own, *headed] if d is not None))


def job_condition(session: Session, user: User):
    """A SQL condition on JobPosting limiting rows to what the user may see, or None for no limit."""
    limit = manager_scope(session, user)
    if limit is None:
        return None
    conditions = [JobPosting.hiring_manager_id == limit.user_id]
    if limit.department_ids:
        conditions.append(JobPosting.department_id.in_(sorted(limit.department_ids)))
    return or_(*conditions)


def visible_job_ids(session: Session, user: User) -> list[int] | None:
    """Ids of jobs the user may see, or None when every job is visible."""
    condition = job_condition(session, user)
    if condition is None:
        return None
    return list(session.exec(select(JobPosting.id).where(condition)).all())


def can_see_job(session: Session, user: User, job: JobPosting | None) -> bool:
    if job is None:
        return False
    limit = manager_scope(session, user)
    return limit is None or limit.allows(job)


def require_job(session: Session, user: User, job_id: int) -> JobPosting:
    job = session.get(JobPosting, job_id)
    if not can_see_job(session, user, job):
        raise HTTPException(status_code=404, detail="Job not found")
    return job


def can_see_application(session: Session, user: User, application: CandidateApplication | None) -> bool:
    if application is None:
        return False
    if user.role != "manager":
        return True
    return can_see_job(session, user, session.get(JobPosting, application.job_id))


def require_application(session: Session, user: User, application_id: int) -> CandidateApplication:
    application = session.get(CandidateApplication, application_id)
    if not can_see_application(session, user, application):
        raise HTTPException(status_code=404, detail="Application not found")
    return application


def visible_application_ids(session: Session, user: User) -> list[int] | None:
    job_ids = visible_job_ids(session, user)
    if job_ids is None:
        return None
    if not job_ids:
        return []
    return list(session.exec(select(CandidateApplication.id).where(CandidateApplication.job_id.in_(job_ids))).all())


def visible_candidate_ids(session: Session, user: User) -> list[int] | None:
    """Candidates who applied to a job the user may see, or None when every candidate is visible."""
    job_ids = visible_job_ids(session, user)
    if job_ids is None:
        return None
    if not job_ids:
        return []
    rows = session.exec(
        select(CandidateApplication.candidate_user_id).where(CandidateApplication.job_id.in_(job_ids))
    ).all()
    return sorted(set(rows))


def require_candidate(session: Session, user: User, candidate_id: int) -> None:
    visible = visible_candidate_ids(session, user)
    if visible is not None and candidate_id not in visible:
        raise HTTPException(status_code=404, detail="Candidate not found")


def can_see_interview(session: Session, user: User, interview: InterviewSession | None) -> bool:
    """Official interviews follow their application. Practice interviews (no application) are not for managers."""
    if interview is None:
        return False
    if user.role != "manager":
        return True
    if not interview.application_id:
        return False
    return can_see_application(session, user, session.get(CandidateApplication, interview.application_id))


def require_interview(session: Session, user: User, session_id: int) -> InterviewSession:
    interview = session.get(InterviewSession, session_id)
    if not can_see_interview(session, user, interview):
        raise HTTPException(status_code=404, detail="Interview not found")
    return interview
