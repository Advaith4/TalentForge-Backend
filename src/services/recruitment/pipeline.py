"""Hiring pipeline: the one place that changes an application's stage.

Every change goes through `move_stage`, which checks the move, saves it, writes a stage event and an audit-log
entry, and tells the candidate about the moves they care about. It adds to the session but does not commit, so a
caller (such as hiring) can save the stage together with its own changes.
"""
import json

from fastapi import HTTPException
from sqlmodel import Session, select

from src.models import APPLICATION_STAGES, ApplicationStageEvent, AuditLog, CandidateApplication, HRNotification, InterviewSession
from src.services.interview_status import INTERVIEW_STATUS_ACTIVE, INTERVIEW_STATUS_CANCELLED
from src.shared.time import utc_now_naive

APPLIED, UNDER_REVIEW, SHORTLISTED, SELECTED, HIRED, REJECTED = APPLICATION_STAGES

# Moves a person may make on the board. Hired is reached only through hiring, which creates the employee record,
# and a hired application is final.
ALLOWED_MOVES: dict[str, frozenset[str]] = {
    APPLIED: frozenset({UNDER_REVIEW, SHORTLISTED, REJECTED}),
    UNDER_REVIEW: frozenset({APPLIED, SHORTLISTED, REJECTED}),
    SHORTLISTED: frozenset({UNDER_REVIEW, SELECTED, REJECTED}),
    SELECTED: frozenset({SHORTLISTED, REJECTED}),
    REJECTED: frozenset({UNDER_REVIEW}),
    HIRED: frozenset(),
}

# Sources other than a person dragging a card: they skip ALLOWED_MOVES but still can't leave Hired.
AUTOMATED_SOURCES = frozenset({"ai_review", "interview", "hire"})

# What the candidate is told. Rejection reasons are internal and never included.
CANDIDATE_MESSAGES = {
    SHORTLISTED: ("You've been shortlisted", "You've been shortlisted for {job}."),
    SELECTED: ("You've been selected", "Good news: you've been selected for {job}. HR will be in touch."),
    REJECTED: ("Application update", "Thank you for applying for {job}. We won't be moving forward this time."),
    HIRED: ("Welcome aboard", "You've been hired for {job}."),
}


def canonical_stage(value: str | None) -> str:
    """The stage's standard spelling, whatever its case. Raises 422 for an unknown stage."""
    wanted = (value or "").strip().lower()
    for stage in APPLICATION_STAGES:
        if stage.lower() == wanted:
            return stage
    raise HTTPException(status_code=422, detail=f"Unknown stage '{value}'. Use one of: {', '.join(APPLICATION_STAGES)}.")


def move_stage(
    session: Session,
    application: CandidateApplication,
    to_stage: str,
    *,
    actor_user_id: int | None,
    source: str = "manual",
    reason: str = "",
    expected_version: int | None = None,
    job_title: str | None = None,
) -> bool:
    """Move `application` to `to_stage`. Returns False when it is already there (nothing recorded).

    Raises 409 when the application changed since `expected_version` was read or is already hired, and 422 when
    a manual move isn't allowed or a rejection has no reason.
    """
    target = canonical_stage(to_stage)
    if application.withdrawn_at is not None:
        raise HTTPException(status_code=409, detail="This application has been withdrawn.")
    current = canonical_stage(application.status) if application.status else APPLIED
    if expected_version is not None and expected_version != application.version:
        raise HTTPException(status_code=409, detail="This application was changed by someone else. Reload and try again.")
    if target == current:
        return False
    if current == HIRED:
        raise HTTPException(status_code=409, detail="This candidate has already been hired.")
    if source not in AUTOMATED_SOURCES:
        if target == HIRED:
            raise HTTPException(status_code=422, detail="Use the hire form to hire a candidate.")
        if target not in ALLOWED_MOVES[current]:
            raise HTTPException(status_code=422, detail=f"A candidate can't move from {current} to {target}.")
        if target == REJECTED and not reason.strip():
            raise HTTPException(status_code=422, detail="Give a reason for the rejection.")

    now = utc_now_naive()
    application.status = target
    application.stage_changed_at = now
    application.version = (application.version or 1) + 1
    session.add(application)
    session.add(ApplicationStageEvent(
        application_id=application.id, from_stage=current, to_stage=target, actor_user_id=actor_user_id,
        source=source, reason=reason.strip()[:1000], created_at=now,
    ))
    session.add(AuditLog(
        user_id=actor_user_id, action="APPLICATION_STAGE_CHANGED", resource_type="application",
        resource_id=application.id,
        details=json.dumps({"from": current, "to": target, "source": source}),
    ))
    if target in CANDIDATE_MESSAGES:
        title, message = CANDIDATE_MESSAGES[target]
        session.add(HRNotification(
            user_id=application.candidate_user_id, title=title,
            message=message.format(job=job_title or "the role"),
            event_type="application_stage", related_id=application.id,
        ))
    return True


def record_application(session: Session, application: CandidateApplication, *, actor_user_id: int | None) -> None:
    """Record the first stage of a new application. Call after the application has an id."""
    application.stage_changed_at = application.stage_changed_at or application.application_date or utc_now_naive()
    session.add(application)
    session.add(ApplicationStageEvent(
        application_id=application.id, from_stage=None, to_stage=canonical_stage(application.status),
        actor_user_id=actor_user_id, source="application", created_at=application.stage_changed_at,
    ))


def withdraw_application(session: Session, application_id: int, actor_user_id: int) -> None:
    application = session.exec(select(CandidateApplication).where(
        CandidateApplication.id == application_id,
        CandidateApplication.candidate_user_id == actor_user_id,
    ).with_for_update()).one_or_none()
    if application is None:
        raise HTTPException(status_code=404, detail="Application not found.")
    if application.withdrawn_at is not None:
        return
    if application.status == HIRED:
        raise HTTPException(status_code=409, detail="A completed hire cannot be withdrawn.")
    application.withdrawn_at = utc_now_naive()
    application.version += 1
    session.add(application)
    for interview in session.exec(select(InterviewSession).where(
        InterviewSession.application_id == application_id,
        InterviewSession.status == INTERVIEW_STATUS_ACTIVE,
    )):
        interview.status = INTERVIEW_STATUS_CANCELLED
        interview.cancellation_reason = "Application withdrawn"
        interview.updated_at = application.withdrawn_at
        session.add(interview)
    session.add(AuditLog(
        user_id=actor_user_id, action="APPLICATION_WITHDRAWN", resource_type="application",
        resource_id=application_id,
    ))
