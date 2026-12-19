import logging
from typing import Any
from uuid import UUID

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
)
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from src.api.dependencies import get_tenant_context, require_roles
from src.core.tenancy import TenantContext, tenant_switching_enabled
from src.database.connection import get_session, tenant_session
from src.shared.pagination import build_paginated_response, paginate_query, paginate_sequence
from src.models import (
    ApplicationAIAnalysis,
    AuditLog,
    CandidateApplication,
    HumanEvaluation,
    InterviewSession,
    JobPosting,
    Tenant,
    User,
)
from src.services.interview_status import SUCCESSFUL_INTERVIEW_STATUSES
from src.services.recruitment import scope
from src.services.recruitment.hire import hire_candidate
from src.services.recruitment.pipeline import REJECTED, SHORTLISTED, HIRED, move_stage, record_application, withdraw_application
from src.services.recruitment.queries import stage_history
from src.services.recruitment.schemas import HireApplicationReq, StageChangeReq
from src.services.recruitment_ai import (
    analysis_payload,
    analyze_application,
    application_payload,
    rank_applications_for_job,
)
from src.services.resume_upload import extract_resume_text
from src.shared.time import utc_now_naive
from utils.resume_parser import extract_text_from_pdf

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/applications", tags=["applications"])

@router.post("/apply", status_code=201)
async def apply_to_job(
    job_id: int = Form(...),
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("candidate")),
):
    return await _apply_to_job(job_id, file, background_tasks, session, current_user)


@router.post("/careers/{slug}/apply", status_code=201)
async def apply_to_public_job(
    slug: str,
    background_tasks: BackgroundTasks,
    job_public_id: UUID = Form(...),
    file: UploadFile = File(...),
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("candidate")),
):
    if not tenant_switching_enabled() or current_user.role != "candidate":
        raise HTTPException(status_code=404, detail="Job not found")
    tenant = session.exec(select(Tenant).where(Tenant.slug == slug, Tenant.status == "active")).one_or_none()
    if tenant is None:
        raise HTTPException(status_code=404, detail="Job not found")
    context = TenantContext(tenant.id, tenant.public_id, current_user, "candidate")
    with tenant_session(context) as target:
        job_id = target.exec(select(JobPosting.id).where(
            JobPosting.public_id == str(job_public_id), JobPosting.is_public,
        )).one_or_none()
        if job_id is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return await _apply_to_job(job_id, file, background_tasks, target, current_user, public_only=True)


async def _apply_to_job(job_id, file, background_tasks, session, current_user, *, public_only=False):
    job = session.get(JobPosting, job_id)
    if not job or (public_only and not job.is_public):
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != "OPEN":
        detail = (
            "Applications for this position are closed."
            if job.status == "CLOSED"
            else "This job is no longer accepting applications."
        )
        raise HTTPException(status_code=409, detail=detail)

    existing = session.exec(
        select(CandidateApplication)
        .where(CandidateApplication.candidate_user_id == current_user.id)
        .where(CandidateApplication.job_id == job_id)
    ).first()
    if existing:
        raise HTTPException(
            status_code=409,
            detail="You have already submitted an application for this job opening."
        )

    resume_text = await extract_resume_text(file, extract_text_from_pdf)
    application = CandidateApplication(
        candidate_user_id=current_user.id,
        job_id=job.id,
        resume_text=resume_text,
        application_date=utc_now_naive(),
        status="Applied",
    )
    session.add(application)
    session.flush()
    record_application(session, application, actor_user_id=current_user.id)
    session.commit()
    session.refresh(application)

    # Run AI analysis in the background — don't make the candidate wait for the LLM
    app_id = application.id
    background_tasks.add_task(_run_analysis_background, app_id, session.info["tenant_context"])

    return {
        "success": True,
        "message": "Application submitted. AI analysis is running in the background.",
        "application": application_payload(session, application),
        "ai_analysis": None,
    }


def _run_analysis_background(application_id: int, context: TenantContext) -> None:
    """Background task — runs AI analysis after the HTTP response is already sent."""
    with tenant_session(context) as bg_session:
        try:
            analyze_application(bg_session, application_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Background analysis failed for application %s: %s", application_id, exc)


@router.get("/me")
def my_applications(
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("candidate")),
    context: TenantContext = Depends(get_tenant_context),
):
    if tenant_switching_enabled():
        table = CandidateApplication.__table__
        rows = session.connection().execute(
            select(table.c.tenant_id).where(table.c.candidate_user_id == current_user.id).distinct()
        ).scalars()
        tenants = session.exec(select(Tenant).where(Tenant.id.in_({*rows, context.tenant_id}))).all()
        history = []
        for tenant in tenants:
            with tenant_session(TenantContext(tenant.id, tenant.public_id, current_user, "candidate")) as target:
                items = _candidate_history(target, current_user.id)
                for item in items:
                    item["tenant"] = {"slug": tenant.slug, "name": tenant.name}
                history.extend(items)
        return sorted(history, key=lambda item: item["application_date"], reverse=True)
    return _candidate_history(session, current_user.id)


def _candidate_history(session: Session, user_id: int):
    applications = session.exec(
        select(CandidateApplication)
        .where(CandidateApplication.candidate_user_id == user_id)
        .order_by(CandidateApplication.application_date.desc())
    ).all()
    return _bulk_application_payloads(session, applications, include_resume=False)


@router.get("")
def list_applications(
    status: str | None = None,
    page: int | None = Query(default=None, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager")),
):
    stmt = select(CandidateApplication).order_by(
        CandidateApplication.application_date.desc(),
        CandidateApplication.id.desc(),
    )
    job_ids = scope.visible_job_ids(session, current_user)
    if job_ids is not None:
        stmt = stmt.where(CandidateApplication.job_id.in_(job_ids or [-1]))
    if status and status.lower() != "all":
        stmt = stmt.where(CandidateApplication.status == status)
    if page is not None:
        applications, total = paginate_query(session, stmt, page, page_size)
        return build_paginated_response(
            _bulk_application_payloads(session, applications),
            total,
            page,
            page_size,
        )
    applications = session.exec(stmt).all()
    return _bulk_application_payloads(session, applications)


@router.post("/{application_id}/withdraw", status_code=204)
def withdraw(
    application_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("candidate")),
):
    if tenant_switching_enabled():
        table = CandidateApplication.__table__
        tenant_id = session.connection().execute(select(table.c.tenant_id).where(
            table.c.id == application_id, table.c.candidate_user_id == current_user.id,
        )).scalar_one_or_none()
        tenant = session.get(Tenant, tenant_id) if tenant_id is not None else None
        if tenant is None:
            raise HTTPException(status_code=404, detail="Application not found")
        with tenant_session(TenantContext(tenant.id, tenant.public_id, current_user, "candidate")) as target:
            withdraw_application(target, application_id, current_user.id)
            target.commit()
        return
    withdraw_application(session, application_id, current_user.id)
    session.commit()


@router.post("/{application_id}/analyze")
def reanalyze_application(
    application_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager")),
):
    application = scope.require_application(session, current_user, application_id)
    analyze_application(session, application_id, force=True)
    return {"success": True, "application": application_payload(session, application)}


@router.post("/{application_id}/stage")
def change_application_stage(
    application_id: int,
    body: StageChangeReq,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr")),
):
    """Move an application to another pipeline stage, as dragging its card on the board does."""
    application = session.get(CandidateApplication, application_id)
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")
    job = session.get(JobPosting, application.job_id)
    move_stage(session, application, body.to_stage, actor_user_id=current_user.id, reason=body.reason,
               expected_version=body.version, job_title=job.title if job else None)
    session.commit()
    session.refresh(application)
    return {
        "id": application.id,
        "status": application.status,
        "version": application.version,
        "stage_changed_at": application.stage_changed_at.isoformat() if application.stage_changed_at else None,
    }


@router.get("/{application_id}/stage-history")
def get_stage_history(
    application_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager")),
):
    """Stage changes, newest first. Includes internal rejection reasons, so it is staff only."""
    scope.require_application(session, current_user, application_id)
    return stage_history(session, application_id)


@router.post("/{application_id}/hire", status_code=201)
def hire_application(
    application_id: int,
    req: HireApplicationReq,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr")),
):
    return hire_candidate(application_id, req, session, current_user.id)


@router.get("/rankings/{job_id}")
def get_job_rankings(
    job_id: int,
    page: int | None = Query(default=None, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager")),
):
    job = scope.require_job(session, current_user, job_id)
    rankings = rank_applications_for_job(session, job_id)
    if page is not None:
        paged = paginate_sequence(rankings, page, page_size)
        return {"job": {"id": job.id, "title": job.title}, "rankings": paged["items"], **paged}
    return {"job": {"id": job.id, "title": job.title}, "rankings": rankings}


@router.get("/{application_id}/credibility")
def get_application_credibility(
    application_id: int,
    force: bool = False,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "admin")),
):
    """Get credibility analysis for a candidate (by application)."""
    application = session.get(CandidateApplication, application_id)
    if not application:
        raise HTTPException(status_code=404, detail="Application not found")

    from src.services.interview_consistency import (
        analyze_credibility,
        credibility_payload,
    )

    interview_session = session.exec(
        select(InterviewSession).where(
            InterviewSession.user_id == application.candidate_user_id,
            InterviewSession.status.in_(list(SUCCESSFUL_INTERVIEW_STATUSES)),
        ).order_by(InterviewSession.created_at.desc())
    ).first()
    if not interview_session:
        return {
            "credibility_score": None,
            "supported_claims": [],
            "weak_claims": [],
            "missing_evidence": [],
            "followup_topics": [],
            "resume_score": None,
            "interview_avg_score": None,
            "recommendation": "No Interview Data",
            "status": "no_interview_data",
        }

    try:
        report = analyze_credibility(session, interview_session.id, force=force)
        return credibility_payload(report)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


def _bulk_application_payloads(
    session: Session,
    applications: list[CandidateApplication],
    include_resume: bool = True,
) -> list[dict[str, Any]]:
    """
    Build application payloads with batch DB lookups — no N+1 queries.
    Fetches all Jobs, Users, and AI Analyses in 3 queries regardless of list size.
    """
    if not applications:
        return []

    job_ids = list({a.job_id for a in applications if a.job_id})
    user_ids = list({a.candidate_user_id for a in applications if a.candidate_user_id})
    app_ids = [a.id for a in applications]

    jobs_by_id: dict[int, JobPosting] = {}
    users_by_id: dict[int, User] = {}
    analyses_by_app_id: dict[int, ApplicationAIAnalysis] = {}
    interviews_by_app_id: dict[int, InterviewSession] = {}

    if job_ids:
        for j in session.exec(select(JobPosting).where(JobPosting.id.in_(job_ids))).all():
            jobs_by_id[j.id] = j
    if user_ids:
        for u in session.exec(select(User).where(User.id.in_(user_ids))).all():
            users_by_id[u.id] = u
    if app_ids:
        for an in session.exec(
            select(ApplicationAIAnalysis).where(ApplicationAIAnalysis.application_id.in_(app_ids))
        ).all():
            analyses_by_app_id[an.application_id] = an
        for s in session.exec(
            select(InterviewSession)
            .where(InterviewSession.application_id.in_(app_ids))
            .order_by(InterviewSession.created_at.desc())
        ).all():
            if s.application_id not in interviews_by_app_id:
                interviews_by_app_id[s.application_id] = s

    result = []
    for app in applications:
        job = jobs_by_id.get(app.job_id)
        candidate = users_by_id.get(app.candidate_user_id)
        analysis = analyses_by_app_id.get(app.id)
        interview = interviews_by_app_id.get(app.id)
        payload = {
            "id": app.id,
            "candidate_user_id": app.candidate_user_id,
            "candidate_username": candidate.username if candidate else "",
            "job_id": app.job_id,
            "job_title": job.title if job else "",
            "department": job.department if job else "",
            "application_date": app.application_date.isoformat() if app.application_date else None,
            "status": "Withdrawn" if app.withdrawn_at else app.status,
            "withdrawn_at": app.withdrawn_at.isoformat() if app.withdrawn_at else None,
            "ai_analysis": analysis_payload(analysis) if analysis else None,
            "interview_status": interview.status if interview else "pending",
            "interview_score": interview.avg_score if interview else None,
            "interview_session_id": interview.id if interview else None,
            "interview_token": interview.session_token if interview else None,
        }
        if include_resume and app.withdrawn_at is None:
            payload["resume_text"] = app.resume_text
        result.append(payload)
    return result


class HITLDecisionReq(BaseModel):
    decision: str = Field(description="approve | reject | modify")
    new_score: int | None = Field(default=None, ge=0, le=100)
    notes: str = Field(default="", max_length=1000)


@router.post("/{application_id}/hitl-decision")
def submit_hitl_decision(
    application_id: int,
    body: HITLDecisionReq,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager", "admin")),
):
    """
    Human-in-the-Loop decision point: HR reviews, approves, rejects, or modifies AI assessment.
    """
    application = scope.require_application(session, current_user, application_id)

    analysis = session.exec(
        select(ApplicationAIAnalysis).where(ApplicationAIAnalysis.application_id == application_id)
    ).first()
    if not analysis:
        raise HTTPException(status_code=400, detail="AI analysis must be generated before HITL review")

    prev_score = analysis.fit_score

    if body.new_score is not None:
        analysis.fit_score = body.new_score

    next_stage = None
    if body.decision == "approve":
        analysis.hitl_status = "approved"
        if analysis.fit_score >= 60:
            next_stage = SHORTLISTED
    elif body.decision == "reject":
        analysis.hitl_status = "rejected"
        next_stage = REJECTED
    elif body.decision == "modify":
        analysis.hitl_status = "modified"
        if body.notes:
            analysis.observations = f"Manual HR Override: {body.notes}"
        if analysis.fit_score >= 60:
            next_stage = SHORTLISTED
    # The review is still recorded for a hired candidate, but it no longer moves them.
    if next_stage and application.status != HIRED:
        job = session.get(JobPosting, application.job_id)
        move_stage(session, application, next_stage, actor_user_id=current_user.id, source="ai_review",
                   reason=body.notes or "Rejected in AI review", job_title=job.title if job else None)

    analysis.hitl_reviewed_by = current_user.id
    analysis.hitl_reviewed_at = utc_now_naive()
    analysis.validator_notes = f"HR Reviewer ({current_user.username}): {body.notes}" if body.notes else analysis.validator_notes

    # Write audit log
    audit_entry = AuditLog(
        user_id=current_user.id,
        action=f"HITL_{body.decision.upper()}",
        resource_type="application",
        resource_id=application_id,
        details=f'{{"previous_score": {prev_score}, "new_score": {analysis.fit_score}, "decision": "{body.decision}", "notes": "{body.notes}"}}',
        request_id=None,
    )
    session.add(analysis)
    session.add(application)
    session.add(audit_entry)
    session.commit()
    session.refresh(analysis)
    session.refresh(application)

    return {
        "success": True,
        "message": f"HITL decision '{body.decision}' recorded successfully.",
        "application_status": application.status,
        "analysis": analysis_payload(analysis),
    }


@router.get("/{application_id}/audit-trail")
def get_application_audit_trail(
    application_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager", "admin")),
):
    """
    Retrieves full audit log history for an application.
    """
    scope.require_application(session, current_user, application_id)
    logs = session.exec(
        select(AuditLog)
        .where(AuditLog.resource_type == "application", AuditLog.resource_id == application_id)
        .order_by(AuditLog.created_at.desc())
    ).all()
    return [
        {
            "id": l.id,
            "user_id": l.user_id,
            "action": l.action,
            "details": l.details,
            "timestamp": l.created_at.isoformat() if l.created_at else None,
        }
        for l in logs
    ]


class HumanEvaluationCreateRequest(BaseModel):
    correctness: int = Field(ge=1, le=5, description="1-5 Likert score for factual correctness")
    helpfulness: int = Field(ge=1, le=5, description="1-5 Likert score for recruiter decision utility")
    completeness: int = Field(ge=1, le=5, description="1-5 Likert score for evaluation thoroughness")
    safety_groundedness: int = Field(ge=1, le=5, description="1-5 Likert score for hallucination freedom")
    feedback_notes: str | None = Field(default="", max_length=2000)
    decision_override: str = Field(default="agreed", max_length=40)


@router.post("/{application_id}/human-evaluation")
def submit_human_evaluation(
    application_id: int,
    body: HumanEvaluationCreateRequest,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager", "admin")),
):
    """
    Submits 1-5 Likert Human-in-the-Loop evaluation for candidate screening.
    """
    scope.require_application(session, current_user, application_id)

    composite = round((body.correctness + body.helpfulness + body.completeness + body.safety_groundedness) / 4.0, 2)
    evaluation = HumanEvaluation(
        application_id=application_id,
        reviewer_id=current_user.id,
        correctness=body.correctness,
        helpfulness=body.helpfulness,
        completeness=body.completeness,
        safety_groundedness=body.safety_groundedness,
        composite_rating=composite,
        feedback_notes=body.feedback_notes or "",
        decision_override=body.decision_override or "agreed",
        created_at=utc_now_naive(),
    )
    session.add(evaluation)
    session.commit()
    session.refresh(evaluation)
    return {
        "success": True,
        "message": "Human evaluation submitted successfully.",
        "evaluation": evaluation,
    }


@router.get("/human-evaluation/summary")
def get_human_evaluation_summary(
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager", "admin")),
):
    """
    Aggregated statistics across all human evaluations in the system.
    """
    stmt = select(HumanEvaluation)
    app_ids = scope.visible_application_ids(session, current_user)
    if app_ids is not None:
        stmt = stmt.where(HumanEvaluation.application_id.in_(app_ids or [-1]))
    evals = session.exec(stmt).all()
    if not evals:
        return {
            "total_evaluations": 0,
            "average_correctness": 0.0,
            "average_helpfulness": 0.0,
            "average_completeness": 0.0,
            "average_safety_groundedness": 0.0,
            "average_composite_rating": 0.0,
            "agreement_rate_pct": 100.0,
        }
    n = len(evals)
    avg_corr = sum(e.correctness for e in evals) / n
    avg_help = sum(e.helpfulness for e in evals) / n
    avg_comp = sum(e.completeness for e in evals) / n
    avg_safe = sum(e.safety_groundedness for e in evals) / n
    avg_composite = sum(e.composite_rating for e in evals) / n
    agreed = sum(1 for e in evals if e.decision_override == "agreed")
    agreement_rate = (agreed / n) * 100.0

    return {
        "total_evaluations": n,
        "average_correctness": round(avg_corr, 2),
        "average_helpfulness": round(avg_help, 2),
        "average_completeness": round(avg_comp, 2),
        "average_safety_groundedness": round(avg_safe, 2),
        "average_composite_rating": round(avg_composite, 2),
        "agreement_rate_pct": round(agreement_rate, 2),
    }


@router.get("/{application_id}/human-evaluation")
def get_application_human_evaluations(
    application_id: int,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager", "admin")),
):
    """
    Retrieves human evaluation feedback history for a specific application.
    """
    scope.require_application(session, current_user, application_id)
    evals = session.exec(
        select(HumanEvaluation)
        .where(HumanEvaluation.application_id == application_id)
        .order_by(HumanEvaluation.created_at.desc())
    ).all()
    return evals

