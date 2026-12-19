"""
src/api/routes/interview.py
POST /api/interview/start         – start new session (persisted to DB)
POST /api/interview/answer        – submit answer, get eval + next question (persisted)
GET  /api/interview/sessions      – list all past sessions for current user
GET  /api/interview/sessions/{id} – get full message history of a session
"""
import hashlib
import json
import logging
import os
import time
import uuid
from difflib import SequenceMatcher
from typing import Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
)
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from src.ai.output import evaluation_or_heuristic
from src.api.dependencies import ai_rate_limit, get_current_user
from src.api.routes.interview_intelligence import router as intelligence_router
from src.database.connection import get_session
from src.models import (
    CandidateApplication,
    InterviewSession,
    JobPosting,
    Resume,
    User,
)
from src.resume_lab import analyze_resume, dumps_json, load_json_field, parse_resume
from src.services.recruitment import scope
from src.services.interview_status import (
    INTERVIEW_STATUS_ACTIVE,
    INTERVIEW_STATUS_ANALYZING,
    INTERVIEW_STATUS_CANCELLED,
    TERMINAL_INTERVIEW_STATUSES,
    completed_turns_by_phase,
    has_completed_required_turns,
    next_phase_for_completed_turn,
)
from src.shared.time import utc_now_naive

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/interview", tags=["interview"])

from src.services.interview_core import (
    INTERVIEWER_PERSONAS,
    PHASE_TURN_TARGETS,
    TRAINING_MODES,
    _build_personalization_context,
    _choose_focus_mode,
    _ensure_live_state,
    _format_feedback_message,
    _generate_daily_plan,
    _get_or_create_memory,
    _is_interview_complete_after_answer,
    _latest_candidate_resume_text,
    _memory_snapshot,
    _normalize_focus_type,
    _normalize_persona,
    _normalize_training_mode,
    _notify_hr,
    _phase_meta,
    _question_mix_for_mode,
    _safe_json_load,
    _save_session_state,
    _sessions,
    _state_from_record,
    _update_coach_memory,
)


class StartForApplicationReq(BaseModel):
    application_id: int | None = None
    role: str = Field(default="", max_length=120)
    force_reanalyze: bool = False
    domain_focus: str = Field(default="", max_length=120)
    difficulty: int = Field(default=5, ge=1, le=10)
    training_mode: str = Field(default="adaptive", max_length=40)
    interviewer_persona: str = Field(default="balanced", max_length=40)

class AnswerReq(BaseModel):
    session_id: str
    answer: str = Field(min_length=1, max_length=5000)

class ViolationReq(BaseModel):
    violation_type: str
    detail: str
    duration_ms: int | None = None
    severity: str = Field(default="medium", max_length=20)

def _utc_iso() -> str:
    return utc_now_naive().isoformat() + "Z"


def _log_perf(metric: str, started: float, **fields: Any) -> None:
    ended = time.perf_counter()
    logger.info(
        "perf_metric metric=%s start_time=%s end_time=%s elapsed_ms=%s %s",
        metric,
        fields.pop("start_time", ""),
        _utc_iso(),
        int((ended - started) * 1000),
        " ".join(f"{key}={value}" for key, value in fields.items()),
    )


def _log_interview_event(event: str, session_id: str | int | None = None, phase: str | None = None, question_number: int | None = None, **fields: Any) -> None:
    logger.info(
        "interview_event event=%s session_id=%s phase=%s question_number=%s timestamp=%s %s",
        event,
        session_id or "",
        phase or "",
        question_number if question_number is not None else "",
        _utc_iso(),
        " ".join(f"{key}={value}" for key, value in fields.items()),
    )


PHASE_TOPIC_PROGRESSIONS = {
    "Resume Validation": [
        ("introduction", "Give me a concise introduction for this role, focusing on your background and strongest fit."),
        ("background", "Walk me through the background, education, or experience that prepared you for this role."),
        ("resume_project", "Choose one resume project or claim and explain your ownership, evidence, and outcome."),
    ],
    "Technical Assessment": [
        ("project_architecture", "Walk me through the architecture of a project you built, including the major components and why you designed it that way."),
        ("technical_challenge", "Describe a difficult technical challenge you faced in that project and the engineering decision that resolved it."),
        ("system_design", "Design a production-ready system for a core feature in this role. Cover data flow, scale, reliability, and tradeoffs."),
        ("apis", "Explain an API or integration you built or would design here, including endpoints, data contracts, validation, and failure handling."),
        ("debugging", "Tell me about a production bug or complex debugging scenario. How did you isolate the cause and prevent recurrence?"),
    ],
    "Behavioral Assessment": [
        ("teamwork", "Tell me about a time you worked with a team to deliver something difficult. What was your role and impact?"),
        ("conflict", "Describe a conflict or disagreement on a project. How did you handle it and what changed afterward?"),
        ("leadership", "Give me an example of leadership, ownership, or initiative when the path forward was unclear."),
    ],
    "Final Evaluation": [
        ("closing_signal", "Before we wrap up, what is the strongest technical and role-fit evidence you want the hiring team to remember?"),
    ],
}

PHASE_ALLOWED_KEYWORDS = {
    "Resume Validation": (
        "introduction", "background", "education", "resume", "claim", "experience", "project", "ownership", "outcome",
    ),
    "Technical Assessment": (
        "project", "architecture", "coding", "api", "apis", "database", "databases", "system", "design", "debug", "debugging",
        "engineering", "technical", "components", "data", "scale", "reliability", "tradeoff", "production", "integration",
        "failure", "endpoint", "decision", "decisions",
    ),
    "Behavioral Assessment": (
        "team", "teamwork", "conflict", "leadership", "ownership", "collaboration", "stakeholder", "communication", "ambiguity",
    ),
    "Final Evaluation": (
        "wrap", "closing", "strongest", "evidence", "remember", "fit", "role",
    ),
}

CLARIFICATION_MARKERS = (
    "clarification",
    "clarify",
    "let me rephrase",
    "could you provide a different example",
    "different example regarding",
    "try again with",
)

TECHNICAL_FORBIDDEN_MARKERS = (
    "tell me about yourself",
    "general introduction",
    "background and strongest fit",
    "your background fits",
    "why you're a good fit",
    "resume validation",
)


def _question_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, str(a or "").lower(), str(b or "").lower()).ratio()


def _recent_question_similarity(question: str, previous_questions: list[str], window: int = 3) -> tuple[bool, float]:
    max_similarity = 0.0
    for old_q in previous_questions[-window:]:
        similarity = _question_similarity(question, old_q)
        max_similarity = max(max_similarity, similarity)
        if similarity >= 0.82:
            return True, max_similarity
    return False, max_similarity


def _is_clarification_question(question: str) -> bool:
    text = str(question or "").lower()
    return any(marker in text for marker in CLARIFICATION_MARKERS)


def _question_matches_phase(question: str, phase: str) -> bool:
    text = str(question or "").lower()
    if not text.strip():
        return False
    allowed = PHASE_ALLOWED_KEYWORDS.get(phase, ())
    if phase == "Technical Assessment":
        if any(marker in text for marker in TECHNICAL_FORBIDDEN_MARKERS):
            return False
        if _is_clarification_question(text):
            return False
    return any(keyword in text for keyword in allowed)


def _topic_for_phase_turn(phase: str, phase_question_count: int) -> tuple[str, str]:
    progression = PHASE_TOPIC_PROGRESSIONS.get(phase) or PHASE_TOPIC_PROGRESSIONS["Resume Validation"]
    index = min(max(int(phase_question_count or 0), 0), len(progression) - 1)
    return progression[index]


def _next_progression_question(phase: str, phase_question_count: int, previous_questions: list[str]) -> tuple[str, str, bool, float]:
    progression = PHASE_TOPIC_PROGRESSIONS.get(phase) or PHASE_TOPIC_PROGRESSIONS["Resume Validation"]
    start = min(max(int(phase_question_count or 0), 0), len(progression) - 1)
    best_type, best_question = progression[start]
    best_duplicate, best_similarity = _recent_question_similarity(best_question, previous_questions)
    for offset in range(len(progression)):
        question_type, question = progression[(start + offset) % len(progression)]
        is_duplicate, similarity = _recent_question_similarity(question, previous_questions)
        if not is_duplicate:
            return question_type, question, False, similarity
        if similarity < best_similarity:
            best_type, best_question = question_type, question
            best_duplicate, best_similarity = is_duplicate, similarity
    return best_type, best_question, best_duplicate, best_similarity


def _phase_aware_question(
    phase: str,
    phase_question_count: int,
    role: str,
    generated_question: str,
    previous_questions: list[str],
    clarification_attempts: dict[str, int],
) -> tuple[str, str, bool, float, bool]:
    """Return final question, question type, duplicate flag, similarity, and whether generated text was replaced."""
    generated_question = str(generated_question or "").strip()
    question_type, fallback_question = _topic_for_phase_turn(phase, phase_question_count)
    is_duplicate, max_similarity = _recent_question_similarity(generated_question, previous_questions)
    phase_valid = _question_matches_phase(generated_question, phase)
    replaced = False

    if phase_valid and not is_duplicate:
        final_question = generated_question
    else:
        replaced = True
        question_type, final_question, is_duplicate, max_similarity = _next_progression_question(
            phase,
            phase_question_count,
            previous_questions,
        )

    if is_duplicate:
        attempts = int(clarification_attempts.get(phase, 0) or 0)
        if attempts < 1 and phase != "Technical Assessment":
            clarification_attempts[phase] = attempts + 1
            final_question = (
                f"One brief clarification before we move on: answer with a different {question_type.replace('_', ' ')} "
                f"example for the {role or 'target'} role, including your decision and outcome."
            )
            replaced = True
        else:
            question_type, final_question, is_duplicate, max_similarity = _next_progression_question(
                phase,
                phase_question_count + 1,
                previous_questions,
            )
            clarification_attempts[phase] = 0
            replaced = True
        is_duplicate, max_similarity = _recent_question_similarity(final_question, previous_questions)

    if not is_duplicate:
        clarification_attempts[phase] = 0

    return final_question, question_type, is_duplicate, max_similarity, replaced


_CANDIDATE_HIDDEN_MESSAGE_KEYS = {
    "score", "meta", "difficulty", "focus_area", "focus_type",
    "adaptive_mode", "interviewer_signal", "pressure_level", "answer_expectation",
}


def _candidate_visible_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only candidate-safe messages. Feedback/evaluation is stored but never shown."""
    visible: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "feedback":
            continue
        item = {key: value for key, value in message.items() if key not in _CANDIDATE_HIDDEN_MESSAGE_KEYS}
        visible.append(item)
    return visible


def _sanitize_candidate_response(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip evaluation artifacts from live interview API responses."""
    sanitized = dict(payload)
    sanitized["feedback_message"] = "Your answer has been recorded."
    sanitized.pop("avg_score", None)
    sanitized.pop("final_feedback", None)
    sanitized.pop("final_verdict", None)
    sanitized.pop("verdict_explanation", None)
    sanitized.pop("final_feedback_ready", None)
    sanitized["messages"] = _candidate_visible_messages(sanitized.get("messages") or [])
    if sanitized.get("interview_complete"):
        sanitized["next_question"] = ""
        sanitized["interviewer_response"] = "Interview completed. Generating final report."
    context = sanitized.get("personalization_context")
    if isinstance(context, dict):
        ctx = dict(context)
        ctx.pop("last_score", None)
        ctx.pop("coach_memory", None)
        sanitized["personalization_context"] = ctx
    sanitized.pop("coach_memory", None)
    return sanitized


def _latest_live_response_from_state(
    state: dict[str, Any],
    status: str = INTERVIEW_STATUS_ACTIVE,
    duplicate: bool = False,
) -> dict[str, Any]:
    context = state.get("personalization_context") or {}
    messages = state.get("messages") or []
    current_phase = context.get("current_phase", "Resume Validation")
    last_feedback = next((m for m in reversed(messages) if m.get("role") == "feedback"), {})
    interview_complete = status != INTERVIEW_STATUS_ACTIVE
    current_question = "" if interview_complete else str(state.get("current_question") or "")
    return _sanitize_candidate_response({
        "next_question": current_question,
        "difficulty": state.get("difficulty", 5),
        "focus_area": context.get("current_focus_area", "general"),
        "focus_type": context.get("last_adaptive_mode", "general"),
        "weak_areas": context.get("weak_areas", []),
        "question_mix": context.get("question_mix") or _question_mix_for_mode(context.get("training_mode", state.get("training_mode", "adaptive"))),
        "training_mode": context.get("training_mode", state.get("training_mode", "adaptive")),
        "interviewer_persona": context.get("interviewer_persona", state.get("interviewer_persona", "balanced")),
        "persona": INTERVIEWER_PERSONAS.get(context.get("interviewer_persona", "balanced"), INTERVIEWER_PERSONAS["balanced"]),
        "feedback_message": last_feedback.get("content", "Thank you, I have your answer."),
        "interviewer_response": "Interview completed. Generating final report." if interview_complete else current_question,
        "evaluation_stored": True,
        "answer_expectation": "",
        "session_turn": len(state.get("answers", [])),
        "coach_memory": context.get("coach_memory", {}),
        "phase": current_phase,
        "phase_goal": _phase_meta(current_phase)["goal"],
        "phase_focus": _phase_meta(current_phase)["focus"],
        "phase_history": context.get("phase_history", [current_phase]),
        "status": status,
        "interview_complete": interview_complete,
        "personalization_context": context,
        "messages": messages,
        "db_id": state.get("db_id"),
        "duplicate_submission": duplicate,
    })


def _enqueue_hiring_intelligence_if_needed(
    db: Session,
    background_tasks: BackgroundTasks,
    rec: InterviewSession,
) -> bool:
    if rec.status == "analyzed" and rec.competency_scores and rec.job_fit_report:
        logger.info("hiring_intelligence_enqueue_skipped session_id=%s reason=cached", rec.id)
        return False
    if rec.status == INTERVIEW_STATUS_ANALYZING:
        logger.info("hiring_intelligence_enqueue_skipped session_id=%s reason=already_analyzing", rec.id)
        return False
    rec.status = INTERVIEW_STATUS_ANALYZING
    rec.updated_at = utc_now_naive()
    db.add(rec)
    db.commit()
    from src.services.hiring_intelligence import compile_hiring_intelligence
    background_tasks.add_task(compile_hiring_intelligence, rec.id, db.info["tenant_context"])
    context = _safe_json_load(rec.personalization_context, {})
    phase = context.get("current_phase") if isinstance(context, dict) else None
    _log_interview_event("report_generation", rec.id, phase, None, status=rec.status)
    logger.info("hiring_intelligence_enqueued session_id=%s", rec.id)
    return True

@router.post("/start", dependencies=[Depends(ai_rate_limit("interview"))])
@router.post("/start-for-application", dependencies=[Depends(ai_rate_limit("interview"))])
@router.post("/start-from-resume", dependencies=[Depends(ai_rate_limit("interview"))])
def start_interview(
    req: StartForApplicationReq,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    app = None
    if req.application_id is not None:
        app = db.exec(
            select(CandidateApplication)
            .where(CandidateApplication.id == req.application_id)
        ).first()
        if not app:
            raise HTTPException(status_code=404, detail="Application not found.")
        if app.candidate_user_id != current_user.id:
            raise HTTPException(status_code=403, detail="Unauthorized access to this application.")
        if app.withdrawn_at is not None:
            raise HTTPException(status_code=409, detail="This application has been withdrawn.")

        existing_session = db.exec(
            select(InterviewSession)
            .where(InterviewSession.application_id == req.application_id)
            .where(InterviewSession.status.in_(list({INTERVIEW_STATUS_ACTIVE, *TERMINAL_INTERVIEW_STATUSES})))
        ).first()
    else:
        existing_session = db.exec(
            select(InterviewSession)
            .where(InterviewSession.user_id == current_user.id)
            .where(InterviewSession.application_id.is_(None))
            .where(InterviewSession.status == INTERVIEW_STATUS_ACTIVE)
        ).first()
    if existing_session:
        if existing_session.status == INTERVIEW_STATUS_ACTIVE:
            state = _sessions.get(existing_session.session_token)
            if state is None:
                state = _state_from_record(existing_session)
                _sessions[existing_session.session_token] = state
            
            msgs = json.loads(existing_session.messages) if existing_session.messages else []
            last_ai = next((m for m in reversed(msgs) if m.get("role") == "ai"), None)
            question = last_ai.get("content") if last_ai else "Can you describe your most relevant experience?"
            
            return {
                "session_id": existing_session.session_token,
                "question": question,
                "db_id": existing_session.id,
                "personalized": True,
                "role": existing_session.role,
                "difficulty": existing_session.difficulty,
                "training_mode": existing_session.training_mode,
                "interviewer_persona": existing_session.interviewer_persona,
                "status": existing_session.status,
                "messages": msgs,
                "message": "Resuming existing active interview session."
            }
        elif existing_session.status == INTERVIEW_STATUS_CANCELLED:
            return {
                "session_id": existing_session.session_token,
                "db_id": existing_session.id,
                "status": "cancelled",
                "cancellation_reason": existing_session.cancellation_reason,
                "message": "This interview has been cancelled due to proctoring violations."
            }
        else:
            raise HTTPException(status_code=400, detail="You have already completed the interview for this application.")

    job = db.exec(select(JobPosting).where(JobPosting.id == app.job_id)).first() if app else None
    role = (job.title if job else req.role.strip()) or current_user.target_role or "Software Engineer"

    resume_source = "application"
    resume_text = app.resume_text if app else ""
    if not app:
        resume_text, resume_source = _latest_candidate_resume_text(db, current_user.id)
    if not resume_text or len(resume_text.strip()) < 50:
        raise HTTPException(status_code=400, detail="Resume text is missing or too short.")

    resume = db.exec(select(Resume).where(Resume.user_id == current_user.id)).first()
    analysis = load_json_field(resume.last_analysis, None) if resume else None
    if req.force_reanalyze or not analysis:
        analysis = analyze_resume(resume_text, role)
        if resume:
            resume.last_analysis = dumps_json(analysis)
            resume.parsed_resume = dumps_json(parse_resume(resume_text))
            resume.updated_at = utc_now_naive()
            db.add(resume)
            db.commit()

    training_mode = _normalize_training_mode(req.training_mode)
    interviewer_persona = _normalize_persona(req.interviewer_persona)
    memory = _get_or_create_memory(db, current_user.id)

    context = _build_personalization_context(
        resume_text,
        analysis,
        role,
        req.difficulty,
        training_mode,
        interviewer_persona,
        req.domain_focus,
        _memory_snapshot(memory),
    )
    focus_mode = "weak_area" if context["weak_areas"] else "general"
    if training_mode == "behavioral_only":
        focus_mode = "behavioral_only"
    elif training_mode == "domain_specific":
        focus_mode = "domain_specific"
    current_phase = "Resume Validation"
    phase_details = _phase_meta(current_phase)

    first = {
        "question": f"Tell me about yourself as it relates to this {role} role.",
        "focus_area": "general introduction",
        "focus_type": "general",
        "interviewer_signal": "I want to hear how your background fits this role and what you can contribute.",
        "pressure_level": INTERVIEWER_PERSONAS[interviewer_persona]["pressure"],
        "answer_expectation": "Share your background, role-relevant strengths, and a brief example of your most relevant experience.",
    }

    question = str(first.get("question") or f"Tell me about yourself as it relates to this {role} role.").strip()
    answer_expectation = str(first.get("answer_expectation") or "Answer in 5-10 lines with context, decisions, tradeoffs, and measurable outcome.").strip()
    focus_type = _normalize_focus_type(first.get("focus_type"), focus_mode)
    context["focus_counts"][focus_type] = context["focus_counts"].get(focus_type, 0) + 1
    context["current_focus_area"] = first.get("focus_area", context["weak_areas"][0] if context["weak_areas"] else "general")
    context["current_phase"] = current_phase
    context["phase_history"] = [current_phase]
    context["phase_turn_count"] = 0

    session_token = uuid.uuid4().hex
    first_msg = {
        "role": "ai",
        "content": question,
        "timestamp": utc_now_naive().isoformat(),
        "focus_area": context["current_focus_area"],
        "focus_type": focus_type,
        "source": "resume_lab",
        "interviewer_signal": first.get("interviewer_signal", ""),
        "pressure_level": first.get("pressure_level", INTERVIEWER_PERSONAS[interviewer_persona]["pressure"]),
        "answer_expectation": answer_expectation,
        "phase": current_phase,
    }
    db_session = InterviewSession(
        user_id=current_user.id,
        application_id=app.id if app else None,
        session_token=session_token,
        role=role,
        difficulty=req.difficulty,
        training_mode=training_mode,
        interviewer_persona=interviewer_persona,
        messages=json.dumps([first_msg]),
        personalization_context=json.dumps(context),
    )
    db.add(db_session)
    db.commit()
    db.refresh(db_session)

    _sessions[session_token] = {
        "role": role,
        "difficulty": req.difficulty,
        "weak_areas": context["weak_areas"],
        "questions": [],
        "answers": [],
        "scores": [],
        "messages": [first_msg],
        "current_question": question,
        "db_id": db_session.id,
        "session_token": session_token,
        "user_id": current_user.id,
        "training_mode": training_mode,
        "interviewer_persona": interviewer_persona,
        "personalization_context": context,
    }
    _update_coach_memory(db, current_user.id, _sessions[session_token])
    persona_profile = INTERVIEWER_PERSONAS.get(interviewer_persona, INTERVIEWER_PERSONAS["balanced"])
    session_intro = (
        f"This proctored interview simulates a {persona_profile.get('label', 'Balanced')} interviewer under {first_msg.get('pressure_level', persona_profile.get('pressure', 'medium'))} pressure. "
        "Treat answers like a live screening: be concise, cite specific decisions, and quantify outcomes where possible."
    )

    return {
        "session_id": session_token,
        "question": question,
        "db_id": db_session.id,
        "personalized": True,
        "role": role,
        "difficulty": req.difficulty,
        "weak_areas": context["weak_areas"],
        "section_scores": context["section_scores"],
        "resume_score": context["resume_score"],
        "resume_source": resume_source,
        "focus_area": context["current_focus_area"],
        "focus_type": focus_type,
        "interviewer_signal": first_msg["interviewer_signal"],
        "pressure_level": first_msg["pressure_level"],
        "answer_expectation": answer_expectation,
        "question_mix": context["question_mix"],
        "training_mode": training_mode,
        "interviewer_persona": interviewer_persona,
        "status": INTERVIEW_STATUS_ACTIVE,
        "persona": persona_profile,
        "coach_memory": context["coach_memory"],
        "session_intro": session_intro,
        "phase": current_phase,
        "phase_goal": phase_details["goal"],
        "messages": [first_msg],
    }


@router.post("/{session_id}/violation")
def record_proctoring_violation(
    session_id: str,
    req: ViolationReq,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    rec = db.exec(select(InterviewSession).where(InterviewSession.session_token == session_id)).first()
    if not rec:
        raise HTTPException(status_code=404, detail="Interview session not found.")
    if rec.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Unauthorized access to this session.")
    if rec.status != INTERVIEW_STATUS_ACTIVE:
        try:
            violations_list = json.loads(rec.violations) if rec.violations else []
        except Exception:
            violations_list = []
        return {
            "success": False,
            "cancelled": rec.status == INTERVIEW_STATUS_CANCELLED,
            "cancellation_reason": rec.cancellation_reason,
            "violations_count": rec.violations_count,
            "violations": violations_list,
            "message": f"Interview session is already in '{rec.status}' status."
        }

    try:
        violations_list = json.loads(rec.violations) if rec.violations else []
    except Exception:
        violations_list = []

    new_violation = {
        "type": req.violation_type,
        "detail": req.detail,
        "timestamp": utc_now_naive().isoformat(),
        "duration_ms": max(0, int(req.duration_ms or 0)),
        "severity": req.severity if req.severity in ("low", "medium", "high") else "medium",
    }
    violations_list.append(new_violation)
    rec.violations = json.dumps(violations_list)
    rec.violations_count = len(violations_list)

    cancelled = False
    if rec.violations_count >= 3:
        rec.status = INTERVIEW_STATUS_CANCELLED
        rec.cancellation_reason = f"Proctoring violation limit exceeded (3). Last violation: {req.detail}"
        cancelled = True
        
        if rec.session_token in _sessions:
            del _sessions[rec.session_token]

        try:
            job_title = rec.role or "Software Engineer"
            _notify_hr(
                db,
                title="Interview Cancelled (Proctoring)",
                message=f"Candidate '{current_user.username}''s interview for the '{job_title}' role has been cancelled due to excessive proctoring violations ({rec.violations_count}).",
                event_type="interview_cancelled",
                related_id=rec.id
            )
        except Exception as e:
            logger.error("Failed to notify HR about interview cancellation: %s", e)

    rec.updated_at = utc_now_naive()
    db.add(rec)
    db.commit()
    db.refresh(rec)

    return {
        "success": True,
        "cancelled": cancelled,
        "violations_count": rec.violations_count,
        "cancellation_reason": rec.cancellation_reason,
        "violations": violations_list
    }


@router.post("/answer", dependencies=[Depends(ai_rate_limit("interview"))])
def submit_answer(
    req: AnswerReq,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    try:
        return _submit_answer_impl(req, background_tasks, db, current_user)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "submit_answer_unhandled session_id=%s error=%s",
            req.session_id,
            exc,
            exc_info=True,
        )
        raise HTTPException(
            status_code=500,
            detail="Failed to process your answer. Please try again.",
        ) from exc


def _submit_answer_impl(
    req: AnswerReq,
    background_tasks: BackgroundTasks,
    db: Session,
    current_user: User,
):
    request_started = time.perf_counter()
    request_start_iso = _utc_iso()
    answer_text = str(req.answer or "").strip()
    if not answer_text:
        raise HTTPException(status_code=422, detail="Answer cannot be empty.")
    if len(answer_text) > 5000:
        raise HTTPException(status_code=422, detail="Answer must be 5000 characters or fewer.")

    rec = db.exec(select(InterviewSession).where(InterviewSession.session_token == req.session_id)).first()
    if rec is None or rec.user_id != current_user.id:
        raise HTTPException(status_code=400, detail="Invalid session ID. Please start a new interview.")
    if rec.status != INTERVIEW_STATUS_ACTIVE:
        state = _ensure_live_state(_sessions.get(req.session_id) or _state_from_record(rec))
        return _latest_live_response_from_state(state, status=rec.status, duplicate=True)

    state = _sessions.get(req.session_id)
    if state is None:
        state = _ensure_live_state(_state_from_record(rec))
        _sessions[req.session_id] = state
    else:
        state = _ensure_live_state(state)
    if state.get("user_id") is not None and state.get("user_id") != current_user.id:
        raise HTTPException(status_code=401, detail="Not authenticated")

    if state.get("answers") and str(state["answers"][-1]).strip() == answer_text:
        _log_interview_event("answer_submit_duplicate", req.session_id, (state.get("personalization_context") or {}).get("current_phase"), len(state.get("answers", [])))
        return _latest_live_response_from_state(state, status=rec.status, duplicate=True)

    import copy
    state = copy.deepcopy(state)
    context = state.setdefault("personalization_context", {})
    focus_mode = _choose_focus_mode(state)
    current_phase = context.get("current_phase", "Resume Validation")
    question_number = len(state.get("answers", [])) + 1
    phase_turn_count_for_answer = int(context.get("phase_turn_count", 0)) + 1
    generation_phase, generation_complete = next_phase_for_completed_turn(current_phase, phase_turn_count_for_answer)
    phase_details = _phase_meta(generation_phase)
    _log_interview_event("answer_submit", req.session_id, current_phase, question_number, answer_chars=len(answer_text))

    # Claim Verification Engine — use full resume text when available for claim extraction
    resume_text = ""
    res_ctx = context.get("resume_context", {})
    if isinstance(res_ctx, dict):
        resume_text = (
            res_ctx.get("raw_text")
            or res_ctx.get("summary", "")
            or ""
        )
        if res_ctx.get("skills"):
            resume_text = f"{resume_text} {' '.join(res_ctx.get('skills', []))}".strip()
    
    from src.services.interview_consistency import _extract_claims
    resume_claims = _extract_claims(resume_text)
    
    if "verified_claims" not in context:
        context["verified_claims"] = []
        
    verification_active = context.get("verification_active", False)
    current_verification_claim = context.get("current_verification_claim", None)
    verification_depth = context.get("verification_depth", 0)

    if verification_active:
        verification_depth += 1
        if verification_depth >= 2:
            context["verified_claims"].append(current_verification_claim)
            verification_active = False
            current_verification_claim = None
            verification_depth = 0
            context["current_focus_area"] = "general"
        else:
            context["verification_depth"] = verification_depth
            context["current_focus_area"] = f"claim verification: {current_verification_claim}"
    else:
        detected_claim = None
        answer_lower = answer_text.lower()
        for claim in resume_claims:
            if claim.lower() in answer_lower and claim not in context["verified_claims"]:
                detected_claim = claim
                break
        if detected_claim:
            verification_active = True
            current_verification_claim = detected_claim
            verification_depth = 0
            context["verification_active"] = True
            context["current_verification_claim"] = current_verification_claim
            context["verification_depth"] = verification_depth
            context["current_focus_area"] = f"claim verification: {current_verification_claim}"

    context["verification_active"] = verification_active
    context["current_verification_claim"] = current_verification_claim
    import math

    def _clean_nans(obj):
        if isinstance(obj, float) and math.isnan(obj):
            return None
        elif isinstance(obj, dict):
            return {k: _clean_nans(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [_clean_nans(i) for i in obj]
        return obj

    try:
        from src.ai.orchestration.interview import run_interview_answer
        
        logger.debug(
            "run_interview_answer trace - session_id=%s current_phase=%s generation_phase=%s answer_count=%s difficulty=%s phase_history=%s",
            req.session_id,
            current_phase,
            generation_phase,
            len(state.get("answers", [])),
            state["difficulty"],
            context.get("phase_history", []),
        )
        
        result = run_interview_answer(
            role=state["role"],
            question=state["current_question"],
            answer=answer_text,
            current_diff=state["difficulty"],
            weak_areas=context.get("weak_areas", state.get("weak_areas", [])),
            resume_context=context.get("resume_context", {}),
            section_scores=context.get("section_scores", {}),
            focus_mode=focus_mode,
            training_mode=context.get("training_mode", state.get("training_mode", "adaptive")),
            interviewer_persona=INTERVIEWER_PERSONAS.get(
                context.get("interviewer_persona", state.get("interviewer_persona", "balanced")),
                INTERVIEWER_PERSONAS["balanced"],
            ),
            coach_memory=context.get("coach_memory", {}),
            domain_focus=context.get("domain_focus", ""),
            conversation_history=state.get("messages", [])[-8:],
            current_focus_area=context.get("current_focus_area", ""),
            phase_name=generation_phase,
            phase_goal=phase_details["goal"],
            phase_focus=phase_details["focus"],
        )
        if not isinstance(result, dict):
            logger.warning("run_interview_answer returned non-dict payload; using safe fallback.")
            result = {}
        result = _clean_nans(result)
    except Exception as exc:
        logger.error("Interview answer failed: %s", exc, exc_info=True)
        result = {
            "next_question": f"Let's try a different angle. Can you tell me about a specific project where you demonstrated {context.get('current_focus_area', 'your skills')}?",
            "focus_area": context.get("current_focus_area", "general"),
            "focus_type": "general",
            "adaptive_mode": focus_mode,
            "new_difficulty": state["difficulty"],
            "interviewer_signal": "Let's keep going.",
            "pressure_level": "medium",
            "answer_expectation": "Answer with a specific example.",
        }
    finally:
        _log_perf("interview_answer_generation", request_started, start_time=request_start_iso, session_token=req.session_id)

    # Update in-memory state
    state["questions"].append(state["current_question"])
    state["answers"].append(answer_text)
    phase_turn_count = phase_turn_count_for_answer
    
    # The AI's evaluation if usable; otherwise a heuristic score labelled source="heuristic". No invented feedback.
    normalized_eval = evaluation_or_heuristic(
        result.get("evaluation"),
        answer_text,
        (context.get("resume_context") or {}).get("skills"),
        context.get("current_focus_area", ""),
    )
    score = normalized_eval["score"]
    state["scores"].append(score)
    state.setdefault("score_sources", []).append(normalized_eval["source"])
    avg = sum(state["scores"]) / len(state["scores"]) if state["scores"] else None

    new_diff = result.get("new_difficulty", state["difficulty"])
    try:
        new_diff = int(new_diff)
    except (TypeError, ValueError):
        new_diff = state["difficulty"]
    state["difficulty"] = max(1, min(10, new_diff))
    generated_next_q = result.get("next_question") or ""

    focus_type = _normalize_focus_type(result.get("focus_type"), focus_mode)
    context.setdefault("focus_counts", {"weak_area": 0, "general": 0, "domain": 0, "behavioral": 0})
    context["focus_counts"][focus_type] = int(context["focus_counts"].get(focus_type, 0) or 0) + 1
    context["current_focus_area"] = result.get("focus_area", context.get("current_focus_area", "general"))
    context["difficulty"] = state["difficulty"]
    context["last_score"] = score
    context["last_adaptive_mode"] = result.get("adaptive_mode", focus_mode)
    next_phase, deterministic_complete = generation_phase, generation_complete
    if next_phase == current_phase:
        context["phase_turn_count"] = phase_turn_count
        next_phase_question_count = phase_turn_count
    else:
        context["phase_turn_count"] = 0
        next_phase_question_count = 0
        _log_interview_event("phase_transition", req.session_id, next_phase, len(state["answers"]) + 1, from_phase=current_phase)

    interview_complete = deterministic_complete and _is_interview_complete_after_answer(current_phase, phase_turn_count)
    if interview_complete:
        next_q = ""
        question_type = "complete"
        is_duplicate = False
        max_similarity = 0.0
        question_replaced = False
        state["current_question"] = ""
        context["phase_turn_count"] = phase_turn_count
    else:
        clarification_attempts = context.setdefault("clarification_attempts_by_phase", {})
        next_q, question_type, is_duplicate, max_similarity, question_replaced = _phase_aware_question(
            phase=next_phase,
            phase_question_count=next_phase_question_count,
            role=state.get("role", ""),
            generated_question=generated_next_q,
            previous_questions=state.get("questions", []),
            clarification_attempts=clarification_attempts,
        )
        state["current_question"] = next_q
        _log_interview_event(
            "question_generation_decision",
            req.session_id,
            next_phase,
            len(state["answers"]) + 1,
            current_phase=current_phase,
            question_count=len(state["answers"]) + 1,
            phase_question_count=next_phase_question_count + 1,
            generated_question=generated_next_q,
            final_question=next_q,
            question_type=question_type,
            duplicate=is_duplicate,
            max_similarity=round(max_similarity, 3),
            replaced=question_replaced,
        )

    logger.debug(
        "Interview lifecycle trace - session_id=%s current_phase=%s answer_count=%s phase_turn_count=%s next_phase=%s is_complete=%s next_question_generated=%s phase_history=%s",
        req.session_id,
        current_phase,
        len(state["answers"]),
        phase_turn_count,
        next_phase,
        interview_complete,
        bool(next_q),
        context.get("phase_history", []),
    )

    context["current_phase"] = next_phase
    phase_history = context.get("phase_history") or []
    if not phase_history:
        phase_history = [current_phase]
    if phase_history[-1] != next_phase:
        phase_history.append(next_phase)
    context["phase_history"] = phase_history
    state["current_question"] = next_q
    state["personalization_context"] = context

    now = utc_now_naive().isoformat()
    feedback = _format_feedback_message(
        normalized_eval,
        context.get("current_focus_area", ""),
        interview_complete=interview_complete,
    )
    feedback_text = feedback.get("text") if isinstance(feedback, dict) else str(feedback)
    state["messages"].append({"role": "user", "content": answer_text, "timestamp": now})
    state["messages"].append({
        "role": "feedback",
        "content": feedback_text,
        "score": score,
        "focus_area": context.get("current_focus_area"),
        "timestamp": now,
        "meta": normalized_eval,
    })
    if not interview_complete and next_q:
        state["messages"].append({
            "role": "ai",
            "content": next_q,
            "score": score,
            "difficulty": state["difficulty"],
            "focus_area": context["current_focus_area"],
            "focus_type": focus_type,
            "adaptive_mode": result.get("adaptive_mode", focus_mode),
            "question_type": question_type,
            "interviewer_signal": result.get("interviewer_signal", ""),
            "pressure_level": result.get("pressure_level", INTERVIEWER_PERSONAS.get(context.get("interviewer_persona", "balanced"), INTERVIEWER_PERSONAS["balanced"]).get("pressure", "medium")),
            "answer_expectation": result.get("answer_expectation", ""),
            "phase": next_phase,
            "timestamp": now,
        })
        _log_interview_event(
            "question_generate",
            req.session_id,
            next_phase,
            len(state["answers"]) + 1,
            current_phase=current_phase,
            question_count=len(state["answers"]) + 1,
            phase_question_count=next_phase_question_count + 1,
            generated_question=generated_next_q,
            question_type=question_type,
            duplicate=is_duplicate,
            replaced=question_replaced,
        )

    memory = _update_coach_memory(db, current_user.id, state, score)
    context["coach_memory"] = _memory_snapshot(memory)
    _save_session_state(db, req.session_id, state, avg)
    _sessions[req.session_id] = state
    if interview_complete:
        rec = db.exec(select(InterviewSession).where(InterviewSession.session_token == req.session_id)).first()
        if rec:
            _enqueue_hiring_intelligence_if_needed(db, background_tasks, rec)
        _log_interview_event("interview_complete", req.session_id, next_phase, len(state["answers"]))
    state["personalization_context"] = context

    # Derive a compact final verdict from rolling scores
    final_verdict = None
    verdict_explanation = ""
    try:
        if avg is not None:
            if avg < 5:
                final_verdict = "Not Ready"
                verdict_explanation = "Solidify fundamentals and focus on weak-area drills before applying."
            elif avg < 7.5:
                final_verdict = "Borderline"
                verdict_explanation = "Some strong answers but inconsistent; prioritize specificity and measurable outcomes."
            else:
                final_verdict = "Ready"
                verdict_explanation = "Consistent depth and clarity — you're approaching interview-ready quality."
    except Exception:
        final_verdict = None

    final_feedback = None
    if interview_complete:
        final_feedback = {
            "overall_score": round(avg, 2) if avg is not None else score,
            "strengths": normalized_eval.get("what_went_well", [])[:3],
            "weaknesses": normalized_eval.get("what_was_missing", [])[:3],
            "improvement_plan": normalized_eval.get("how_to_improve", [])[:3],
            "verdict": final_verdict,
            "verdict_explanation": verdict_explanation,
        }

    response = {
        "next_question": "" if interview_complete else next_q,
        "difficulty": state["difficulty"],
        "focus_area": context["current_focus_area"],
        "focus_type": focus_type,
        "weak_areas": context.get("weak_areas", []),
        "question_mix": context.get("question_mix") or _question_mix_for_mode(context.get("training_mode", state.get("training_mode", "adaptive"))),
        "training_mode": context.get("training_mode", state.get("training_mode", "adaptive")),
        "interviewer_persona": context.get("interviewer_persona", state.get("interviewer_persona", "balanced")),
        "persona": INTERVIEWER_PERSONAS.get(context.get("interviewer_persona", "balanced"), INTERVIEWER_PERSONAS["balanced"]),
        "feedback_message": feedback_text,
        "interviewer_response": "Interview completed. Generating final report." if interview_complete else next_q,
        "evaluation_stored": True,
        "answer_expectation": result.get("answer_expectation", ""),
        "session_turn": len(state["answers"]),
        "coach_memory": context["coach_memory"],
        "phase": next_phase,
        "phase_goal": _phase_meta(next_phase)["goal"],
        "phase_focus": _phase_meta(next_phase)["focus"],
        "phase_history": context.get("phase_history", [next_phase]),
        "status": INTERVIEW_STATUS_ANALYZING if interview_complete else INTERVIEW_STATUS_ACTIVE,
        "interview_complete": interview_complete,
        "personalization_context": context,
        "messages": state["messages"],
        "db_id": state.get("db_id"),
    }
    if interview_complete:
        response["final_feedback_ready"] = False
        response["avg_score"] = round(avg, 2) if avg is not None else None
        response["final_feedback"] = final_feedback
        response["final_verdict"] = final_verdict
        response["verdict_explanation"] = verdict_explanation
    _log_perf("interview_completion_turn", request_started, start_time=request_start_iso, session_token=req.session_id, complete=interview_complete)
    return _sanitize_candidate_response(response)

@router.get("/coach-memory")
def get_coach_memory(
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    memory = _get_or_create_memory(db, current_user.id)
    return {
        "success": True,
        "memory": _memory_snapshot(memory),
        "training_modes": TRAINING_MODES,
        "personas": INTERVIEWER_PERSONAS,
    }


@router.get("/daily-plan")
def get_daily_plan(
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    memory = _get_or_create_memory(db, current_user.id)
    resume = db.exec(select(Resume).where(Resume.user_id == current_user.id)).first()
    resume_analysis = load_json_field(resume.last_analysis, None) if resume else None
    plan = _generate_daily_plan(memory, resume_analysis)
    db.add(memory)
    db.commit()
    return {
        "success": True,
        "plan": plan,
        "memory": _memory_snapshot(memory),
    }


@router.get("/modes")
def get_interview_modes():
    return {
        "training_modes": TRAINING_MODES,
        "personas": INTERVIEWER_PERSONAS,
    }


@router.get("/sessions")
def list_sessions(
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    """Return all past interview sessions for the sidebar, newest first."""
    records = db.exec(
        select(InterviewSession)
        .where(InterviewSession.user_id == current_user.id)
        .order_by(InterviewSession.created_at.desc())
    ).all()
    return [
        {
            "id": r.id,
            "session_token": r.session_token,
            "role": r.role,
            "difficulty": r.difficulty,
            "training_mode": _normalize_training_mode(r.training_mode),
            "interviewer_persona": _normalize_persona(r.interviewer_persona),
            "avg_score": r.avg_score,
            "status": r.status,
            "message_count": len(_safe_json_load(r.messages, [])),
            "personalized": _safe_json_load(r.personalization_context, {}).get("source") == "resume_lab",
            "weak_areas": _safe_json_load(r.personalization_context, {}).get("weak_areas", [])[:3],
            "violations_count": r.violations_count,
            "cancellation_reason": r.cancellation_reason,
            "application_id": r.application_id,
            "created_at": r.created_at.isoformat(),
        }
        for r in records
    ]


@router.get("/sessions/{session_id}")
def get_session_history(
    session_id: int,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    """Return the full message log for a specific past session."""
    rec = db.get(InterviewSession, session_id)
    if not rec or rec.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="Session not found.")
    try:
        violations_list = json.loads(rec.violations) if rec.violations else []
    except Exception:
        violations_list = []
    is_hr_viewer = current_user.role in {"hr", "admin", "manager"}
    raw_messages = _safe_json_load(rec.messages, [])
    payload = {
        "id": rec.id,
        "session_token": rec.session_token,
        "role": rec.role,
        "difficulty": rec.difficulty,
        "training_mode": _normalize_training_mode(rec.training_mode),
        "interviewer_persona": _normalize_persona(rec.interviewer_persona),
        "status": rec.status,
        "violations_count": rec.violations_count,
        "violations": violations_list,
        "cancellation_reason": rec.cancellation_reason,
        "application_id": rec.application_id,
        "messages": raw_messages if is_hr_viewer else _candidate_visible_messages(raw_messages),
        "personalization_context": _safe_json_load(rec.personalization_context, {}),
        "created_at": rec.created_at.isoformat(),
    }
    if is_hr_viewer:
        payload.update({
            "avg_score": rec.avg_score,
            "competency_scores": _safe_json_load(rec.competency_scores, None),
            "job_fit_report": _safe_json_load(rec.job_fit_report, None),
            "communication_metrics": _safe_json_load(rec.communication_metrics, None),
            "behavioral_report": _safe_json_load(rec.behavioral_report, None),
            "hiring_risks": _safe_json_load(rec.hiring_risks, None),
            "timeline_replay": _safe_json_load(rec.timeline_replay, None),
            "benchmarking": _safe_json_load(rec.benchmarking, None),
        })
    return payload


@router.delete("/sessions/{session_id}")
def delete_session(
    session_id: int,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    """Delete a specific interview session."""
    rec = db.get(InterviewSession, session_id)
    if not rec or rec.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="Session not found.")

    # Remove from memory if active
    if rec.session_token in _sessions:
        del _sessions[rec.session_token]

    db.delete(rec)
    db.commit()
    return {"message": "Session deleted"}


@router.post("/{session_id}/credibility", dependencies=[Depends(ai_rate_limit("analysis"))])
def get_credibility_report(
    session_id: int,
    force: bool = False,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    """Run credibility analysis comparing resume claims against interview evidence."""
    from src.services.interview_consistency import (
        analyze_credibility,
        credibility_payload,
    )

    rec = db.get(InterviewSession, session_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Interview session not found.")
    if current_user.role not in ("hr", "manager", "admin") and rec.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Unauthorized access to this credibility report.")
    if current_user.role == "manager" and rec.user_id != current_user.id:
        scope.require_interview(db, current_user, session_id)

    try:
        report = analyze_credibility(db, session_id, force=force)
        return credibility_payload(report)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


# ── Intelligence Dashboard Endpoints ──────────────────────────────────────────


router.include_router(intelligence_router)


# Whisper's own upload limit is 25 MB; thirty minutes of browser audio (Opus) is well under it.
MAX_TRANSCRIBE_BYTES = 25 * 1024 * 1024
MAX_TRANSCRIBE_SECONDS = 1800
TRANSCRIBE_EXTENSIONS = {".webm", ".ogg", ".oga", ".wav", ".mp3", ".m4a", ".mp4", ".mpeg", ".mpga", ".flac"}


@router.post("/transcribe", dependencies=[Depends(ai_rate_limit("interview"))])
async def transcribe_audio(
    audio_file: UploadFile = File(...),
    duration_seconds: float | None = Form(default=None, ge=0, le=MAX_TRANSCRIBE_SECONDS),
    request_id: str | None = Form(default=None, max_length=100),
    current_user: User = Depends(get_current_user),
):
    """Transcribe an audio file using Groq Whisper."""
    import tempfile

    from src.services.transcription_service import transcribe_audio_metadata

    _log_interview_event(
        "transcription_start",
        current_user.id,
        None,
        None,
        filename=audio_file.filename,
        duration_seconds=duration_seconds,
        request_id=request_id,
    )

    suffix = ".webm"
    if audio_file.filename:
        _, ext = os.path.splitext(audio_file.filename)
        if ext:
            suffix = ext.lower()
    if suffix not in TRANSCRIBE_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Record again: this audio format isn't supported.")

    content = await audio_file.read(MAX_TRANSCRIBE_BYTES + 1)
    if len(content) > MAX_TRANSCRIBE_BYTES:
        raise HTTPException(status_code=413, detail="This recording is too long. Keep each answer under 30 minutes.")
    if not content:
        raise HTTPException(status_code=422, detail="The recording is empty. Record your answer again.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        cache_key = hashlib.sha256(content).hexdigest()[:16]
        logger.info(
            "transcription_request_received request_id=%s filename=%s content_type=%s suffix=%s file_size_bytes=%s client_duration_seconds=%s cache_key=%s cache_hit=false",
            request_id,
            audio_file.filename,
            audio_file.content_type,
            suffix,
            len(content),
            duration_seconds,
            cache_key,
        )
        # Transcription is a blocking network call; run it off the event loop so other requests keep flowing.
        metadata = await run_in_threadpool(
            transcribe_audio_metadata,
            tmp_path,
            mime_type=audio_file.content_type,
            client_duration_seconds=duration_seconds,
            request_cache_key=cache_key,
        )
        if duration_seconds is not None and metadata.get("duration") is None:
            metadata["duration"] = duration_seconds
        metadata["request_id"] = request_id
        logger.info(
            "transcription_response_ready request_id=%s cache_key=%s transcript_chars=%s processing_time_ms=%s",
            request_id,
            cache_key,
            len(metadata.get("transcript") or ""),
            metadata.get("processing_time_ms"),
        )
        _log_interview_event(
            "transcription_complete",
            current_user.id,
            None,
            None,
            transcript_chars=len(metadata.get("transcript") or ""),
            processing_time_ms=metadata.get("processing_time_ms"),
            request_id=request_id,
        )
        return metadata
    except RuntimeError as e:
        logger.error(
            "transcription_endpoint_failed request_id=%s filename=%s content_type=%s suffix=%s file_size_bytes=%s client_duration_seconds=%s reason=%s",
            request_id,
            audio_file.filename,
            audio_file.content_type,
            suffix,
            len(content),
            duration_seconds,
            e,
        )
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

@router.post("/{session_id}/abandon")
def abandon_interview(
    session_id: str,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    rec = db.exec(select(InterviewSession).where(InterviewSession.session_token == session_id)).first()
    if not rec or rec.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="Session not found.")
    if rec.status != INTERVIEW_STATUS_ACTIVE:
        raise HTTPException(status_code=400, detail=f"Cannot abandon session. Current status is {rec.status}.")

    rec.status = INTERVIEW_STATUS_CANCELLED
    rec.cancellation_reason = "candidate_exit"
    
    db.add(rec)
    db.commit()

    if session_id in _sessions:
        del _sessions[session_id]

    return {"status": "cancelled", "message": "Interview abandoned."}

@router.post("/{session_id}/complete")
def complete_interview(
    session_id: str,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    completion_started = time.perf_counter()
    completion_start_iso = _utc_iso()
    rec = db.exec(select(InterviewSession).where(InterviewSession.session_token == session_id)).first()
    if not rec or rec.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="Session not found.")
    if rec.status != INTERVIEW_STATUS_ACTIVE:
        raise HTTPException(status_code=400, detail=f"Cannot complete session. Current status is {rec.status}.")

    import json
    msgs = json.loads(rec.messages) if rec.messages else []
    if not has_completed_required_turns(msgs):
        counts = completed_turns_by_phase(msgs)
        raise HTTPException(
            status_code=409,
            detail={
                "message": "Interview cannot be completed until all deterministic phases are finished.",
                "required_turns": PHASE_TURN_TARGETS,
                "completed_turns": counts,
            },
        )
    scores = [m["score"] for m in msgs if m.get("role") == "feedback" and m.get("score") is not None]
    if scores:
        rec.avg_score = sum(scores) / len(scores)

    db.add(rec)
    db.commit()

    _enqueue_hiring_intelligence_if_needed(db, background_tasks, rec)

    if session_id in _sessions:
        del _sessions[session_id]

    _log_perf("interview_manual_completion", completion_started, start_time=completion_start_iso, session_id=rec.id)
    return {"status": INTERVIEW_STATUS_ANALYZING, "avg_score": rec.avg_score, "db_id": rec.id}
