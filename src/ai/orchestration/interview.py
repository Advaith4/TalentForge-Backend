import logging
import os

from crewai import Crew

from agents.interview_coach import (
    create_evaluator,
    create_followup_coach,
    create_interviewer,
)
from tasks.interview_task import (
    create_evaluator_task,
    create_followup_task,
    create_interview_start_task,
)

from src.ai.guardrails import injection_check
from src.ai.output import FLAGGED_REASON, evaluation_or_heuristic, heuristic_evaluation

from .runtime import extract_json, run_with_retries

logger = logging.getLogger(__name__)


def run_interview_start(
    role: str,
    difficulty: int,
    weak_areas: list = None,
    resume_context: dict | None = None,
    section_scores: dict | None = None,
    focus_mode: str = "weak_area",
    training_mode: str = "adaptive",
    interviewer_persona: dict | str | None = None,
    coach_memory: dict | None = None,
    domain_focus: str = "",
    phase_name: str = "Introduction",
    phase_goal: str = "",
    phase_focus: str = "",
) -> dict:
    weak_areas = weak_areas or []
    agent = create_interviewer()
    task = create_interview_start_task(
        agent,
        role,
        difficulty,
        weak_areas,
        resume_context=resume_context or {},
        section_scores=section_scores or {},
        focus_mode=focus_mode,
        training_mode=training_mode,
        interviewer_persona=interviewer_persona or {},
        coach_memory=coach_memory or {},
        domain_focus=domain_focus,
        phase_name=phase_name,
        phase_goal=phase_goal,
        phase_focus=phase_focus,
    )
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    result = crew.kickoff()
    raw = getattr(result, "raw", str(result)).strip()
    return extract_json(raw, "interview_start") or {
        "question": "Walk me through the part of your experience that best proves you can do this role. Be concrete.",
        "focus_area": "general introduction",
        "focus_type": "general",
        "interviewer_signal": "I will listen for specific evidence.",
        "pressure_level": "medium",
        "answer_expectation": "Answer in 5-10 lines with context, actions, and outcome.",
    }


def run_interview_answer(
    role: str,
    question: str,
    answer: str,
    current_diff: int,
    weak_areas: list | None = None,
    resume_context: dict | None = None,
    section_scores: dict | None = None,
    focus_mode: str = "weak_area",
    training_mode: str = "adaptive",
    interviewer_persona: dict | str | None = None,
    coach_memory: dict | None = None,
    domain_focus: str = "",
    conversation_history: list[dict] | None = None,
    current_focus_area: str = "",
    phase_name: str = "Introduction",
    phase_goal: str = "",
    phase_focus: str = "",
) -> dict:
    weak_areas = weak_areas or []
    resume_context = resume_context or {}
    section_scores = section_scores or {}
    coach_memory = coach_memory or {}
    conversation_history = conversation_history or []
    interviewer_persona = interviewer_persona or {}

    ai_enabled = os.getenv("INTERVIEW_USE_LLM_ANSWER_EVAL", "1").lower() in ("1", "true", "yes")
    injection = injection_check(answer, deep=True)
    if injection.flagged:
        logger.warning("Interview answer flagged as prompt injection by=%s reason=%s", injection.by, injection.reason)
    if not ai_enabled or injection.flagged:
        # A labelled heuristic score with no invented feedback: the AI is switched off, or the answer tries to
        # instruct the AI (it never reaches the evaluator, so it can't talk its way to a high score).
        evaluation = heuristic_evaluation(
            answer, resume_context.get("skills"), current_focus_area,
            **({"reason": FLAGGED_REASON, "flags": ["possible_prompt_injection"]} if injection.flagged else {}))
        score = evaluation["score"]
        focus = current_focus_area or (weak_areas[0] if weak_areas else domain_focus or "role fundamentals")
        phase_label = phase_name or "Interview"
        if score <= 4:
            next_question = f"Give me a more concrete example for {focus}. What did you personally do, what tradeoff did you face, and what changed because of it?"
            adaptive_focus_mode = "simplify_weak_area"
        elif score >= 8:
            next_question = f"Now go deeper on {focus}. What constraint, failure mode, or production tradeoff would you consider next?"
            adaptive_focus_mode = "increase_depth"
        elif "behavior" in (phase_focus or "").lower() or "Behavioral" in phase_label:
            next_question = "Walk me through one difficult collaboration using situation, action, result, and what you would change next time."
            adaptive_focus_mode = "behavioral"
        else:
            next_question = f"Let us continue the {phase_label.lower()} with another evidence-backed example. Which decision best shows your judgment for this role?"
            adaptive_focus_mode = focus_mode
        return {
            "next_question": next_question,
            "evaluation": evaluation,
            "focus_area": focus,
            "focus_type": "behavioral" if "behavior" in adaptive_focus_mode else ("weak_area" if weak_areas else "general"),
            "adaptive_mode": adaptive_focus_mode,
            "new_difficulty": min(10, current_diff + 1) if score >= 8 else max(1, current_diff - 1) if score <= 4 else current_diff,
            "interviewer_signal": "I am looking for evidence, tradeoffs, and measurable outcomes.",
            "pressure_level": "high" if score >= 8 else "medium",
            "answer_expectation": "Answer in 5-10 lines with context, action, tradeoff, and result.",
        }

    ag_eval = create_evaluator()
    t_eval = create_evaluator_task(
        ag_eval,
        question,
        answer,
        conversation_history=conversation_history,
        focus_area=current_focus_area or focus_mode,
        interviewer_persona=interviewer_persona,
        resume_context=resume_context,
    )
    c_eval = Crew(agents=[ag_eval], tasks=[t_eval], verbose=False)
    raw_eval = getattr(c_eval.kickoff(), "raw", "").strip()
    # Checked against the schema; an unusable reply gets a labelled heuristic score instead of invented feedback.
    normalized_eval = evaluation_or_heuristic(raw_eval, answer, resume_context.get("skills"), current_focus_area)
    numeric_score = normalized_eval["score"]

    if numeric_score <= 4 and weak_areas:
        adaptive_focus_mode = "simplify_weak_area"
    elif numeric_score >= 8:
        adaptive_focus_mode = "increase_depth"
    else:
        adaptive_focus_mode = focus_mode

    def _run_followup():
        ag_f = create_followup_coach()
        t_f = create_followup_task(
            ag_f,
            role,
            question,
            answer,
            current_diff,
            weak_areas=weak_areas,
            resume_context=resume_context,
            section_scores=section_scores,
            focus_mode=adaptive_focus_mode,
            training_mode=training_mode,
            interviewer_persona=interviewer_persona,
            coach_memory=coach_memory,
            domain_focus=domain_focus,
            conversation_history=conversation_history,
            last_score=numeric_score,
            current_focus_area=current_focus_area or normalized_eval.get("next_focus", ""),
            phase_name=phase_name,
            phase_goal=phase_goal,
            phase_focus=phase_focus,
        )
        c_f = Crew(agents=[ag_f], tasks=[t_f], verbose=False)
        raw_f = getattr(c_f.kickoff(), "raw", "").strip()
        return extract_json(raw_f, "interview_followup") or {
            "question": "Let me stop you there. Give me one concrete example, the decision you made, and the result.",
            "focus_area": current_focus_area or (weak_areas[0] if weak_areas else "general depth"),
            "focus_type": "weak_area" if weak_areas else "general",
            "interviewer_signal": "I need a more specific answer now.",
            "pressure_level": "medium",
            "answer_expectation": "Answer in 5-10 lines with a real example, tradeoff, and outcome.",
        }

    def calculate_new_difficulty(current: int, score: int) -> int:
        if score >= 8:
            return min(10, current + 1)
        if score <= 4:
            return max(1, current - 1)
        return current

    try:
        followup_json = run_with_retries(_run_followup)
    except Exception as e:
        logger.warning("Followup question generation failed: %s; using a fixed follow-up.", type(e).__name__)
        focus = current_focus_area or (weak_areas[0] if weak_areas else "your recent work")
        followup_json = {
            "question": f"Can you give a specific, real example of how you handled {focus}: what you did, the "
                        "trade-off you faced and the result?",
            "focus_area": focus,
            "focus_type": "general",
        }

    new_diff = calculate_new_difficulty(current_diff, numeric_score)

    return {
        "evaluation": normalized_eval,
        "next_question": followup_json.get("question", "Can you explain that with a more specific example?"),
        "new_difficulty": new_diff,
        "focus_area": followup_json.get("focus_area", current_focus_area or (weak_areas[0] if weak_areas else "general")),
        "focus_type": followup_json.get("focus_type", "weak_area" if "weak" in adaptive_focus_mode else "general"),
        "adaptive_mode": adaptive_focus_mode,
        "interviewer_signal": followup_json.get("interviewer_signal", ""),
        "pressure_level": followup_json.get("pressure_level", "medium"),
        "answer_expectation": followup_json.get(
            "answer_expectation",
            "Answer in 5-10 lines with context, tradeoffs, and measurable outcome.",
        ),
    }
