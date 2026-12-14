import json
import logging
import os
import re
from typing import Any

from crewai import Crew

from agents.interview_coach import (
    create_evaluator,
    create_followup_coach,
    create_interview_coach,
    create_interviewer,
)
from tasks.interview_task import (
    create_evaluator_task,
    create_followup_task,
    create_interview_start_task,
    create_interview_task,
)

from .jobs import run_with_retries
from .runtime import extract_json

logger = logging.getLogger(__name__)


def _normalize_evaluation(raw_eval: Any, focus_area: str = "") -> dict:
    """Normalize evaluator output into the expected strict schema.
    This mirrors server-side normalization to keep crew-level logic consistent.
    """
    eval_obj: dict = {}
    if isinstance(raw_eval, str):
        try:
            eval_obj = json.loads(raw_eval)
        except Exception:
            m = re.search(r"\{.*\}", raw_eval or "", re.DOTALL)
            if m:
                try:
                    eval_obj = json.loads(m.group())
                except Exception:
                    eval_obj = {}
            else:
                eval_obj = {}
    elif isinstance(raw_eval, dict):
        eval_obj = dict(raw_eval)
    else:
        eval_obj = {}

    def _get_list(key, legacy_keys=()):
        for k in (key, *legacy_keys):
            v = eval_obj.get(k)
            if isinstance(v, list):
                return [str(x).strip() for x in v if x is not None and str(x).strip()]
            if isinstance(v, str) and v.strip():
                parts = [s.strip() for s in re.split(r"[\n\.]+", v) if s.strip()]
                if parts:
                    return parts
        return []

    try:
        score = int(eval_obj.get("score", eval_obj.get("overall_score", 5)))
    except Exception:
        score = 5
    score = max(0, min(10, score))

    try:
        confidence = int(eval_obj.get("confidence", round(score)))
    except Exception:
        confidence = max(0, min(10, int(score)))

    what_went_well = _get_list("what_went_well", ("strengths", "strength"))[:3]
    what_was_missing = _get_list("what_was_missing", ("weaknesses", "weakness", "missing_concepts"))[:3]
    how_to_improve = _get_list("how_to_improve", ("improvement", "improvements"))[:3]
    next_focus = str(eval_obj.get("next_focus", eval_obj.get("next_answer_focus", focus_area or "specific evidence")))
    final_verdict = eval_obj.get("final_verdict") or None
    verdict_explanation = str(eval_obj.get("verdict_explanation", ""))

    # Fill to minimum lengths with helpful, non-generic suggestions
    if len(what_went_well) < 3:
        fillers = [
            "Provided a direct attempt to answer the question",
            "Used domain-relevant terminology",
            "Outlined a concrete decision or step taken",
        ]
        for f in fillers:
            if len(what_went_well) >= 3:
                break
            if f not in what_went_well:
                what_went_well.append(f)

    if len(what_was_missing) < 3:
        fillers = [
            "Missing a concrete metric or measurable result",
            "Needed clearer tradeoffs or constraints",
            "Lacked precise ownership or role clarity",
        ]
        for f in fillers:
            if len(what_was_missing) >= 3:
                break
            if f not in what_was_missing:
                what_was_missing.append(f)

    if len(how_to_improve) < 3:
        if isinstance(eval_obj.get("how_to_improve"), str) and len(how_to_improve) < 3:
            parts = [s.strip() for s in re.split(r"[\n\.]+", eval_obj.get("how_to_improve")) if s.strip()]
            for p in parts:
                if len(how_to_improve) >= 3:
                    break
                how_to_improve.append(p)
        fillers = [
            "Use one concrete example with the decision and the result",
            "State the measurable outcome (metric or impact)",
            "Describe tradeoffs and why you chose that approach",
        ]
        for f in fillers:
            if len(how_to_improve) >= 3:
                break
            if f not in how_to_improve:
                how_to_improve.append(f)

    if final_verdict not in ("Not Ready", "Borderline", "Ready"):
        if score < 5:
            final_verdict = "Not Ready"
            verdict_explanation = verdict_explanation or "Solidify fundamentals and focus on weak-area drills before applying."
        elif score < 7.5:
            final_verdict = "Borderline"
            verdict_explanation = verdict_explanation or "Some strong answers but inconsistent; prioritize specificity and measurable outcomes."
        else:
            final_verdict = "Ready"
            verdict_explanation = verdict_explanation or "Consistent depth and clarity — you're approaching interview-ready quality."

    normalized = {
        "score": score,
        "confidence": confidence,
        "what_went_well": what_went_well,
        "what_was_missing": what_was_missing,
        "how_to_improve": how_to_improve,
        "next_focus": next_focus,
        "final_verdict": final_verdict,
        "verdict_explanation": verdict_explanation,
    }
    return normalized


def run_interview_crew(resume_content: str) -> dict:
    agent = create_interview_coach()
    task = create_interview_task(agent, resume_content)
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    result = crew.kickoff()
    raw = getattr(result, "raw", str(result)).strip()
    return extract_json(raw, "interview_crew") or {"questions": []}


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

    if os.getenv("INTERVIEW_USE_LLM_ANSWER_EVAL", "0").lower() not in ("1", "true", "yes"):
        words = re.findall(r"[A-Za-z0-9+#.]+", answer or "")
        answer_lower = (answer or "").lower()
        evidence_terms = ("built", "implemented", "designed", "deployed", "measured", "optimized", "debugged", "led", "owned")
        metric_signal = bool(re.search(r"\b\d+[%x]?\b", answer_lower))
        specificity = min(10, 3 + len(words) // 18 + sum(1 for term in evidence_terms if term in answer_lower) + (2 if metric_signal else 0))
        communication = min(10, 4 + len([w for w in words if len(w) > 4]) // 18)
        technical_depth = min(10, 4 + sum(1 for skill in (resume_context.get("skills") or []) if str(skill).lower() in answer_lower))
        score = max(1, min(10, round((specificity * 0.45) + (communication * 0.25) + (technical_depth * 0.30))))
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
            "evaluation": {
                "score": score,
                "confidence": 8 if len(words) >= 35 else 6,
                "what_went_well": [
                    "The answer addressed the question directly.",
                    "The response included role-relevant context.",
                    "The candidate gave enough signal to continue assessment." if len(words) >= 25 else "The answer was concise but needs more evidence.",
                ],
                "what_was_missing": [
                    "More measurable outcome evidence would strengthen the answer.",
                    "Tradeoffs and alternatives were not fully explained.",
                    "Personal ownership could be made more explicit.",
                ],
                "how_to_improve": [
                    "Add one metric or observable result.",
                    "Name the decision you personally made.",
                    "Explain the tradeoff, constraint, or failure mode.",
                ],
                "next_focus": focus,
                "final_verdict": "Ready" if score >= 8 else ("Borderline" if score >= 5 else "Not Ready"),
                "verdict_explanation": "Deterministic scoring used answer specificity, communication clarity, and resume-aligned technical signal.",
            },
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
    eval_json = extract_json(raw_eval, "interview_eval") or {
        "score": 5,
        "technical_depth": 5,
        "communication": 5,
        "specificity": 4,
        "structure": 5,
        "strengths": ["You stayed on topic."],
        "weaknesses": ["The answer needs more specifics."],
        "missing_concepts": ["Concrete example", "Tradeoff"],
        "improvement": "Answer again with one specific example, the decision you made, and the result you achieved.",
        "next_answer_focus": current_focus_area or (weak_areas[0] if weak_areas else "general depth"),
    }

    # Normalize evaluator output for consistent downstream logic
    normalized_eval = _normalize_evaluation(eval_json, current_focus_area)
    try:
        numeric_score = int(normalized_eval.get("score", 5))
    except (TypeError, ValueError):
        numeric_score = 5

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
        logger.warning("Followup question generation failed: %s; using fallback.", e)
        import random
        focus = current_focus_area or (weak_areas[0] if weak_areas else "your recent work")
        prompts = [
            f"Could you elaborate more on your experience with {focus}?",
            f"Can you provide a specific, real-world example of how you handled {focus}?",
            f"What was the biggest challenge you faced when dealing with {focus}?",
            f"Walk me through the technical decisions you made regarding {focus}."
        ]
        followup_json = {
            "question": random.choice(prompts),
            "focus_area": focus,
            "focus_type": "general"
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
