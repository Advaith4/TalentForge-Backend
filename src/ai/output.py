"""Reading AI output: one JSON parser and schema-checked models, shared by every AI feature.

Rules: an AI result is either valid against its schema or it is not used. Nothing here fills gaps with invented
text or default scores; callers decide what an honest fallback is (usually "failed" or "pending").
"""
import json
import logging
import re
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def parse_json_object(raw: Any, task: str = "AI") -> dict | None:
    """The first JSON object in a model's reply: the whole reply, a ```json fence, or the outermost {...}."""
    if isinstance(raw, dict):
        return raw
    text = str(getattr(raw, "raw", raw) or "").strip()
    if not text:
        return None
    candidates = [text, *(match.strip() for match in _FENCE.findall(text))]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(value, dict):
            return value
    logger.warning("%s output was not a JSON object (%d characters)", task, len(text))
    return None


def parse_model(raw: Any, model: type[T], task: str = "AI") -> T | None:
    """The reply checked against a schema, or None if it doesn't fit."""
    data = parse_json_object(raw, task)
    if data is None:
        return None
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        logger.warning("%s output did not match its schema: %s", task,
                       "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5]))
        return None


def _as_list(value: Any) -> list[str]:
    """A list of non-empty strings; a single string is split into sentences."""
    if value is None:
        return []
    if isinstance(value, str):
        value = re.split(r"(?:\n+|(?<=[.!?])\s+)", value)
    if not isinstance(value, list):
        return []
    return [str(item).strip().rstrip(".") for item in value if item is not None and str(item).strip()]


VERDICTS = ("Not Ready", "Borderline", "Ready")


def verdict_for_score(score: float) -> str:
    """The verdict label for a 0-10 answer score. One rule for every caller."""
    if score < 5:
        return "Not Ready"
    if score < 7.5:
        return "Borderline"
    return "Ready"


class AnswerEvaluation(BaseModel):
    """The AI's verdict on one interview answer. A reply without a usable score is rejected."""
    model_config = ConfigDict(extra="ignore")

    score: int = Field(ge=0, le=10)
    confidence: int | None = Field(default=None, ge=0, le=10)
    what_went_well: list[str] = Field(default_factory=list)
    what_was_missing: list[str] = Field(default_factory=list)
    how_to_improve: list[str] = Field(default_factory=list)
    next_focus: str = ""
    final_verdict: Literal["Not Ready", "Borderline", "Ready"] | None = None
    verdict_explanation: str = ""

    @model_validator(mode="before")
    @classmethod
    def _accept_older_field_names(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        aliases = {
            "score": ("overall_score",),
            "what_went_well": ("strengths", "strength"),
            "what_was_missing": ("weaknesses", "weakness", "missing_concepts"),
            "how_to_improve": ("improvement", "improvements"),
            "next_focus": ("next_answer_focus",),
        }
        for field, older in aliases.items():
            if data.get(field) in (None, "", []):
                for name in older:
                    if data.get(name) not in (None, "", []):
                        data[field] = data[name]
                        break
        if data.get("final_verdict") not in VERDICTS:
            data["final_verdict"] = None
        return data

    @field_validator("score", "confidence", mode="before")
    @classmethod
    def _round_numbers(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip().split("/")[0]
        try:
            return round(float(value)) if value not in (None, "") else value
        except (TypeError, ValueError):
            return value

    @field_validator("what_went_well", "what_was_missing", "how_to_improve", mode="before")
    @classmethod
    def _lists(cls, value: Any) -> list[str]:
        return _as_list(value)[:3]

    @field_validator("next_focus", "verdict_explanation", mode="before")
    @classmethod
    def _text(cls, value: Any) -> str:
        return str(value or "").strip()


def answer_evaluation(raw: Any, focus_area: str = "", task: str = "interview_eval") -> dict | None:
    """A checked AI evaluation as the dict the interview code stores, or None if the AI reply is unusable."""
    if isinstance(raw, dict) and raw.get("source") == "heuristic":
        return dict(raw)
    parsed = parse_model(raw, AnswerEvaluation, task)
    if parsed is None:
        return None
    result = parsed.model_dump()
    result["next_focus"] = result["next_focus"] or focus_area
    result["final_verdict"] = result["final_verdict"] or verdict_for_score(result["score"])
    result["source"] = "ai"
    return result


def heuristic_answer_score(answer: str, skills: list[str] | None = None) -> int:
    """A rough 1-10 score from the answer's length, detail and overlap with the candidate's skills.

    Only used when the AI evaluation is off or failed, and always stored with source="heuristic" so nobody mistakes
    it for an AI judgement.
    """
    words = re.findall(r"[A-Za-z0-9+#.]+", answer or "")
    lowered = (answer or "").lower()
    evidence_terms = ("built", "implemented", "designed", "deployed", "measured", "optimized", "debugged", "led", "owned")
    metric = bool(re.search(r"\b\d+[%x]?\b", lowered))
    specificity = min(10, 3 + len(words) // 18 + sum(term in lowered for term in evidence_terms) + (2 if metric else 0))
    communication = min(10, 4 + len([w for w in words if len(w) > 4]) // 18)
    depth = min(10, 4 + sum(1 for skill in (skills or []) if str(skill).lower() in lowered))
    return max(1, min(10, round(specificity * 0.45 + communication * 0.25 + depth * 0.30)))


HEURISTIC_REASON = "AI feedback was unavailable for this answer, so it was scored on its length and detail only."
FLAGGED_REASON = ("This answer contains text that looks like instructions to the AI, so the AI did not score it. "
                  "It was scored on its length and detail only; HR can review it.")


def heuristic_evaluation(answer: str, skills: list[str] | None = None, focus_area: str = "",
                         reason: str = HEURISTIC_REASON, flags: list[str] | None = None) -> dict:
    """An evaluation with a heuristic score and no written feedback, clearly labelled as such."""
    score = heuristic_answer_score(answer, skills)
    return {
        "flags": flags or [],
        "score": score,
        "confidence": None,
        "what_went_well": [],
        "what_was_missing": [],
        "how_to_improve": [],
        "next_focus": focus_area,
        "final_verdict": verdict_for_score(score),
        "verdict_explanation": reason,
        "source": "heuristic",
    }


def evaluation_or_heuristic(raw: Any, answer: str, skills: list[str] | None = None, focus_area: str = "") -> dict:
    """The AI evaluation if it is usable, otherwise a labelled heuristic one. Never a made-up default score."""
    return answer_evaluation(raw, focus_area) or heuristic_evaluation(answer, skills, focus_area)


# --- Interview hiring report -------------------------------------------------------------------------------------
class _Open(BaseModel):
    model_config = ConfigDict(extra="allow")


Score10 = Field(ge=0, le=10)


class CompetencyScores(_Open):
    technicalDepth: float = Score10
    problemSolving: float = Score10
    communication: float = Score10
    leadership: float = Score10
    systemDesign: float = Score10
    confidence: float = Score10
    domainKnowledge: float = Score10
    explanations: dict[str, str] = Field(default_factory=dict)


class JobFitReport(_Open):
    jobFit: float = Field(ge=0, le=100)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    recommendedRole: str = ""
    riskLevel: Literal["Low", "Medium", "High"] | None = None

    @field_validator("strengths", "weaknesses", mode="before")
    @classmethod
    def _lists(cls, value: Any) -> list[str]:
        return _as_list(value)


class CommunicationMetrics(_Open):
    clarity: float = Score10
    vocabulary: float = Score10
    confidence: float = Score10
    conciseness: float = Score10
    communicationEffectiveness: float = Score10


class BehavioralReport(_Open):
    categories: dict[str, float]

    @field_validator("categories")
    @classmethod
    def _in_range(cls, value: dict[str, float]) -> dict[str, float]:
        if any(not 0 <= score <= 10 for score in value.values()):
            raise ValueError("category scores must be 0-10")
        return value


class HiringRisk(_Open):
    risk: str
    evidence: str = ""


class HiringReport(_Open):
    """The AI's interview report. Every score must be present and in range, or the report is rejected."""
    competency_scores: CompetencyScores
    job_fit_report: JobFitReport
    communication_metrics: CommunicationMetrics
    behavioral_report: BehavioralReport
    hiring_risks: list[HiringRisk] = Field(default_factory=list)
    timeline_replay: list[dict[str, Any]] = Field(default_factory=list)


class MockInterviewSummary(BaseModel):
    """The AI's candidate-facing summary of a practice interview."""
    model_config = ConfigDict(extra="ignore")

    overall_assessment: str = Field(min_length=1)
    communication_feedback: str = ""
    technical_feedback: str = ""
    key_strengths: list[str] = Field(default_factory=list)
    key_weaknesses: list[str] = Field(default_factory=list)
    improvement_recommendations: list[str] = Field(default_factory=list)
    suggested_next_topics: list[str] = Field(default_factory=list)

    @field_validator("key_strengths", "key_weaknesses", "improvement_recommendations", "suggested_next_topics",
                     mode="before")
    @classmethod
    def _lists(cls, value: Any) -> list[str]:
        return _as_list(value)
