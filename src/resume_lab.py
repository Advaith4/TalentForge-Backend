import hashlib
import json
import logging
import re
from functools import cache, lru_cache
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from src.shared.time import utc_now_naive

logger = logging.getLogger(__name__)


SECTION_ALIASES = {
    "summary": {"summary", "profile", "objective", "professional summary", "career objective", "about"},
    "experience": {"experience", "work experience", "professional experience", "employment", "internship", "internships"},
    "projects": {"projects", "project experience", "academic projects", "personal projects"},
    "skills": {"skills", "technical skills", "core skills", "technologies", "tools", "tech stack"},
    "education": {"education", "academics", "academic background"},
    "certifications": {"certifications", "certificates", "achievements", "awards"},
}

ACTION_VERBS = {
    "built", "developed", "designed", "implemented", "created", "led", "owned", "optimized",
    "automated", "deployed", "improved", "integrated", "analyzed", "delivered", "launched",
    "managed", "reduced", "increased", "trained", "tested", "maintained", "configured",
}

WEAK_STARTS = (
    "worked on", "responsible for", "helped with", "helped", "did", "made", "handled",
    "involved in", "participated in", "was part of", "used",
)

COMMON_SKILLS = {
    "python", "java", "javascript", "typescript", "react", "node", "fastapi", "flask",
    "django", "sql", "mysql", "postgresql", "mongodb", "firebase", "flutter", "dart",
    "android", "ios", "aws", "docker", "kubernetes", "git", "linux", "machine learning",
    "deep learning", "nlp", "llm", "rag", "tensorflow", "pytorch", "html", "css",
    "tailwind", "bootstrap", "rest api", "graphql", "supabase", "figma",
}

SEGMENT_ACRONYMS = {
    "ai": "AI",
    "api": "API",
    "apis": "APIs",
    "aws": "AWS",
    "css": "CSS",
    "cv": "CV",
    "db": "DB",
    "gpa": "GPA",
    "html": "HTML",
    "ios": "iOS",
    "java": "Java",
    "js": "JS",
    "json": "JSON",
    "llm": "LLM",
    "ml": "ML",
    "nlp": "NLP",
    "oop": "OOP",
    "python": "Python",
    "rag": "RAG",
    "react": "React",
    "rest": "REST",
    "sql": "SQL",
    "ui": "UI",
    "ux": "UX",
}

EXTRA_RESUME_WORDS = {
    "a", "ability", "able", "about", "across", "agent", "agents", "analysis", "analyzer", "analyzers",
    "add", "and", "app", "apps", "application", "applications", "architected", "architecture", "automation",
    "backend", "based", "best", "build", "building", "candidate", "chatbot", "chatbots", "clear",
    "client", "clients", "cloud", "clean", "code", "coding", "collaboration", "collaborative", "computer", "confidence",
    "coursework", "current", "data", "database", "databases", "debugging", "decision", "deep",
    "deliver", "delivery", "demonstrated", "design", "designed", "developer", "developers", "development",
    "detected", "driven", "education", "efficient", "engineer", "engineering", "experience", "fast", "feedback",
    "final", "focus", "focused", "for", "foundation", "foundations", "framework", "frameworks", "frontend", "functional",
    "functionalities", "general", "generative", "growth", "impact", "improved", "improvement", "in",
    "integrate", "integrated", "intelligence", "intelligent", "intern", "internship", "job", "jobs",
    "keyword", "keywords",
    "knowledge", "language", "large", "learning", "maintainable", "management", "metrics", "model",
    "models", "multi", "of", "on", "or", "platform", "platforms", "portfolio", "possesses", "problem", "problems",
    "problem-solving", "process", "product", "profile", "programming", "project", "projects", "quality",
    "readable", "real", "recruiter", "resume", "role", "scalable", "science", "search", "second",
    "section", "skills", "skilled", "software", "solutions", "solving", "stack", "storytelling", "strategic", "strong",
    "strongest", "student", "students", "structure", "structures", "summary", "system", "systems", "technical",
    "technology", "technologies", "test", "testing", "the", "third", "to", "tools", "using", "web", "which", "with",
    "work", "worked", "working", "workflow", "year", "your",
}


def _build_resume_word_lexicon() -> frozenset[str]:
    words: set[str] = set(EXTRA_RESUME_WORDS) | set(SEGMENT_ACRONYMS)

    for aliases in SECTION_ALIASES.values():
        for alias in aliases:
            for part in re.split(r"[\s/&+_-]+", alias.lower()):
                cleaned = re.sub(r"[^a-z0-9]", "", part)
                if cleaned:
                    words.add(cleaned)

    for group in (ACTION_VERBS, COMMON_SKILLS):
        for item in group:
            for part in re.split(r"[\s/&+_-]+", str(item).lower()):
                cleaned = re.sub(r"[^a-z0-9]", "", part)
                if cleaned:
                    words.add(cleaned)

    return frozenset(word for word in words if word)


RESUME_WORD_LEXICON = _build_resume_word_lexicon()
MAX_SEGMENT_WORD_LEN = max(len(word) for word in RESUME_WORD_LEXICON)
LONG_ALPHA_RUN_RE = re.compile(r"[A-Za-z]{8,}")
CHARACTER_SPACED_TOKEN_RE = re.compile(r"^[A-Za-z0-9&/(),.;:+-]$")
COMPACT_TERM_FIXES = (
    (re.compile(r"\bFast API\b"), "FastAPI"),
    (re.compile(r"\bJava Script\b"), "JavaScript"),
    (re.compile(r"\bType Script\b"), "TypeScript"),
    (re.compile(r"\bNode JS\b"), "Node.js"),
    (re.compile(r"\bNext JS\b"), "Next.js"),
)


class ResumeBreakdown(BaseModel):
    impact: int = Field(ge=0, le=100)
    clarity: int = Field(ge=0, le=100)
    structure: int = Field(ge=0, le=100)
    ats: int = Field(ge=0, le=100)


class ResumeIssue(BaseModel):
    id: str = ""
    original: str
    problem: str
    improved: str
    action_type: Literal["replace", "manual"] = "replace"
    severity: Literal["high", "medium", "low"] = "medium"
    category: str = "clarity"
    status: Literal["open", "applied", "missing"] = "open"
    insight: str = ""
    guidance: str = ""
    evidence_needed: list[str] = Field(default_factory=list)


class ResumeSectionAnalysis(BaseModel):
    section: str
    issues: list[ResumeIssue] = Field(default_factory=list)


class SummaryFeedback(BaseModel):
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    priority_fixes: list[str] = Field(default_factory=list)


class ResumeAnalysisResult(BaseModel):
    score: int = Field(ge=0, le=100)
    breakdown: ResumeBreakdown
    sections: list[ResumeSectionAnalysis] = Field(default_factory=list)
    summary_feedback: SummaryFeedback


RESUME_ANALYSIS_JSON_SCHEMA = ResumeAnalysisResult.model_json_schema()


def clean_resume_text(text: str) -> str:
    """Normalize PDF text while preserving line breaks for section parsing."""
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\x09\x0A\x0D\x20-\x7E]", " ", text)
    text = repair_resume_text_spacing(text)
    text = re.sub(r"[ \t]+", " ", text)

    lines = []
    previous_blank = False
    for line in text.split("\n"):
        cleaned = line.strip()
        if not cleaned:
            if not previous_blank:
                lines.append("")
            previous_blank = True
            continue
        lines.append(cleaned)
        previous_blank = False

    return "\n".join(lines).strip()


def repair_resume_text_spacing(text: str) -> str:
    """
    Repair common PDF extraction failures where spaces disappear between words.
    Keeps line breaks intact while splitting CamelCase and long glued word runs.
    """
    if not text:
        return ""

    repaired_lines: list[str] = []
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = _collapse_character_spaced_line(raw_line)
        line = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", line)
        line = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", line)
        line = re.sub(r"(?<=[,;:])(?=[A-Za-z0-9])", " ", line)
        line = re.sub(r"(?<=[.!?])(?=[A-Z])", " ", line)
        line = re.sub(r"/(?=[A-Za-z]{8,})", "/ ", line)
        line = LONG_ALPHA_RUN_RE.sub(lambda match: _segment_alpha_run(match.group(0)), line)
        for pattern, replacement in COMPACT_TERM_FIXES:
            line = pattern.sub(replacement, line)
        line = re.sub(r"[ \t]{2,}", " ", line)
        repaired_lines.append(line)

    return "\n".join(repaired_lines)


def _collapse_character_spaced_line(line: str) -> str:
    tokens = line.split()
    if len(tokens) < 6:
        return line

    character_tokens = sum(1 for token in tokens if CHARACTER_SPACED_TOKEN_RE.fullmatch(token))
    if character_tokens / len(tokens) < 0.65:
        return line

    return "".join(tokens)


def _segment_alpha_run(token: str) -> str:
    lowered = token.lower()
    if len(lowered) < 8 or lowered in RESUME_WORD_LEXICON:
        return token

    parts = _fully_segment_alpha_run(lowered)
    if not parts or len(parts) < 2:
        return token

    return _restore_segment_case(parts, token)


@lru_cache(maxsize=2048)
def _fully_segment_alpha_run(lowered: str) -> tuple[str, ...] | None:
    n = len(lowered)

    @cache
    def solve(index: int) -> tuple[int, tuple[str, ...]] | None:
        if index == n:
            return (0, ())

        best: tuple[int, tuple[str, ...]] | None = None
        max_end = min(n, index + MAX_SEGMENT_WORD_LEN)
        for end in range(max_end, index, -1):
            word = lowered[index:end]
            if word not in RESUME_WORD_LEXICON:
                continue
            tail = solve(end)
            if tail is None:
                continue
            score = len(word) * len(word) + tail[0]
            if best is None or score > best[0]:
                best = (score, (word, *tail[1]))

        return best

    result = solve(0)
    return result[1] if result else None


def _restore_segment_case(parts: tuple[str, ...], original: str) -> str:
    restored: list[str] = []
    original_is_upper = original.isupper()

    for index, part in enumerate(parts):
        if part in SEGMENT_ACRONYMS:
            word = SEGMENT_ACRONYMS[part]
        elif original_is_upper:
            word = part.upper()
        elif index == 0 and original[:1].isupper():
            word = part.capitalize()
        else:
            word = part
        restored.append(word)

    return " ".join(restored)


def parse_resume(resume_text: str) -> dict[str, Any]:
    """
    Extract structured resume sections from raw text.

    Returns:
        {
            "summary": "...",
            "experience": ["bullet", ...],
            "projects": ["bullet", ...],
            "skills": ["Python", ...],
            "education": [...],
            "certifications": [...],
            "other": [...]
        }
    """
    cleaned = clean_resume_text(resume_text)
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    sections: dict[str, Any] = {
        "summary": "",
        "experience": [],
        "projects": [],
        "skills": [],
        "education": [],
        "certifications": [],
        "other": [],
    }

    current = "summary"
    summary_lines: list[str] = []

    for line in lines:
        section = _detect_section_heading(line)
        if section:
            current = section
            continue

        if _looks_like_contact_line(line):
            continue

        if current == "skills":
            sections["skills"].extend(_split_skills(line))
            continue

        if current == "summary":
            if len(summary_lines) < 4 and len(line) > 12:
                summary_lines.append(_strip_bullet(line))
            else:
                sections["other"].append(_strip_bullet(line))
            continue

        if current in {"experience", "projects"}:
            bullet = _strip_bullet(line)
            if _is_resume_bullet(line, current) or len(bullet) > 18:
                sections[current].append(bullet)
            continue

        if current in {"education", "certifications"}:
            sections[current].append(_strip_bullet(line))
        else:
            sections["other"].append(_strip_bullet(line))

    sections["summary"] = " ".join(summary_lines).strip()

    if not sections["summary"]:
        sections["summary"] = _fallback_summary(lines)

    if not sections["skills"]:
        sections["skills"] = _extract_skills_from_text(cleaned)

    sections["skills"] = _dedupe([s for s in sections["skills"] if len(s) > 1])
    for key in ("experience", "projects", "education", "certifications", "other"):
        sections[key] = _dedupe([item for item in sections[key] if len(item) > 3])

    return sections


def analyze_resume(resume_text: str, target_role: str = "") -> dict[str, Any]:
    """
    Run the LLM analysis and validate/repair the result.
    Falls back to deterministic analysis if the model returns invalid JSON.
    """
    parsed = parse_resume(resume_text)
    llm_payload: dict[str, Any] | None = None

    try:
        from src.ai.orchestration.resume import run_resume_analyzer

        llm_payload = run_resume_analyzer(resume_text, target_role)
    except Exception as exc:
        logger.warning("run_resume_analyzer failed, falling back. Error: %s", exc, exc_info=True)
        llm_payload = None

    analysis = validate_resume_analysis(llm_payload, resume_text, parsed)
    return {
        "score": analysis["score"],
        "breakdown": analysis["breakdown"],
        "sections": analysis["sections"],
        "summary_feedback": analysis.get("summary_feedback", {}),
        # "llm": all AI; "partial": AI score with rule-based section feedback; "fallback": rule-based only.
        "source": analysis.get("_source", "fallback"),
    }


def rescore_resume(resume_text: str, target_role: str = "") -> dict[str, Any]:
    return analyze_resume(resume_text, target_role)


def validate_resume_analysis(
    payload: Any,
    resume_text: str,
    parsed_resume: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate LLM output, repair shape where possible, and drop non-grounded issues."""
    parsed_resume = parsed_resume or parse_resume(resume_text)
    data = _coerce_payload_to_dict(payload)
    if not data:
        return _fallback_analysis(resume_text, parsed_resume, source="fallback")

    normalized = _normalize_analysis_shape(data, resume_text, parsed_resume)

    try:
        validated = ResumeAnalysisResult.model_validate(normalized).model_dump()
    except ValidationError as exc:
        logger.warning("Resume analysis validation failed (%d errors)", len(exc.errors()))
        return _fallback_analysis(resume_text, parsed_resume, source="fallback")

    has_issues = any(section["issues"] for section in validated["sections"])
    if not has_issues:
        fallback = _fallback_analysis(resume_text, parsed_resume, source="fallback")
        if validated["score"] > 0:
            fallback["score"] = validated["score"]
            fallback["breakdown"] = validated["breakdown"]
            fallback["_source"] = "partial"
        return fallback

    validated["_source"] = "llm"
    return validated


def apply_fix(
    current_resume: str,
    issue: dict[str, Any],
    applied_fixes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Replace the issue's exact original text with the improved version."""
    applied_fixes = list(applied_fixes or [])
    issue_id = issue.get("id") or _issue_id(issue.get("section", "resume"), issue.get("original", ""), issue.get("improved", ""))

    if issue.get("action_type") == "manual":
        return {
            "applied": False,
            "status": "open",
            "current_resume": current_resume,
            "applied_fixes": applied_fixes,
            "message": "This recommendation needs your verified details. Open Edit Mode and add only facts you can prove.",
        }

    if any(item.get("issue_id") == issue_id for item in applied_fixes):
        return {
            "applied": False,
            "status": "applied",
            "current_resume": current_resume,
            "applied_fixes": applied_fixes,
            "message": "This fix was already applied.",
        }

    original = str(issue.get("original", "")).strip()
    improved = str(issue.get("improved", "")).strip()
    if not original or not improved:
        return {
            "applied": False,
            "status": "missing",
            "current_resume": current_resume,
            "applied_fixes": applied_fixes,
            "message": "Fix is missing original or improved text.",
        }

    if original not in current_resume:
        return {
            "applied": False,
            "status": "missing",
            "current_resume": current_resume,
            "applied_fixes": applied_fixes,
            "message": "Original text was not found. It may already have been edited.",
        }

    updated_resume = current_resume.replace(original, improved, 1)
    applied_fixes.append(
        {
            "issue_id": issue_id,
            "section": issue.get("section", "resume"),
            "original": original,
            "improved": improved,
            "applied_at": utc_now_naive().isoformat(),
        }
    )

    return {
        "applied": True,
        "status": "applied",
        "current_resume": updated_resume,
        "applied_fixes": applied_fixes,
        "message": "Fix applied.",
    }


def apply_top_fixes(
    current_resume: str,
    analysis: dict[str, Any],
    applied_fixes: list[dict[str, Any]] | None = None,
    limit: int = 3,
) -> dict[str, Any]:
    applied_fixes = list(applied_fixes or [])
    applied: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    issues = flatten_issues(analysis)
    issues.sort(key=lambda issue: {"high": 0, "medium": 1, "low": 2}.get(issue.get("severity", "medium"), 1))

    updated_resume = current_resume
    for issue in issues[: max(1, min(limit, 10))]:
        result = apply_fix(updated_resume, issue, applied_fixes)
        updated_resume = result["current_resume"]
        applied_fixes = result["applied_fixes"]
        if result["applied"]:
            applied.append(issue)
        else:
            skipped.append({**issue, "message": result["message"]})

    return {
        "current_resume": updated_resume,
        "applied_fixes": applied_fixes,
        "applied": applied,
        "skipped": skipped,
    }


def flatten_issues(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for section in analysis.get("sections", []) or []:
        section_name = section.get("section", "resume")
        for issue in section.get("issues", []) or []:
            issues.append({**issue, "section": section_name})
    return issues


def mark_issue_status(analysis: dict[str, Any], issue_id: str, status: str) -> dict[str, Any]:
    copied = json.loads(json.dumps(analysis or {}))
    for section in copied.get("sections", []) or []:
        for issue in section.get("issues", []) or []:
            if issue.get("id") == issue_id:
                issue["status"] = status
    return copied


def find_issue(analysis: dict[str, Any], issue_id: str) -> dict[str, Any] | None:
    for issue in flatten_issues(analysis):
        if issue.get("id") == issue_id:
            return issue
    return None


def load_json_field(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return default


def dumps_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True)


def _coerce_payload_to_dict(payload: Any) -> dict[str, Any] | None:
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, str):
        return extract_json_object(payload)
    return None


def extract_json_object(raw: str) -> dict[str, Any] | None:
    if not raw:
        return None

    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    for candidate in (cleaned, _extract_braced_block(cleaned)):
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            repaired = _repair_json(candidate)
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                continue

    return None


def _extract_braced_block(text: str) -> str | None:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    return text[start : end + 1]


def _repair_json(text: str) -> str:
    repaired = text.strip()
    repaired = repaired.replace("\u201c", '"').replace("\u201d", '"').replace("\u2019", "'")
    repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
    open_braces = repaired.count("{") - repaired.count("}")
    open_brackets = repaired.count("[") - repaired.count("]")
    if open_brackets > 0:
        repaired += "]" * open_brackets
    if open_braces > 0:
        repaired += "}" * open_braces
    return repaired


def _normalize_analysis_shape(
    data: dict[str, Any],
    resume_text: str,
    parsed_resume: dict[str, Any],
) -> dict[str, Any]:
    score = _clamp_int(data.get("score"), default=_fallback_score(parsed_resume))
    breakdown_data = data.get("breakdown") if isinstance(data.get("breakdown"), dict) else {}
    breakdown = {
        "impact": _clamp_int(breakdown_data.get("impact"), default=max(0, score - 10)),
        "clarity": _clamp_int(breakdown_data.get("clarity"), default=score),
        "structure": _clamp_int(breakdown_data.get("structure"), default=min(100, score + 5)),
        "ats": _clamp_int(breakdown_data.get("ats"), default=score),
    }

    normalized_sections = _normalize_sections(data, resume_text, parsed_resume)
    summary_feedback = _normalize_summary_feedback(data.get("summary_feedback"), normalized_sections, score)

    return {
        "score": score,
        "breakdown": breakdown,
        "sections": normalized_sections,
        "summary_feedback": summary_feedback,
    }


def _normalize_sections(
    data: dict[str, Any],
    resume_text: str,
    parsed_resume: dict[str, Any],
) -> list[dict[str, Any]]:
    raw_sections = data.get("sections")
    if not isinstance(raw_sections, list):
        raw_issues = data.get("issues", [])
        raw_sections = [{"section": "resume", "issues": raw_issues if isinstance(raw_issues, list) else []}]

    sections: list[dict[str, Any]] = []
    seen: set[str] = set()

    for raw_section in raw_sections:
        if not isinstance(raw_section, dict):
            continue
        section_name = _normalize_section_name(raw_section.get("section", "resume"))
        raw_issues = raw_section.get("issues", [])
        if not isinstance(raw_issues, list):
            raw_issues = []

        issues: list[dict[str, Any]] = []
        for item in raw_issues:
            issue = _normalize_issue(item, section_name, resume_text, parsed_resume)
            if not issue:
                continue
            dedupe_key = issue["original"].lower()
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            issues.append(issue)

        sections.append({"section": section_name, "issues": issues})

    for key in ("summary", "experience", "projects", "skills"):
        if not any(section["section"] == key for section in sections):
            sections.append({"section": key, "issues": []})

    return sections


def _normalize_issue(
    item: Any,
    section_name: str,
    resume_text: str,
    parsed_resume: dict[str, Any],
) -> dict[str, Any] | None:
    if isinstance(item, str):
        original = _find_best_original(item, parsed_resume)
        if not original:
            return None
        problem = item
        improved = _rewrite_bullet(original)
    elif isinstance(item, dict):
        original = str(item.get("original", "")).strip()
        problem = str(item.get("problem", "")).strip()
        improved = str(item.get("improved", "")).strip()
        if original not in resume_text:
            original = _find_best_original(original or problem, parsed_resume) or ""
    else:
        return None

    if not original or original not in resume_text:
        return None

    improved = improved or _rewrite_bullet(original)
    if not improved or improved.strip().lower() == original.strip().lower():
        improved = _rewrite_bullet(original)

    severity = str(item.get("severity", "medium")).lower() if isinstance(item, dict) else "medium"
    if severity not in {"high", "medium", "low"}:
        severity = "medium"

    category = str(item.get("category", "clarity")).strip().lower() if isinstance(item, dict) else "clarity"
    guarded = _truth_guard_issue(
        original=original,
        improved=improved,
        problem=problem or _problem_for_bullet(original),
        section_name=section_name,
        resume_text=resume_text,
        category=category or "clarity",
        severity=severity,
    )
    issue = {
        "id": str(item.get("id") or _issue_id(section_name, original, guarded["improved"])) if isinstance(item, dict) else _issue_id(section_name, original, guarded["improved"]),
        "original": original,
        "problem": guarded["problem"],
        "improved": guarded["improved"],
        "action_type": guarded["action_type"],
        "severity": guarded["severity"],
        "category": guarded["category"],
        "status": "open",
        "insight": guarded["insight"],
        "guidance": guarded["guidance"],
        "evidence_needed": guarded["evidence_needed"],
    }
    return issue


def _truth_guard_issue(
    *,
    original: str,
    improved: str,
    problem: str,
    section_name: str,
    resume_text: str,
    category: str,
    severity: str,
) -> dict[str, Any]:
    original_clean = _strip_bullet(original).strip()
    improved_clean = _strip_bullet(improved).strip()
    problem_clean = problem.strip() or _problem_for_bullet(original_clean)
    evidence_needed = _evidence_needed_for_problem(problem_clean, original_clean, section_name)
    invented = _looks_invented(original_clean, improved_clean, resume_text)
    needs_evidence = bool(evidence_needed) or invented

    if needs_evidence:
        guarded_problem = problem_clean
        if invented and not evidence_needed:
            guarded_problem = (
                f"{problem_clean} The suggested rewrite appeared to add unverified facts, so Jobify converted it into a manual evidence check."
            )
        return {
            "problem": guarded_problem,
            "improved": _manual_guidance_text(original_clean, evidence_needed, section_name),
            "action_type": "manual",
            "severity": "high" if severity == "high" or invented else severity,
            "category": _category_for_problem(problem_clean, category),
            "insight": _insight_for_problem(problem_clean, original_clean, section_name),
            "guidance": "Do not paste fabricated numbers or outcomes. Add a detail only if you can defend it in an interview.",
            "evidence_needed": evidence_needed or ["verified scope", "tools actually used", "real outcome"],
        }

    safe_rewrite = _safe_rewrite(original_clean)
    if safe_rewrite.strip().lower() == original_clean.strip().lower():
        safe_rewrite = improved_clean

    return {
        "problem": problem_clean,
        "improved": safe_rewrite.rstrip(".") + ".",
        "action_type": "replace",
        "severity": severity,
        "category": _category_for_problem(problem_clean, category),
        "insight": _insight_for_problem(problem_clean, original_clean, section_name),
        "guidance": "Safe wording polish only; no new facts were added.",
        "evidence_needed": [],
    }


def _looks_invented(original: str, improved: str, resume_text: str) -> bool:
    if not improved:
        return True

    original_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", original))
    improved_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", improved))
    if improved_numbers - original_numbers:
        return True

    original_lower = original.lower()
    improved_lower = improved.lower()
    resume_lower = resume_text.lower()
    result_claims = (
        "reduced", "increased", "boosted", "improved", "accelerated", "saved",
        "generated", "grew", "cut", "raised", "lowered", "drove",
    )
    if any(word in improved_lower and word not in original_lower for word in result_claims):
        if not re.search(r"\b(result|outcome|impact|improved|reduced|increased|saved|optimized)\b", original_lower):
            return True

    improved_terms = _meaningful_terms(improved)
    original_resume_terms = _meaningful_terms(f"{original} {resume_text}")
    new_terms = improved_terms - original_resume_terms
    if len(new_terms) >= 3:
        return True

    return False


def _meaningful_terms(text: str) -> set[str]:
    words = {
        word.lower()
        for word in re.findall(r"[A-Za-z][A-Za-z0-9+.#-]{2,}", text)
        if len(word) >= 4
    }
    stop = RESUME_WORD_LEXICON | {
        "using", "with", "from", "that", "this", "into", "across", "through",
        "within", "while", "their", "your", "candidate", "resume",
    }
    return {word for word in words if word not in stop}


def _evidence_needed_for_problem(problem: str, original: str, section_name: str) -> list[str]:
    text = f"{problem} {original}".lower()
    needed: list[str] = []
    if re.search(r"metric|measurable|quant|scope|impact|outcome|result|scale", text):
        needed.extend(["verified scope", "measurable result if available", "what changed after the work"])
    if re.search(r"tool|technology|keyword|ats|stack|skill", text):
        needed.append("tools or skills you actually used")
    if re.search(r"ownership|role|responsibil|contribution|vague", text):
        needed.append("your exact responsibility")
    if section_name == "summary":
        needed.extend(["target role", "two verified strengths", "one real project/domain proof"])
    if section_name == "skills":
        needed.append("only technologies you have used in coursework, projects, internships, or work")
    return _dedupe(needed)[:5]


def _manual_guidance_text(original: str, evidence_needed: list[str], section_name: str) -> str:
    evidence = ", ".join(evidence_needed[:4]) if evidence_needed else "verified scope, tools, and outcome"
    if section_name == "summary":
        return (
            "Manual rewrite: Write 2-3 lines with your target role, verified strengths, and one real proof point. "
            f"Use only facts from your experience. Evidence to add: {evidence}."
        )
    if section_name == "skills":
        return (
            "Manual edit: Add a Skills section grouped by real tools you can discuss. "
            f"Evidence to add: {evidence}."
        )
    return (
        f"Manual edit needed: keep the original claim, then add only verified detail ({evidence}). "
        "If you do not have a number, describe scope honestly, such as module, feature, user group, team size, or outcome observed."
    )


def _insight_for_problem(problem: str, original: str, section_name: str) -> str:
    problem_lower = problem.lower()
    if "measurable" in problem_lower or "impact" in problem_lower or "metric" in problem_lower:
        return "Recruiters can see the task, but not the weight of the work. The fix is evidence, not decoration."
    if "weak opening" in problem_lower:
        return "The first verb undersells the contribution, so the line reads passive during a quick scan."
    if "too short" in problem_lower:
        return "The line is too thin to prove context, ownership, or outcome."
    if "too long" in problem_lower:
        return "The line asks the reader to hold too much at once; split the idea so the strongest evidence is visible."
    if section_name == "summary":
        return "The summary should position you quickly; vague summaries are usually skipped."
    if section_name == "skills":
        return "A skills section helps ATS matching only when it contains real, defensible keywords."
    return "This line can be clearer without changing the underlying facts."


def _category_for_problem(problem: str, fallback: str) -> str:
    lowered = problem.lower()
    if re.search(r"metric|measurable|impact|outcome|result|scale", lowered):
        return "impact"
    if re.search(r"ats|keyword|skill|tool|technology", lowered):
        return "ats"
    if re.search(r"too long|too short|structure|split", lowered):
        return "structure"
    return fallback or "clarity"


def _normalize_summary_feedback(value: Any, sections: list[dict[str, Any]], score: int) -> dict[str, list[str]]:
    if isinstance(value, dict):
        return {
            "strengths": _string_list(value.get("strengths")) or _default_strengths(score),
            "weaknesses": _string_list(value.get("weaknesses")) or _weaknesses_from_sections(sections),
            "priority_fixes": _string_list(value.get("priority_fixes")) or _priority_from_sections(sections),
        }

    return {
        "strengths": _default_strengths(score),
        "weaknesses": _weaknesses_from_sections(sections),
        "priority_fixes": _priority_from_sections(sections),
    }


def _fallback_analysis(resume_text: str, parsed_resume: dict[str, Any], source: str) -> dict[str, Any]:
    issues_by_section: dict[str, list[dict[str, Any]]] = {
        "summary": [],
        "experience": [],
        "projects": [],
        "skills": [],
    }

    for section_name in ("experience", "projects"):
        for bullet in parsed_resume.get(section_name, [])[:8]:
            problems = _detect_bullet_problems(bullet)
            if not problems:
                continue
            guarded = _truth_guard_issue(
                original=bullet,
                improved=_rewrite_bullet(bullet),
                problem="; ".join(problems),
                section_name=section_name,
                resume_text=resume_text,
                category="impact",
                severity="high" if "measurable" in " ".join(problems).lower() else "medium",
            )
            if guarded["action_type"] == "replace" and guarded["improved"] == bullet:
                continue
            issues_by_section[section_name].append(
                {
                    "id": _issue_id(section_name, bullet, guarded["improved"]),
                    "original": bullet,
                    "problem": guarded["problem"],
                    "improved": guarded["improved"],
                    "action_type": guarded["action_type"],
                    "severity": guarded["severity"],
                    "category": guarded["category"],
                    "status": "open",
                    "insight": guarded["insight"],
                    "guidance": guarded["guidance"],
                    "evidence_needed": guarded["evidence_needed"],
                }
            )

    summary = parsed_resume.get("summary", "")
    if summary and len(summary.split()) < 18:
        improved = _rewrite_summary(summary)
        guarded = _truth_guard_issue(
            original=summary,
            improved=improved,
            problem="Summary is too short to communicate target role, verified strengths, and proof.",
            section_name="summary",
            resume_text=resume_text,
            category="clarity",
            severity="medium",
        )
        issues_by_section["summary"].append(
            {
                "id": _issue_id("summary", summary, guarded["improved"]),
                "original": summary,
                "problem": guarded["problem"],
                "improved": guarded["improved"],
                "action_type": guarded["action_type"],
                "severity": guarded["severity"],
                "category": guarded["category"],
                "status": "open",
                "insight": guarded["insight"],
                "guidance": guarded["guidance"],
                "evidence_needed": guarded["evidence_needed"],
            }
        )

    if not parsed_resume.get("skills"):
        first_line = _fallback_summary(clean_resume_text(resume_text).splitlines())
        if first_line:
            issues_by_section["skills"].append(
                {
                    "id": _issue_id("skills", first_line, "manual-skills"),
                    "original": first_line,
                    "problem": "No clear skills section was detected, which can reduce ATS keyword matching. Add only tools you have actually used.",
                    "improved": _manual_guidance_text(first_line, _evidence_needed_for_problem("skills ats tools", first_line, "skills"), "skills"),
                    "action_type": "manual",
                    "severity": "high",
                    "category": "ats",
                    "status": "open",
                    "insight": _insight_for_problem("skills ats tools", first_line, "skills"),
                    "guidance": "Do not add trendy keywords unless you can explain where you used them.",
                    "evidence_needed": _evidence_needed_for_problem("skills ats tools", first_line, "skills"),
                }
            )

    score = _fallback_score(parsed_resume)
    breakdown = _fallback_breakdown(parsed_resume, issues_by_section)
    sections = [{"section": key, "issues": value} for key, value in issues_by_section.items()]

    return {
        "score": score,
        "breakdown": breakdown,
        "sections": sections,
        "summary_feedback": {
            "strengths": _default_strengths(score),
            "weaknesses": _weaknesses_from_sections(sections),
            "priority_fixes": _priority_from_sections(sections),
        },
        "_source": source,
    }


def _detect_section_heading(line: str) -> str | None:
    normalized = _normalize_heading(line)
    if not normalized or len(normalized) > 45:
        return None
    for section, aliases in SECTION_ALIASES.items():
        if normalized in aliases:
            return section
    return None


def _normalize_heading(line: str) -> str:
    normalized = re.sub(r"[^a-zA-Z /&+-]", "", line).strip().lower()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def _strip_bullet(line: str) -> str:
    return re.sub(r"^\s*[-*•\u2022\u25E6\u25AA\u2013\u2014]+\s*", "", line).strip()


def _is_resume_bullet(line: str, section: str) -> bool:
    stripped = _strip_bullet(line)
    first_word = stripped.split(" ", 1)[0].lower() if stripped else ""
    return (
        bool(re.match(r"^\s*[-*•\u2022\u25E6\u25AA\u2013\u2014]", line))
        or first_word in ACTION_VERBS
        or section in {"experience", "projects"} and len(stripped) > 28
    )


def _looks_like_contact_line(line: str) -> bool:
    lowered = line.lower()
    return bool(re.search(r"\b[\w.-]+@[\w.-]+\.\w+\b", lowered)) or "linkedin.com" in lowered or "github.com" in lowered


def _split_skills(line: str) -> list[str]:
    line = _strip_bullet(line)
    if ":" in line and len(line.split(":", 1)[0]) < 28:
        line = line.split(":", 1)[1]
    return [part.strip(" .;|") for part in re.split(r"[,|;/]", line) if part.strip(" .;|")]


def _extract_skills_from_text(text: str) -> list[str]:
    lowered = text.lower()
    found = [skill for skill in sorted(COMMON_SKILLS) if re.search(rf"\b{re.escape(skill)}\b", lowered)]
    return [skill.upper() if skill in {"sql", "aws", "llm", "rag"} else skill.title() for skill in found]


def _fallback_summary(lines: list[str]) -> str:
    for line in lines:
        stripped = _strip_bullet(line)
        if len(stripped) > 25 and not _detect_section_heading(stripped) and not _looks_like_contact_line(stripped):
            return stripped
    return ""


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        key = re.sub(r"\s+", " ", item).strip().lower()
        if key and key not in seen:
            seen.add(key)
            result.append(item.strip())
    return result


def _detect_bullet_problems(bullet: str) -> list[str]:
    problems: list[str] = []
    lowered = bullet.lower().strip()
    if lowered.startswith(WEAK_STARTS):
        problems.append("Weak opening verb")
    if not re.search(r"\d|%|\busers?\b|\bclients?\b|\brequests?\b|\bseconds?\b|\bhours?\b|\bteam\b", lowered):
        problems.append("No measurable scope or impact")
    if len(bullet.split()) < 8:
        problems.append("Too short to show context and outcome")
    if len(bullet.split()) > 32:
        problems.append("Too long; split or tighten for readability")
    return problems


def _problem_for_bullet(bullet: str) -> str:
    problems = _detect_bullet_problems(bullet)
    return "; ".join(problems) if problems else "Can be made more specific and outcome-oriented"


def _rewrite_bullet(bullet: str) -> str:
    return _safe_rewrite(bullet)


def _safe_rewrite(bullet: str) -> str:
    stripped = _strip_bullet(bullet).rstrip(".")
    lowered = stripped.lower()

    replacements = {
        "worked on": "Contributed to",
        "responsible for": "Owned",
        "helped with": "Supported",
        "helped": "Supported",
        "did": "Completed",
        "made": "Built",
        "handled": "Managed",
        "involved in": "Contributed to",
        "participated in": "Contributed to",
        "was part of": "Contributed to",
        "used": "Applied",
    }

    rewritten = stripped
    for weak, strong in replacements.items():
        if lowered.startswith(weak):
            rewritten = strong + stripped[len(weak):]
            break

    first_word = rewritten.split(" ", 1)[0].lower() if rewritten else ""
    if first_word not in ACTION_VERBS and first_word not in {"supported", "owned", "completed", "contributed", "applied"}:
        rewritten = "Delivered " + rewritten[:1].lower() + rewritten[1:]

    return rewritten.rstrip(".") + "."


def _rewrite_summary(summary: str) -> str:
    stripped = summary.rstrip(".")
    if len(stripped.split()) >= 18:
        return stripped + "."
    return (
        f"{stripped}. Add your target role, two verified strengths, and one real project or work proof point."
    )


def _find_best_original(hint: str, parsed_resume: dict[str, Any]) -> str | None:
    candidates: list[str] = []
    if parsed_resume.get("summary"):
        candidates.append(parsed_resume["summary"])
    for key in ("experience", "projects", "skills", "education", "other"):
        values = parsed_resume.get(key, [])
        if isinstance(values, list):
            candidates.extend(str(v) for v in values)

    if not candidates:
        return None

    hint_words = set(re.findall(r"[a-zA-Z]{4,}", (hint or "").lower()))
    if not hint_words:
        return candidates[0]

    ranked = sorted(
        candidates,
        key=lambda item: len(hint_words.intersection(set(re.findall(r"[a-zA-Z]{4,}", item.lower())))),
        reverse=True,
    )
    return ranked[0] if ranked else None


def _fallback_score(parsed_resume: dict[str, Any]) -> int:
    breakdown = _fallback_breakdown(parsed_resume, {})
    return round(
        breakdown["impact"] * 0.35
        + breakdown["clarity"] * 0.25
        + breakdown["structure"] * 0.2
        + breakdown["ats"] * 0.2
    )


def _fallback_breakdown(parsed_resume: dict[str, Any], issues_by_section: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
    bullets = parsed_resume.get("experience", []) + parsed_resume.get("projects", [])
    weak_count = sum(1 for bullet in bullets if _detect_bullet_problems(bullet))
    section_count = sum(1 for key in ("summary", "experience", "projects", "skills", "education") if parsed_resume.get(key))
    skills_count = len(parsed_resume.get("skills", []))
    issue_count = sum(len(items) for items in issues_by_section.values()) if issues_by_section else weak_count

    return {
        "impact": max(35, min(100, 86 - issue_count * 7)),
        "clarity": max(40, min(100, 84 - weak_count * 5)),
        "structure": max(45, min(100, 45 + section_count * 10)),
        "ats": max(35, min(100, 45 + min(skills_count, 12) * 4)),
    }


def _default_strengths(score: int) -> list[str]:
    if score >= 80:
        return ["Strong foundation with enough substance for targeted polishing."]
    if score >= 60:
        return ["Readable resume foundation with clear room for higher-impact bullets."]
    return ["Enough raw material exists to build a stronger resume with focused edits."]


def _weaknesses_from_sections(sections: list[dict[str, Any]]) -> list[str]:
    weaknesses = []
    for section in sections:
        if section.get("issues"):
            weaknesses.append(f"{section.get('section', 'resume').title()} needs more specific, outcome-driven wording.")
    return weaknesses[:4] or ["No major weaknesses detected in the validated issue set."]


def _priority_from_sections(sections: list[dict[str, Any]]) -> list[str]:
    priorities = []
    for issue in flatten_issues({"sections": sections}):
        priorities.append(f"Fix: {issue.get('problem', 'Improve weak resume text')}")
    return priorities[:5] or ["Re-score after making targeted role-specific edits."]


def _string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _normalize_section_name(value: Any) -> str:
    normalized = str(value or "resume").strip().lower()
    if normalized in {"work", "employment", "internships", "internship"}:
        return "experience"
    if normalized in {"project", "portfolio"}:
        return "projects"
    if normalized in {"technical skills", "technologies", "tools"}:
        return "skills"
    return re.sub(r"[^a-z0-9_-]", "_", normalized)[:40] or "resume"


def _clamp_int(value: Any, default: int = 0) -> int:
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        number = default
    return max(0, min(100, number))


def _issue_id(section: str, original: str, improved: str) -> str:
    digest = hashlib.sha1(f"{section}|{original}|{improved}".encode()).hexdigest()
    return digest[:12]
