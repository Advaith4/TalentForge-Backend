import logging
import re
import time
import uuid

from crewai import Crew

from agents.job_finder import create_job_finder
from tasks.job_task import create_job_ranking_task, create_role_inference_task
from utils.job_search import fetch_jobs_for_roles
from utils.skill_scorer import generate_action_plan, get_priority

from .runtime import extract_json

logger = logging.getLogger(__name__)


_TITLE_NOISE_WORDS = {
    "junior",
    "intern",
    "internship",
    "entry",
    "level",
    "fresher",
    "remote",
    "full",
    "time",
    "contract",
    "opening",
    "hiring",
    "urgent",
}


def _is_valid_url(url: str) -> bool:
    return isinstance(url, str) and url.startswith("https://") and len(url) > 15


def _normalize_title_family(title: str) -> str:
    normalized = re.sub(r"[^a-z0-9\s/+&-]", " ", (title or "").lower())
    tokens = [token for token in normalized.split() if token and token not in _TITLE_NOISE_WORDS]
    family = " ".join(tokens[:6]).strip()
    return family or normalized.strip()


def _dedupe_roles(roles: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for role in roles:
        cleaned = " ".join(str(role or "").split())
        family = _normalize_title_family(cleaned)
        if not cleaned or family in seen:
            continue
        seen.add(family)
        output.append(cleaned)
    return output


def _dedupe_strings(items: list[str], limit: int = 6) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        cleaned = " ".join(str(item or "").split())
        key = cleaned.lower()
        if not cleaned or key in seen:
            continue
        seen.add(key)
        output.append(cleaned)
        if len(output) >= limit:
            break
    return output


def _select_diverse_jobs(jobs: list[dict], limit: int, max_per_title_family: int = 2) -> list[dict]:
    selected: list[dict] = []
    deferred: list[dict] = []
    family_count: dict[str, int] = {}

    for job in jobs:
        family = _normalize_title_family(job.get("role") or job.get("title") or "")
        if family_count.get(family, 0) >= max_per_title_family:
            deferred.append(job)
            continue
        family_count[family] = family_count.get(family, 0) + 1
        selected.append(job)
        if len(selected) >= limit:
            return selected

    for job in deferred:
        selected.append(job)
        if len(selected) >= limit:
            break

    return selected


def _summarize_resume_profile(resume_content: str, prefs: dict | None = None) -> dict:
    from src.resume_lab import parse_resume

    parsed = parse_resume(resume_content)
    skills = _dedupe_strings(parsed.get("skills", []), limit=12)
    experience = _dedupe_strings(parsed.get("experience", []), limit=4)
    projects = _dedupe_strings(parsed.get("projects", []), limit=4)
    summary = str(parsed.get("summary", "")).strip()

    weak_signals: list[str] = []
    if len(skills) < 6:
        weak_signals.append("Skills coverage looks thin, so ATS-heavy roles may be harder to unlock.")
    if not summary or len(summary.split()) < 18:
        weak_signals.append("Positioning is still vague because the resume summary is brief.")

    metricless_bullets = 0
    for bullet in experience + projects:
        if not re.search(r"\d|%|\busers?\b|\bclients?\b|\brequests?\b|\bhours?\b|\bdays?\b|\bmonths?\b", bullet.lower()):
            metricless_bullets += 1
    if metricless_bullets >= 2:
        weak_signals.append("Several bullets lack measurable outcomes, so stronger evidence is still needed.")

    prefs = prefs or {}
    return {
        "target_role": str(prefs.get("target_role") or "").strip(),
        "location": str(prefs.get("location") or "").strip(),
        "summary": summary[:400],
        "top_skills": skills,
        "experience_samples": experience,
        "project_samples": projects,
        "weak_signals": weak_signals[:3],
    }


def _score_live_job(job: dict, profile_context: dict) -> int:
    score = 0
    title = str(job.get("title") or "").lower()
    description = str(job.get("description") or "").lower()
    text = f"{title} {description}"

    for skill in profile_context.get("top_skills", [])[:8]:
        skill_text = str(skill).lower()
        if skill_text and skill_text in text:
            score += 3

    source_role = str(job.get("source_role") or "").lower()
    if source_role and any(token in title for token in source_role.split()[:3]):
        score += 4

    target_role = str(profile_context.get("target_role") or "").strip()
    if target_role:
        target_family = _normalize_title_family(target_role)
        if target_family and target_family in _normalize_title_family(job.get("title") or ""):
            score += 5

    return score


def _fit_bucket(score: int) -> str:
    if score >= 82:
        return "strong"
    if score >= 60:
        return "close"
    return "stretch"


def _fallback_why_match(job: dict) -> str:
    matched = _dedupe_strings(job.get("matched_skills", []), limit=3)
    role = job.get("role") or job.get("title") or "this role"
    if matched:
        return f"Strong overlap with {', '.join(matched)} makes this {role} opening a credible match."
    source_role = job.get("source_role") or "your current track"
    return f"This role stays close to {source_role} and looks reachable with your current experience."


def _fallback_gap_summary(missing_skills: list[str], profile_context: dict) -> str:
    missing = _dedupe_strings(missing_skills, limit=3)
    if missing:
        if len(missing) == 1:
            return f"You do not clearly show {missing[0]} yet."
        return f"You do not clearly show {', '.join(missing[:-1])}, and {missing[-1]} yet."
    weak_signals = profile_context.get("weak_signals", [])
    if weak_signals:
        return weak_signals[0]
    return "Your evidence is promising, but the resume still needs stronger proof of depth."


def _fallback_improvement_plan(job: dict, profile_context: dict) -> str:
    plan = generate_action_plan(job.get("match_score", 0), job.get("missing_skills", []))
    weak_signals = profile_context.get("weak_signals", [])
    if weak_signals and "Build at least 1 strong project and reapply." in plan:
        return f"{plan} Also tighten resume evidence around the weak signal you keep showing."
    return plan


def _select_balanced_final_jobs(jobs: list[dict], limit: int = 5) -> list[dict]:
    selected: list[dict] = []
    used_sources: set[str] = set()
    family_count: dict[str, int] = {}

    for pass_type in ("source", "score"):
        for job in jobs:
            if job in selected:
                continue
            family = _normalize_title_family(job.get("role") or job.get("title") or "")
            source = str(job.get("source_role") or family)
            if family_count.get(family, 0) >= 2:
                continue
            if pass_type == "source" and source in used_sources:
                continue
            selected.append(job)
            used_sources.add(source)
            family_count[family] = family_count.get(family, 0) + 1
            if len(selected) >= limit:
                return selected
    return selected


def _build_job_feed_summary(final_jobs: list[dict], suggested_roles: list[str], profile_context: dict) -> dict:
    role_mix = _dedupe_roles(
        [job.get("source_role") or job.get("role") or "" for job in final_jobs] + list(suggested_roles)
    )[:4]
    gap_skills = _dedupe_strings(
        [skill for job in final_jobs for skill in (job.get("missing_skills") or [])],
        limit=4,
    )
    best_job = final_jobs[0] if final_jobs else None

    return {
        "headline": (
            f"Best opening today: {best_job.get('role')} at {best_job.get('company')}."
            if best_job
            else "No strong live matches right now."
        ),
        "note": (
            best_job.get("why_match")
            if best_job
            else "Refresh after updating your resume or adjusting your target role."
        ),
        "role_mix": role_mix,
        "top_gap": gap_skills[0] if gap_skills else (profile_context.get("weak_signals") or ["Stronger quantified impact"])[0],
        "top_gap_note": (
            best_job.get("gap_summary")
            if best_job
            else "Your next leverage point will appear here once live jobs are found."
        ),
        "best_match": f"{best_job.get('match_score', 0)}%" if best_job else "--",
        "best_match_note": (
            best_job.get("improvement_plan")
            if best_job
            else "We need at least one verified job to calculate a strongest match."
        ),
    }


def _validate_and_score_jobs(jobs: list[dict], all_real_jobs: list[dict], profile_context: dict | None = None) -> list[dict]:
    profile_context = profile_context or {}
    real_urls: set[str] = {j["url"].lower() for j in all_real_jobs if j.get("url")}
    real_lookup = {j["url"].lower(): j for j in all_real_jobs if j.get("url")}

    verified: list[dict] = []
    for job in jobs:
        link = job.get("link") or job.get("url") or ""

        if not _is_valid_url(link):
            logger.warning("Dropping job '%s' because link is invalid: %s", job.get("role", "?"), link)
            continue
        if link.lower() not in real_urls:
            logger.warning("Dropping job '%s' because link was not fetched from the API: %s", job.get("role", "?"), link)
            continue

        try:
            score = int(job.get("match_score", 0))
        except (TypeError, ValueError):
            score = 0
        score = max(0, min(100, score))
        source = real_lookup.get(link.lower(), {})

        job["match_score"] = score
        job["source_role"] = source.get("source_role", job.get("source_role", ""))
        job["matched_skills"] = _dedupe_strings(job.get("matched_skills", []), limit=6)
        job["missing_skills"] = _dedupe_strings(job.get("missing_skills", []), limit=6)
        job["why_match"] = str(job.get("why_match") or job.get("reason") or _fallback_why_match(job)).strip()
        job["reason"] = job["why_match"]
        job["gap_summary"] = str(job.get("gap_summary") or _fallback_gap_summary(job["missing_skills"], profile_context)).strip()
        job["improvement_plan"] = str(job.get("improvement_plan") or _fallback_improvement_plan(job, profile_context)).strip()
        job["fit_bucket"] = str(job.get("fit_bucket") or _fit_bucket(score)).strip().lower()
        job["priority"] = get_priority(score)
        job["action_plan"] = job["improvement_plan"]
        job["link"] = link
        verified.append(job)

    verified.sort(key=lambda j: (j["match_score"], len(j.get("matched_skills", []))), reverse=True)
    return _select_diverse_jobs(verified, limit=len(verified), max_per_title_family=2)


def run_with_retries(func, *args):
    """Exponential backoff for rate-limited LLM APIs."""
    last_exc = None
    for attempt in range(4):
        try:
            return func(*args)
        except Exception as exc:
            last_exc = exc
            err = str(exc).lower()
            if "rate limit" in err or "429" in err or "decommission" in err:
                match = re.search(r"try again in ([0-9.]+)s", err)
                delay = float(match.group(1)) + 2.0 if match else 20 * (attempt + 1)
                logger.warning(
                    "Rate limit hit in %s. Retrying in %.1fs... (attempt %d/4)",
                    func.__name__,
                    delay,
                    attempt + 1,
                )
                time.sleep(delay)
            else:
                raise
    logger.error(
        "%s failed after 4 retries. Last error: %s",
        func.__name__,
        last_exc,
    )
    raise last_exc


def run_job_crew(resume_content: str, prefs: dict = None) -> dict:
    """Run the job recommendation pipeline using live jobs only."""
    prefs = prefs or {}
    agent = create_job_finder()
    run_id = uuid.uuid4().hex[:8]
    profile_context = _summarize_resume_profile(resume_content, prefs)

    logger.info("[%s] Phase 1: inferring best-fit roles from resume...", run_id)
    infer_task = create_role_inference_task(agent, resume_content, profile_context)
    infer_crew = Crew(agents=[agent], tasks=[infer_task], verbose=False)
    infer_result = infer_crew.kickoff()
    infer_data = extract_json(getattr(infer_result, "raw", str(infer_result)).strip(), "role_inference")

    if infer_data and isinstance(infer_data.get("roles"), list) and infer_data["roles"]:
        roles = _dedupe_roles([str(role) for role in infer_data["roles"] if role])[:5]
    else:
        roles = _dedupe_roles(
            [
                profile_context.get("target_role", ""),
                "Backend Developer Intern",
                "Frontend Developer Intern",
                "Data Analyst Intern",
                "Machine Learning Intern",
                "Software Engineer Intern",
            ]
        )[:5]
        logger.warning("[%s] Role inference failed; using fallback roles.", run_id)

    logger.info("[%s] Inferred roles: %s", run_id, roles)

    logger.info("[%s] Phase 2: fetching live jobs...", run_id)
    real_jobs = fetch_jobs_for_roles(roles, prefs=prefs, jobs_per_role=5)
    logger.info("[%s] Fetched %d unique live jobs.", run_id, len(real_jobs))

    if not real_jobs:
        return {
            "suggested_roles": roles,
            "jobs": [],
            "summary": _build_job_feed_summary([], roles, profile_context),
            "message": "No relevant jobs found",
            "_warning": "Could not fetch live job data. Check provider keys and connectivity.",
        }

    real_jobs = sorted(real_jobs, key=lambda job: _score_live_job(job, profile_context), reverse=True)
    real_jobs = _select_diverse_jobs(real_jobs, limit=10, max_per_title_family=2)
    logger.info("[%s] Selected %d pre-scored live jobs for ranking.", run_id, len(real_jobs))

    logger.info("[%s] Phase 3: ranking verified live jobs...", run_id)
    rank_task = create_job_ranking_task(agent, resume_content, real_jobs, profile_context)
    rank_crew = Crew(agents=[agent], tasks=[rank_task], verbose=False)
    rank_result = rank_crew.kickoff()
    data = extract_json(getattr(rank_result, "raw", str(rank_result)).strip(), "job_ranking")

    if not data or not isinstance(data.get("jobs"), list):
        logger.warning("[%s] Ranking parse failed; falling back to empty ranked jobs.", run_id)
        data = {"suggested_roles": roles, "jobs": []}

    verified_jobs = _validate_and_score_jobs(data["jobs"], real_jobs, profile_context)
    good = [job for job in verified_jobs if job["match_score"] >= 35]
    candidate_jobs = good if len(good) >= 3 else verified_jobs
    final_jobs = _select_balanced_final_jobs(candidate_jobs, limit=5)

    logger.info(
        "[%s] Final jobs: %s",
        run_id,
        [f"{job.get('role', '?')} @ {job.get('company', '?')} ({job.get('match_score', 0)}%)" for job in final_jobs],
    )

    suggested_roles = _dedupe_roles(data.get("suggested_roles", roles) or roles)
    return {
        "suggested_roles": suggested_roles,
        "jobs": final_jobs,
        "summary": _build_job_feed_summary(final_jobs, suggested_roles, profile_context),
    }
