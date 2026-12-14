import logging

from crewai import Crew

from agents.resume_optimizer import create_resume_optimizer, create_resume_rewriter
from tasks.resume_task import (
    create_bullet_rewriting_task,
    create_resume_analysis_task,
    create_resume_task,
)

from .runtime import extract_json

logger = logging.getLogger(__name__)


def run_resume_crew(resume_content: str) -> dict:
    agent = create_resume_optimizer()
    task = create_resume_task(agent, resume_content)
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    result = crew.kickoff()
    raw = getattr(result, "raw", str(result)).strip()
    return extract_json(raw, "resume_crew") or {"improvements": []}


def run_resume_analyzer(resume_content: str, target_role: str = "") -> dict:
    agent = create_resume_optimizer()
    task = create_resume_analysis_task(agent, resume_content, target_role)
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    result = crew.kickoff()
    raw = getattr(result, "raw", str(result)).strip()
    return extract_json(raw, "resume_analyzer") or {
        "score": 0,
        "issues": [],
        "improvements": [],
        "section_feedback": {},
        "summary_feedback": {},
    }


def run_resume_rewriter(resume_content: str) -> dict:
    agent = create_resume_rewriter()
    task = create_bullet_rewriting_task(agent, resume_content)
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    result = crew.kickoff()
    raw = getattr(result, "raw", str(result)).strip()
    return extract_json(raw, "resume_rewriter") or {"rewritten_lines": []}


def run_tailored_resume_rewriter(resume_content: str, job_description: str) -> dict:
    agent = create_resume_rewriter()
    from crewai import Task

    description = (
        "You are an expert ATS resume optimizer. You must rewrite the candidate's resume bullet points "
        f"to align with this job description:\n\n{job_description}\n\n"
        f"Candidate Resume:\n{resume_content}\n\n"
        "Return valid JSON containing 'rewritten_lines' array."
    )

    task = Task(
        description=description,
        expected_output="Valid JSON with 'rewritten_lines' containing strings of tailored bullets.",
        agent=agent,
    )

    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    result = crew.kickoff()
    raw = getattr(result, "raw", str(result)).strip()
    return extract_json(raw, "tailored_resume_rewriter") or {"rewritten_lines": []}
