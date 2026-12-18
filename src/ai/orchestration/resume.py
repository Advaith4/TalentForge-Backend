import logging

from crewai import Crew

from agents.resume_optimizer import create_resume_optimizer
from tasks.resume_task import create_resume_analysis_task

from .runtime import extract_json

logger = logging.getLogger(__name__)


def run_resume_analyzer(resume_content: str, target_role: str = "") -> dict:
    agent = create_resume_optimizer()
    task = create_resume_analysis_task(agent, resume_content, target_role)
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    result = crew.kickoff()
    raw = getattr(result, "raw", str(result)).strip()
    return extract_json(raw, "resume_analyzer")  # None when unusable; the caller labels its fallback
