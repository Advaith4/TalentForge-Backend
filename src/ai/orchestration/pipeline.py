import concurrent.futures
import logging

from .interview import run_interview_crew
from .jobs import run_job_crew
from .runtime import run_with_retries
from .resume import run_resume_crew

logger = logging.getLogger(__name__)


def analyze_resume_pipeline(resume_content: str, prefs: dict = None) -> dict:
    """Run jobs, resume analysis, and interview suggestions in parallel."""
    logger.info("Starting parallel analysis pipeline...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        future_jobs = executor.submit(run_with_retries, run_job_crew, resume_content, prefs)
        future_resume = executor.submit(run_with_retries, run_resume_crew, resume_content)
        future_interview = executor.submit(run_with_retries, run_interview_crew, resume_content)

        jobs_data = future_jobs.result()
        resume_data = future_resume.result()
        interview_data = future_interview.result()

    result = {
        "roles": jobs_data.get("suggested_roles", []),
        "jobs": jobs_data.get("jobs", []),
        "improvements": resume_data.get("improvements", []),
        "questions": interview_data.get("questions", []),
    }

    logger.info(
        "Pipeline complete. roles=%d jobs=%d improvements=%d questions=%d",
        len(result["roles"]),
        len(result["jobs"]),
        len(result["improvements"]),
        len(result["questions"]),
    )
    return result
