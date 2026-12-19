from datetime import datetime
from uuid import uuid4

from sqlalchemy import CheckConstraint, text
from sqlmodel import Field, SQLModel

from src.models.tenant_owned import TenantScoped
from src.shared.time import utc_now_naive


class Resume(SQLModel, table=True):
    """Latest resume text and interactive Resume Lab state for a user."""
    __tablename__ = "resumes"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    raw_text: str
    original_text: str | None = None
    current_text: str | None = None
    parsed_resume: str | None = None
    last_analysis: str | None = None
    applied_fixes: str = Field(default="[]")
    created_at: datetime = Field(default_factory=utc_now_naive)
    updated_at: datetime = Field(default_factory=utc_now_naive)


class JobApplication(TenantScoped, table=True):
    """Tracked job with AI-tailored resume bullets."""
    __tablename__ = "job_applications"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    company_name: str | None = Field(default=None, max_length=200)
    job_title: str = Field(max_length=200)
    job_description_url: str | None = Field(default=None, max_length=500)
    status: str = Field(default="Bookmarked", max_length=50)
    tailored_resume_bullets: str | None = None  # JSON array stored as text
    created_at: datetime = Field(default_factory=utc_now_naive)


class JobPosting(TenantScoped, table=True):
    """Internal HR-created job opening for TalentForge AI."""
    __tablename__ = "job_postings"

    id: int | None = Field(default=None, primary_key=True)
    public_id: str = Field(default_factory=lambda: str(uuid4()), max_length=36, unique=True, index=True,
                          sa_column_kwargs={"server_default": text("gen_random_uuid()::text")})
    title: str = Field(max_length=200)
    description: str
    required_skills: str = Field(default="")
    # The department is department_id. `department` is a copy of its name for display and search, kept in step by
    # services/workforce/departments.py; old rows may hold free text with no department_id until HR links them.
    department_id: int | None = Field(default=None, foreign_key="departments.id", index=True)
    department: str = Field(default="", max_length=120)
    # Optional: a manager who may see this job's candidates even outside their own department.
    hiring_manager_id: int | None = Field(default=None, foreign_key="users.id", index=True)
    salary_range: str = Field(default="", max_length=120)
    experience_required: str = Field(default="", max_length=120)
    status: str = Field(default="OPEN", max_length=20, index=True)
    is_public: bool = Field(default=False, sa_column_kwargs={"server_default": "false"})
    created_at: datetime = Field(default_factory=utc_now_naive)
    created_by: int = Field(foreign_key="users.id", index=True)


# Hiring stages in board order. Change them only together with services/recruitment/pipeline.py and a migration.
APPLICATION_STAGES = ("Applied", "Under Review", "Shortlisted", "Selected", "Hired", "Rejected")


class CandidateApplication(TenantScoped, table=True):
    """Candidate application with parsed resume text.

    Change `status` only through services/recruitment/pipeline.move_stage, which records the history.
    """
    __tablename__ = "candidate_applications"
    __table_args__ = (
        CheckConstraint(
            "status IN ('Applied', 'Under Review', 'Shortlisted', 'Selected', 'Hired', 'Rejected')",
            name="ck_candidate_applications_status",
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
    candidate_user_id: int = Field(foreign_key="users.id", index=True)
    job_id: int = Field(foreign_key="job_postings.id", index=True)
    resume_text: str
    application_date: datetime = Field(default_factory=utc_now_naive)
    status: str = Field(default="Applied", max_length=30, index=True)
    stage_changed_at: datetime | None = Field(default=None)
    withdrawn_at: datetime | None = None
    # Raised on every stage change, so two people moving the same card can't silently overwrite each other.
    version: int = Field(default=1, sa_column_kwargs={"server_default": "1"})


class ApplicationStageEvent(TenantScoped, table=True):
    """One stage change of an application: the pipeline's history and audit trail."""
    __tablename__ = "application_stage_events"

    id: int | None = Field(default=None, primary_key=True)
    application_id: int = Field(foreign_key="candidate_applications.id", index=True)
    from_stage: str | None = Field(default=None, max_length=30)
    to_stage: str = Field(max_length=30)
    actor_user_id: int | None = Field(default=None, foreign_key="users.id")
    # Where the change came from: manual, ai_review, interview, hire or application.
    source: str = Field(default="manual", max_length=30)
    # Internal note, e.g. why a candidate was rejected. Never shown to the candidate.
    reason: str = Field(default="", max_length=1000)
    created_at: datetime = Field(default_factory=utc_now_naive, index=True)


class ApplicationAIAnalysis(TenantScoped, table=True):
    """AI recruitment intelligence output for a candidate application."""
    __tablename__ = "application_ai_analyses"

    id: int | None = Field(default=None, primary_key=True)
    application_id: int = Field(foreign_key="candidate_applications.id", index=True, unique=True)
    fit_score: int = Field(default=0)
    recommendation: str = Field(default="Consider", max_length=40, index=True)
    summary: str = Field(default="")
    strengths: str = Field(default="[]")
    weaknesses: str = Field(default="[]")
    missing_skills: str = Field(default="[]")
    observations: str = Field(default="[]")
    technical_questions: str = Field(default="[]")
    behavioral_questions: str = Field(default="[]")
    probing_areas: str = Field(default="[]")
    status: str = Field(default="pending", max_length=30, index=True)
    error_message: str | None = None
    source: str = Field(default="fallback", max_length=40)
    confidence_score: float | None = None
    validator_notes: str | None = None
    execution_plan: str | None = None
    hitl_status: str = Field(default="pending", max_length=30)
    hitl_reviewed_by: int | None = Field(default=None, foreign_key="users.id")
    hitl_reviewed_at: datetime | None = None
    created_at: datetime = Field(default_factory=utc_now_naive)
    updated_at: datetime = Field(default_factory=utc_now_naive)
