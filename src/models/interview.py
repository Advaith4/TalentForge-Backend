from datetime import datetime

from sqlmodel import Field, SQLModel

from src.models.tenant_owned import TenantScoped
from src.shared.time import utc_now_naive


class InterviewSession(TenantScoped, table=True):
    """Persisted mock interview session with full chat history."""
    __tablename__ = "interview_sessions"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    session_token: str = Field(index=True, unique=True)   # UUID hex — links to in-memory state
    role: str = Field(max_length=100)
    difficulty: int = Field(default=5)
    training_mode: str = Field(default="adaptive", max_length=40)
    interviewer_persona: str = Field(default="balanced", max_length=40)
    messages: str = Field(default="[]")  # JSON: [{role, content, score?, timestamp}]
    personalization_context: str = Field(default="{}")  # JSON: resume weaknesses, section scores, focus mix
    avg_score: float | None = None
    application_id: int | None = Field(default=None, foreign_key="candidate_applications.id", index=True)
    violations_count: int = Field(default=0)
    violations: str = Field(default="[]")  # JSON: [{type, detail, timestamp}]
    cancellation_reason: str | None = None
    status: str = Field(default="active", max_length=20)  # active | completed | cancelled

    # Phase 6 & 7 Hiring Intelligence JSON payloads (stored as text)
    competency_scores: str | None = Field(default=None)
    job_fit_report: str | None = Field(default=None)
    communication_metrics: str | None = Field(default=None)
    behavioral_report: str | None = Field(default=None)
    hiring_risks: str | None = Field(default=None)
    timeline_replay: str | None = Field(default=None)
    benchmarking: str | None = Field(default=None)

    created_at: datetime = Field(default_factory=utc_now_naive)
    updated_at: datetime = Field(default_factory=utc_now_naive)


class MockInterviewSession(SQLModel, table=True):
    """Independent mock interview practice session for candidates."""
    __tablename__ = "mock_interview_sessions"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    session_token: str = Field(index=True, unique=True)
    role: str = Field(max_length=100)
    difficulty: int = Field(default=5)
    training_mode: str = Field(default="adaptive", max_length=40)
    interviewer_persona: str = Field(default="balanced", max_length=40)
    interview_type: str = Field(default="mixed", max_length=50)  # technical, behavioral, mixed, system_design
    resume_source: str = Field(default="none", max_length=50)    # existing, uploaded, none
    messages: str = Field(default="[]")
    personalization_context: str = Field(default="{}")
    avg_score: float | None = None
    status: str = Field(default="active", max_length=20)

    # Mock specific completions
    ai_summary: str | None = None
    strengths: str = Field(default="[]")
    weaknesses: str = Field(default="[]")
    improvement_recommendations: str = Field(default="[]")

    created_at: datetime = Field(default_factory=utc_now_naive)
    updated_at: datetime = Field(default_factory=utc_now_naive)


class CareerCoachMemory(SQLModel, table=True):
    """Long-term coaching memory synthesized from resume analysis and interview sessions."""
    __tablename__ = "career_coach_memory"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True, unique=True)
    recurring_weak_areas: str = Field(default="[]")  # JSON: [{area, count, last_seen}]
    score_trend: str = Field(default="[]")  # JSON: recent answer scores and focus areas
    session_history: str = Field(default="[]")  # JSON: compact session summaries
    daily_plan: str | None = None  # JSON: latest generated coaching plan
    preferred_persona: str = Field(default="balanced", max_length=40)
    preferred_training_mode: str = Field(default="adaptive", max_length=40)
    session_count: int = Field(default=0)
    avg_answer_score: float | None = None
    created_at: datetime = Field(default_factory=utc_now_naive)
    updated_at: datetime = Field(default_factory=utc_now_naive)


class CandidateCredibilityReport(TenantScoped, table=True):
    """AI analysis comparing resume claims against interview evidence."""
    __tablename__ = "candidate_credibility_reports"

    id: int | None = Field(default=None, primary_key=True)
    candidate_id: int = Field(foreign_key="users.id", index=True)
    session_id: int = Field(foreign_key="interview_sessions.id", index=True, unique=True)
    credibility_score: int = Field(default=0)
    supported_claims: str = Field(default="[]")
    weak_claims: str = Field(default="[]")
    missing_evidence: str = Field(default="[]")
    followup_topics: str = Field(default="[]")
    resume_score: int = Field(default=0)
    interview_avg_score: float | None = None
    recommendation: str = Field(default="Insufficient Evidence", max_length=40)
    status: str = Field(default="pending", max_length=30, index=True)
    error_message: str | None = None
    source: str = Field(default="fallback", max_length=40)
    created_at: datetime = Field(default_factory=utc_now_naive)
    updated_at: datetime = Field(default_factory=utc_now_naive)


class InterviewIntelligenceReport(TenantScoped, table=True):
    """Persisted HR-facing interview intelligence summary for one official interview."""
    __tablename__ = "interview_intelligence_reports"

    id: int | None = Field(default=None, primary_key=True)
    application_id: int = Field(foreign_key="candidate_applications.id", index=True, unique=True)
    candidate_id: int = Field(foreign_key="users.id", index=True)
    session_id: int = Field(foreign_key="interview_sessions.id", index=True, unique=True)
    resume_score: float = Field(default=0)
    technical_score: float = Field(default=0)
    behavioral_score: float = Field(default=0)
    credibility_score: float = Field(default=0)
    overall_score: float = Field(default=0, index=True)
    recommendation: str = Field(default="Needs Review", max_length=60, index=True)
    executive_summary: str = Field(default="", max_length=4000)
    strengths: str = Field(default="[]")
    weaknesses: str = Field(default="[]")
    technical_assessment: str = Field(default="")
    behavioral_assessment: str = Field(default="")
    resume_validation: str = Field(default="")
    source: str = Field(default="fallback", max_length=40)
    status: str = Field(default="analyzed", max_length=30, index=True)
    created_at: datetime = Field(default_factory=utc_now_naive)
    updated_at: datetime = Field(default_factory=utc_now_naive)


class HumanEvaluation(TenantScoped, table=True):
    """Structured 1-5 Likert Human-in-the-Loop evaluation for AI decisions."""
    __tablename__ = "human_evaluations"

    id: int | None = Field(default=None, primary_key=True)
    application_id: int = Field(foreign_key="candidate_applications.id", index=True)
    reviewer_id: int = Field(foreign_key="users.id", index=True)
    correctness: int = Field(ge=1, le=5, description="1-5 Likert scale for factual correctness")
    helpfulness: int = Field(ge=1, le=5, description="1-5 Likert scale for recruiter decision utility")
    completeness: int = Field(ge=1, le=5, description="1-5 Likert scale for evaluation thoroughness")
    safety_groundedness: int = Field(ge=1, le=5, description="1-5 Likert scale for hallucination freedom")
    composite_rating: float = Field(default=0.0, description="Average Likert score (1.0 - 5.0)")
    feedback_notes: str | None = Field(default="", max_length=2000)
    decision_override: str = Field(default="agreed", max_length=40)  # agreed, overridden_pass, overridden_reject
    created_at: datetime = Field(default_factory=utc_now_naive)
