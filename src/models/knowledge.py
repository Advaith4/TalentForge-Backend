from datetime import datetime

from sqlmodel import Field, SQLModel

from src.models.tenant_owned import TenantScoped
from src.shared.time import utc_now_naive


class CompanyDocument(TenantScoped, table=True):
    __tablename__ = "company_documents"
    id: int | None = Field(default=None, primary_key=True)
    category: str = Field(max_length=50)  # "policies", "onboarding", "training"
    title: str = Field(max_length=255)
    filename: str = Field(max_length=255, index=True)
    content: str
    created_at: datetime = Field(default_factory=utc_now_naive)
    updated_at: datetime = Field(default_factory=utc_now_naive)


class LLMOpsTrace(TenantScoped, table=True):
    """Persisted agent, tool, and HTTP gateway telemetry trace in the database."""
    __tablename__ = "llmops_traces"

    id: int | None = Field(default=None, primary_key=True)
    timestamp: datetime = Field(default_factory=utc_now_naive, index=True)
    request_id: str = Field(max_length=120, index=True)
    user_id: str | None = Field(default=None, max_length=64, index=True)
    agent: str = Field(max_length=120, index=True)
    tool: str | None = Field(default=None, max_length=255)
    latency_ms: float = Field(default=0.0)
    input_tokens: int = Field(default=0)
    output_tokens: int = Field(default=0)
    status: str = Field(default="SUCCESS", max_length=80, index=True)
    details_json: str = Field(default="{}")
