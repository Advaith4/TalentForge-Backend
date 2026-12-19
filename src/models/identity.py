from datetime import datetime

from sqlalchemy import Column, String
from sqlalchemy.orm import deferred
from sqlmodel import Field, SQLModel

from src.models.tenant_owned import TenantScoped
from src.shared.time import utc_now_naive


_PASSWORD_COLUMN = Column("hashed_password", String, nullable=False)
_EMAIL_COLUMN = Column("email", String(255), index=True, nullable=True)


class User(SQLModel, table=True):
    """Registered user. Password stored as bcrypt hash."""
    __tablename__ = "users"
    __mapper_args__ = {"properties": {
        "email": deferred(_EMAIL_COLUMN),
        "hashed_password": deferred(_PASSWORD_COLUMN),
    }}

    id: int | None = Field(default=None, primary_key=True)
    username: str = Field(index=True, unique=True, max_length=50)
    email: str | None = Field(default=None, sa_column=_EMAIL_COLUMN)
    hashed_password: str = Field(sa_column=_PASSWORD_COLUMN)
    role: str = Field(default="candidate", max_length=20, index=True)
    target_role: str | None = Field(default=None, max_length=100)
    location: str | None = Field(default="India", max_length=100)
    experience: str | None = Field(default="Entry-level", max_length=50)
    is_active: bool = Field(default=True)
    created_at: datetime = Field(default_factory=utc_now_naive)


class AuditLog(TenantScoped, table=True):
    """Immutable audit trail for compliance, agent executions, and human review decisions."""
    __tablename__ = "audit_logs"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int | None = Field(default=None, foreign_key="users.id", index=True)
    action: str = Field(max_length=80, index=True)
    resource_type: str = Field(max_length=60, index=True)
    resource_id: int | None = Field(default=None, index=True)
    details: str = Field(default="{}")
    request_id: str | None = Field(default=None, index=True, max_length=64)
    created_at: datetime = Field(default_factory=utc_now_naive)


class HRNotification(TenantScoped, table=True):
    __tablename__ = "hr_notifications"
    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    title: str = Field(max_length=200)
    message: str = Field(max_length=1000)
    event_type: str = Field(max_length=60)
    related_id: int | None = None
    is_read: bool = Field(default=False)
    created_at: datetime = Field(default_factory=utc_now_naive)
