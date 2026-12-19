from datetime import date, datetime
from uuid import uuid4

from sqlalchemy import BigInteger, CheckConstraint, UniqueConstraint
from sqlmodel import Field, SQLModel

from src.shared.time import utc_now_naive


class Tenant(SQLModel, table=True):
    __tablename__ = "tenants"
    __table_args__ = (
        CheckConstraint("status IN ('active', 'suspended', 'pending_deletion', 'deleted')", name="ck_tenants_status"),
    )

    id: int | None = Field(default=None, primary_key=True)
    public_id: str = Field(default_factory=lambda: str(uuid4()), max_length=36, unique=True, index=True)
    slug: str = Field(max_length=63, unique=True, index=True)
    name: str = Field(max_length=200)
    status: str = Field(default="active", max_length=20)
    plan: str = Field(default="free", max_length=32)
    data_region: str | None = Field(default=None, max_length=32)
    deletion_due_at: datetime | None = None
    access_generation: int = Field(default=0, sa_column_kwargs={"server_default": "0"})
    settings: str = "{}"
    created_at: datetime = Field(default_factory=utc_now_naive)


class TenantAIUsage(SQLModel, table=True):
    __tablename__ = "tenant_ai_usage"
    __table_args__ = (CheckConstraint("used_tokens >= 0", name="ck_tenant_ai_usage_nonnegative"),)

    tenant_id: int = Field(primary_key=True, foreign_key="tenants.id", ondelete="CASCADE", sa_type=BigInteger)
    month: date = Field(primary_key=True)
    used_tokens: int = Field(sa_type=BigInteger)


class TenantMembership(SQLModel, table=True):
    __tablename__ = "tenant_memberships"
    __table_args__ = (
        UniqueConstraint("tenant_id", "user_id", name="uq_tenant_memberships_tenant_user"),
        CheckConstraint("status IN ('invited', 'active', 'disabled')", name="ck_tenant_memberships_status"),
        CheckConstraint("role IN ('tenant_owner', 'tenant_admin', 'hr', 'manager', 'employee', 'candidate')",
                        name="ck_tenant_memberships_role"),
    )

    id: int | None = Field(default=None, primary_key=True)
    tenant_id: int = Field(foreign_key="tenants.id", ondelete="CASCADE")
    user_id: int = Field(foreign_key="users.id", ondelete="CASCADE", index=True)
    role: str = Field(max_length=20)
    status: str = Field(default="active", max_length=16)
    invited_by: int | None = Field(default=None, foreign_key="users.id", ondelete="SET NULL")
    created_at: datetime = Field(default_factory=utc_now_naive)
    last_active_at: datetime | None = None


class BrowserSession(SQLModel, table=True):
    __tablename__ = "browser_sessions"

    id: str = Field(primary_key=True, max_length=36)
    user_id: int = Field(foreign_key="users.id", ondelete="CASCADE", index=True)
    tenant_id: int = Field(foreign_key="tenants.id", ondelete="CASCADE", index=True)
    token_hash: str = Field(max_length=64)
    expires_at: datetime
    revoked_at: datetime | None = None


class TenantInvitation(SQLModel, table=True):
    __tablename__ = "tenant_invitations"
    __table_args__ = (
        CheckConstraint("role IN ('tenant_owner', 'tenant_admin', 'hr', 'manager', 'employee', 'candidate')",
                        name="ck_tenant_invitations_role"),
    )

    id: int | None = Field(default=None, primary_key=True)
    tenant_id: int = Field(foreign_key="tenants.id", ondelete="CASCADE", index=True)
    email: str = Field(max_length=255)
    role: str = Field(max_length=20)
    token_hash: str = Field(max_length=128, unique=True)
    invited_by: int | None = Field(default=None, foreign_key="users.id", ondelete="SET NULL")
    created_at: datetime = Field(default_factory=utc_now_naive)
    expires_at: datetime
    accepted_at: datetime | None = None
