"""Public SQLModel imports shared by routes, scripts, and migrations."""

from sqlalchemy import ForeignKeyConstraint, Index, UniqueConstraint
from sqlmodel import SQLModel

from src.database.tenant_relationships_v1 import PARENT_TABLES, TENANT_LINKS
from src.database.tenant_keys import TENANT_KEYS

from .identity import (
    AuditLog,
    HRNotification,
    User,
)
from .interview import (
    CandidateCredibilityReport,
    CareerCoachMemory,
    HumanEvaluation,
    InterviewIntelligenceReport,
    InterviewSession,
    MockInterviewSession,
)
from .knowledge import (
    CompanyDocument,
    LLMOpsTrace,
)
from .learning import (
    EmployeeOnboarding,
    EmployeeOnboardingTask,
    OnboardingRequiredDocument,
    OnboardingTask,
    OnboardingTemplate,
    TrainingAssignment,
    TrainingProgram,
)
from .profiles import (
    CandidateDocument,
    CandidateProfile,
    EmployeeDocument,
    EmployeeProfile,
)
from .recruitment import (
    APPLICATION_STAGES,
    ApplicationAIAnalysis,
    ApplicationStageEvent,
    CandidateApplication,
    JobApplication,
    JobPosting,
    Resume,
)
from .tenancy import Tenant, TenantAIUsage, TenantInvitation, TenantMembership
from .workforce import (
    AttendanceRecord,
    Department,
    Designation,
    Employee,
    EmployeeLifecycleEvent,
    EmployeeTicket,
    IncrementHistory,
    LeaveRequest,
    PromotionHistory,
    SalaryHistory,
    SkillGapAnalysis,
)

USER_ROLES = {"candidate", "employee", "hr", "manager", "admin"}

for _table, _key in TENANT_KEYS:
    _metadata_table = SQLModel.metadata.tables[_table]
    Index(f"ux_{_table}_tenant_{_key}", _metadata_table.c.tenant_id, _metadata_table.c[_key], unique=True)

for _parent in PARENT_TABLES:
    SQLModel.metadata.tables[_parent].append_constraint(
        UniqueConstraint("tenant_id", "id", name=f"uq_{_parent}_tenant_id_id"),
    )
for _child, _links in TENANT_LINKS.items():
    for _column, _target in _links.items():
        SQLModel.metadata.tables[_child].append_constraint(ForeignKeyConstraint(
            ("tenant_id", _column), (f"{_target}.tenant_id", f"{_target}.id"),
            name=f"fk_{_child}_tenant_{_column}",
        ))
APPLICATION_STATUSES = set(APPLICATION_STAGES)
JOB_STATUSES = {"OPEN", "CLOSED", "ARCHIVED"}
LEAVE_STATUSES = {"Pending", "Approved", "Rejected"}
INTERVIEW_STATUSES = {"pending", "active", "completed", "analyzing", "analyzed", "cancelled", "failed"}

__all__ = [
    "APPLICATION_STAGES",
    "ApplicationAIAnalysis",
    "ApplicationStageEvent",
    "AttendanceRecord",
    "AuditLog",
    "CandidateApplication",
    "CandidateCredibilityReport",
    "CandidateDocument",
    "CandidateProfile",
    "CareerCoachMemory",
    "CompanyDocument",
    "Department",
    "Designation",
    "Employee",
    "EmployeeDocument",
    "EmployeeLifecycleEvent",
    "EmployeeOnboarding",
    "EmployeeOnboardingTask",
    "EmployeeProfile",
    "EmployeeTicket",
    "HRNotification",
    "HumanEvaluation",
    "IncrementHistory",
    "InterviewIntelligenceReport",
    "InterviewSession",
    "JobApplication",
    "JobPosting",
    "LLMOpsTrace",
    "LeaveRequest",
    "MockInterviewSession",
    "OnboardingRequiredDocument",
    "OnboardingTask",
    "OnboardingTemplate",
    "PromotionHistory",
    "Resume",
    "SalaryHistory",
    "SkillGapAnalysis",
    "Tenant",
    "TenantAIUsage",
    "TenantInvitation",
    "TenantMembership",
    "TrainingAssignment",
    "TrainingProgram",
    "User",
]
