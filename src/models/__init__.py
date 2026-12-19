"""Public SQLModel imports shared by routes, scripts, and migrations."""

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
from .tenancy import Tenant, TenantInvitation, TenantMembership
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
    "TenantInvitation",
    "TenantMembership",
    "TrainingAssignment",
    "TrainingProgram",
    "User",
]
