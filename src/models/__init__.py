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
    ApplicationAIAnalysis,
    CandidateApplication,
    JobApplication,
    JobPosting,
    Resume,
)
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
APPLICATION_STATUSES = {"Applied", "Under Review", "Shortlisted", "Selected", "Rejected", "Hired"}
JOB_STATUSES = {"OPEN", "CLOSED", "ARCHIVED"}
LEAVE_STATUSES = {"Pending", "Approved", "Rejected"}
INTERVIEW_STATUSES = {"pending", "active", "completed", "analyzing", "analyzed", "cancelled", "failed"}

__all__ = [
    "ApplicationAIAnalysis",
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
    "TrainingAssignment",
    "TrainingProgram",
    "User",
]
