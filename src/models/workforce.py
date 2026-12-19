from datetime import date, datetime

from sqlmodel import Field, SQLModel

from src.models.tenant_owned import TenantScoped
from src.shared.time import utc_now_naive


class Employee(TenantScoped, table=True):
    """Employee profile created after a candidate is hired."""
    __tablename__ = "employees"

    id: int | None = Field(default=None, primary_key=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    employee_code: str = Field(index=True, max_length=40)
    department: str = Field(default="", max_length=120)
    designation: str = Field(default="", max_length=120)
    salary: float | None = None
    joining_date: date | None = None
    skills: str = Field(default="")
    full_name: str | None = Field(default=None, max_length=200)
    email: str | None = Field(default=None, max_length=200)
    phone: str | None = Field(default=None, max_length=30)
    address: str | None = Field(default=None, max_length=500)
    date_of_birth: date | None = None
    emergency_contact: str | None = Field(default=None, max_length=200)
    status: str = Field(default="Active", max_length=30)
    work_location: str | None = Field(default=None, max_length=100)
    manager_id: int | None = Field(default=None, foreign_key="users.id")
    # The department is department_id; `department` above is a copy of its name, kept in step by
    # services/workforce/departments.py. Old rows may hold free text with no department_id until HR links them.
    department_id: int | None = Field(default=None, foreign_key="departments.id", index=True)
    designation_id: int | None = Field(default=None, foreign_key="designations.id")
    certifications: str = Field(default="", max_length=1000)
    years_of_experience: float | None = None


class AttendanceRecord(TenantScoped, table=True):
    """Daily employee attendance check-in/check-out record."""
    __tablename__ = "attendance_records"

    id: int | None = Field(default=None, primary_key=True)
    employee_id: int = Field(foreign_key="employees.id", index=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    work_date: date = Field(default_factory=date.today, index=True)
    check_in: datetime = Field(default_factory=utc_now_naive)
    check_out: datetime | None = None
    status: str = Field(default="Checked In", max_length=30, index=True)
    created_at: datetime = Field(default_factory=utc_now_naive)
    updated_at: datetime = Field(default_factory=utc_now_naive)


class LeaveRequest(TenantScoped, table=True):
    """Employee leave request with HR/manager decision state."""
    __tablename__ = "leave_requests"

    id: int | None = Field(default=None, primary_key=True)
    employee_id: int = Field(foreign_key="employees.id", index=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    leave_type: str = Field(default="General", max_length=60)
    start_date: date = Field(index=True)
    end_date: date = Field(index=True)
    reason: str = Field(default="")
    status: str = Field(default="Pending", max_length=30, index=True)
    manager_note: str | None = None
    decided_by: int | None = Field(default=None, foreign_key="users.id")
    created_at: datetime = Field(default_factory=utc_now_naive)
    updated_at: datetime = Field(default_factory=utc_now_naive)


class SkillGapAnalysis(TenantScoped, table=True):
    """Latest employee skill gap analysis against role expectations."""
    __tablename__ = "skill_gap_analyses"

    id: int | None = Field(default=None, primary_key=True)
    employee_id: int = Field(foreign_key="employees.id", index=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    role_expectations: str = Field(default="")
    missing_skills: str = Field(default="[]")
    growth_areas: str = Field(default="[]")
    learning_suggestions: str = Field(default="[]")
    summary: str = Field(default="")
    source: str = Field(default="fallback", max_length=40)
    error_message: str | None = None
    created_at: datetime = Field(default_factory=utc_now_naive)
    updated_at: datetime = Field(default_factory=utc_now_naive)


class Department(TenantScoped, table=True):
    __tablename__ = "departments"
    id: int | None = Field(default=None, primary_key=True)
    name: str = Field(max_length=120)
    description: str = Field(default="", max_length=500)
    head_user_id: int | None = Field(default=None, foreign_key="users.id")
    is_active: bool = Field(default=True)
    created_at: datetime = Field(default_factory=utc_now_naive)
    updated_at: datetime = Field(default_factory=utc_now_naive)


class Designation(TenantScoped, table=True):
    __tablename__ = "designations"
    id: int | None = Field(default=None, primary_key=True)
    name: str = Field(max_length=120)
    department_id: int | None = Field(default=None, foreign_key="departments.id")
    level: int = Field(default=1)
    description: str = Field(default="", max_length=500)
    is_active: bool = Field(default=True)
    created_at: datetime = Field(default_factory=utc_now_naive)
    updated_at: datetime = Field(default_factory=utc_now_naive)


class EmployeeLifecycleEvent(TenantScoped, table=True):
    __tablename__ = "employee_lifecycle_events"
    id: int | None = Field(default=None, primary_key=True)
    employee_id: int = Field(foreign_key="employees.id", index=True)
    event_type: str = Field(max_length=60)
    event_date: date = Field(default_factory=date.today)
    description: str = Field(default="", max_length=1000)
    created_by: int = Field(foreign_key="users.id")
    created_at: datetime = Field(default_factory=utc_now_naive)


class EmployeeTicket(TenantScoped, table=True):
    __tablename__ = "employee_tickets"
    id: int | None = Field(default=None, primary_key=True)
    employee_id: int = Field(foreign_key="employees.id", index=True)
    user_id: int = Field(foreign_key="users.id", index=True)
    title: str = Field(max_length=200)
    description: str = Field(max_length=3000)
    category: str = Field(max_length=60)
    priority: str = Field(default="Medium", max_length=20)
    status: str = Field(default="Open", max_length=30)
    assigned_to: int | None = Field(default=None, foreign_key="users.id")
    resolution_note: str | None = Field(default=None, max_length=2000)
    created_at: datetime = Field(default_factory=utc_now_naive)
    updated_at: datetime = Field(default_factory=utc_now_naive)


class SalaryHistory(TenantScoped, table=True):
    __tablename__ = "salary_history"
    id: int | None = Field(default=None, primary_key=True)
    employee_id: int = Field(foreign_key="employees.id", index=True)
    previous_salary: float | None = None
    new_salary: float
    increment_percent: float | None = None
    reason: str = Field(default="", max_length=500)
    approved_by: int = Field(foreign_key="users.id")
    effective_date: date = Field(default_factory=date.today)
    created_at: datetime = Field(default_factory=utc_now_naive)


class PromotionHistory(TenantScoped, table=True):
    __tablename__ = "promotion_history"
    id: int | None = Field(default=None, primary_key=True)
    employee_id: int = Field(foreign_key="employees.id", index=True)
    old_designation: str = Field(max_length=120)
    new_designation: str = Field(max_length=120)
    promotion_date: date = Field(default_factory=date.today)
    reason: str = Field(default="", max_length=500)
    approved_by: int = Field(foreign_key="users.id")
    created_at: datetime = Field(default_factory=utc_now_naive)


class IncrementHistory(TenantScoped, table=True):
    __tablename__ = "increment_history"
    id: int | None = Field(default=None, primary_key=True)
    employee_id: int = Field(foreign_key="employees.id", index=True)
    previous_salary: float
    new_salary: float
    increment_percent: float
    reason: str = Field(default="", max_length=500)
    effective_date: date = Field(default_factory=date.today)
    approved_by: int = Field(foreign_key="users.id")
    created_at: datetime = Field(default_factory=utc_now_naive)
