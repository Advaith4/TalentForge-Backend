"""Live TalentForge records Tafo may use for a user, limited to what that user's role may see.

HR and admins see a company-wide summary and a small staff directory; managers see only their direct reports;
employees see their own records; candidates see their own applications. The directory leaves out salary, phone,
address, date of birth and emergency contacts: Tafo has no need for them in a chat.
"""
import re
from dataclasses import dataclass, field
from datetime import timedelta

from sqlalchemy import func, or_
from sqlmodel import Session, select

from src.database.connection import tenant_session
from src.models import (
    CandidateApplication,
    Employee,
    EmployeeTicket,
    JobPosting,
    LeaveRequest,
    User,
)
from src.services.rag.query_router import QueryRouter
from src.shared.time import utc_now_naive

DIRECTORY_LIMIT = 25
SOURCE = {"collection": "database", "source": "Database", "source_collection": "Live records", "filename": None,
          "entity_type": "live_hrms_data"}
_STOP_WORDS = {
    "about", "all", "and", "any", "are", "can", "company", "does", "employee", "employees", "for", "from", "give",
    "have", "how", "in", "is", "list", "many", "me", "my", "of", "our", "people", "show", "staff", "team", "tell",
    "the", "their", "there", "what", "which", "who", "with", "work", "works", "working",
}


@dataclass
class Records:
    text: str = ""
    sources: list[dict] = field(default_factory=list)


def records_for(user: User, question: str) -> Records:
    if user.role in ("hr", "admin"):
        text = _company_records(question)
    elif user.role == "manager":
        text = _team_records(user, question)
    elif user.role == "employee":
        text = QueryRouter()._build_employee_context(user)
    else:
        text = QueryRouter()._build_candidate_context(user)
    return Records(text, [dict(SOURCE)] if text else [])


def _search_terms(question: str) -> list[str]:
    words = re.findall(r"[a-z][a-z.'-]{2,}", (question or "").lower())
    return [word for word in dict.fromkeys(words) if word not in _STOP_WORDS][:6]


def _person_line(employee: Employee, username: str) -> str:
    parts = [employee.full_name or username, employee.employee_code, employee.designation or "no designation",
             employee.department or "no department", employee.status]
    if employee.joining_date:
        parts.append(f"joined {employee.joining_date.isoformat()}")
    return "- " + ", ".join(part for part in parts if part)


def _directory(session: Session, condition, question: str, heading: str) -> list[str]:
    """Up to DIRECTORY_LIMIT people. When the question names a person, department or title, those come first."""
    base = select(Employee, User.username).join(User, User.id == Employee.user_id)
    if condition is not None:
        base = base.where(condition)
    terms = _search_terms(question)
    rows = []
    if terms:
        matches = [
            column.ilike(f"%{term}%")
            for term in terms
            for column in (Employee.full_name, Employee.department, Employee.designation, Employee.employee_code,
                           User.username, Employee.work_location)
        ]
        rows = session.exec(base.where(or_(*matches)).order_by(Employee.full_name, Employee.id).limit(DIRECTORY_LIMIT)).all()
    label = f"{heading} matching the question" if rows else heading
    if not rows:
        rows = session.exec(base.order_by(Employee.joining_date.desc().nullslast(), Employee.id.desc())
                            .limit(DIRECTORY_LIMIT)).all()
        label = f"{heading} (most recent joiners first)"
    if not rows:
        return [f"{heading}: none"]
    return [f"{label}, up to {DIRECTORY_LIMIT} (name, code, designation, department, status, joining date):",
            *(_person_line(employee, username) for employee, username in rows)]


def _counts(session: Session, column, condition=None) -> str:
    query = select(column, func.count()).group_by(column).order_by(func.count().desc())
    if condition is not None:
        query = query.where(condition)
    pairs = [(value or "not set", count) for value, count in session.exec(query.limit(12)).all()]
    return ", ".join(f"{value}: {count}" for value, count in pairs) or "none"


def _company_records(question: str) -> str:
    with tenant_session() as session:
        total = session.exec(select(func.count()).select_from(Employee)).one()
        recent = session.exec(select(func.count()).select_from(Employee).where(
            Employee.joining_date >= (utc_now_naive() - timedelta(days=90)).date())).one()
        pending_leave = session.exec(select(func.count()).select_from(LeaveRequest).where(LeaveRequest.status == "Pending")).one()
        open_tickets = session.exec(select(func.count()).select_from(EmployeeTicket).where(
            EmployeeTicket.status.notin_(("Resolved", "Closed")))).one()
        jobs = session.exec(select(func.count()).select_from(JobPosting)).one()
        lines = [
            "SOURCE: Live TalentForge records (company-wide, for HR)",
            f"Employees: {total} in total; {recent} joined in the last 90 days",
            f"Employees by status: {_counts(session, Employee.status)}",
            f"Employees by department: {_counts(session, Employee.department)}",
            f"Employees by designation: {_counts(session, Employee.designation)}",
            f"Leave requests waiting for a decision: {pending_leave}",
            f"Open employee tickets: {open_tickets}",
            f"Job postings: {jobs}",
            f"Applications by stage: {_counts(session, CandidateApplication.status)}",
            *_directory(session, None, question, "Employees"),
        ]
    if total > DIRECTORY_LIMIT:
        lines.append(f"The directory above is partial ({DIRECTORY_LIMIT} of {total}); the People pages list everyone.")
    return "\n".join(lines)


def _team_records(user: User, question: str) -> str:
    with tenant_session() as session:
        reports = Employee.manager_id == user.id
        size = session.exec(select(func.count()).select_from(Employee).where(reports)).one()
        if not size:
            return ("SOURCE: Live TalentForge records (your team)\n"
                    "No employees are assigned to you as their manager in TalentForge.")
        report_ids = select(Employee.id).where(reports)
        pending_leave = session.exec(select(func.count()).select_from(LeaveRequest).where(
            LeaveRequest.status == "Pending", LeaveRequest.employee_id.in_(report_ids))).one()
        lines = [
            "SOURCE: Live TalentForge records (your direct reports only)",
            f"Direct reports: {size}",
            f"By status: {_counts(session, Employee.status, reports)}",
            f"By designation: {_counts(session, Employee.designation, reports)}",
            f"Leave requests from your team waiting for a decision: {pending_leave}",
            *_directory(session, reports, question, "Your direct reports"),
        ]
    return "\n".join(lines)
