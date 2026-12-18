"""Departments are the one source of truth for which department a job or an employee belongs to.

Jobs and employees point at a department by `department_id`. Their text `department` column is only a copy of the
department's name, for display, search and older readers; `assign` keeps the two in step. Rows from before the
link (migration 0005) may still hold free text with no id: `unlinked` lists them so HR can assign them.
"""
from __future__ import annotations

from fastapi import HTTPException
from sqlmodel import Session, select

from src.models import Department, Employee, JobPosting, User

CHOOSE_DEPARTMENT = "Choose a department from the list. HR can add departments on the Departments screen."


def normalize(name: str | None) -> str:
    return " ".join((name or "").lower().split())


def find_by_name(session: Session, name: str | None) -> Department | None:
    """The active department with this name, ignoring case and spacing, if exactly one has it."""
    key = normalize(name)
    if not key:
        return None
    matches = [dept for dept in session.exec(select(Department).where(Department.is_active == True)).all()  # noqa: E712
               if normalize(dept.name) == key]
    return matches[0] if len(matches) == 1 else None


def resolve(session: Session, department_id: int | None = None, name: str | None = None) -> Department:
    """The department a request names, by id or else by exact name. 422 if neither gives an active department."""
    if department_id is not None:
        dept = session.get(Department, department_id)
        if dept is None or not dept.is_active:
            raise HTTPException(status_code=422, detail=CHOOSE_DEPARTMENT)
        return dept
    dept = find_by_name(session, name)
    if dept is None:
        raise HTTPException(status_code=422, detail=CHOOSE_DEPARTMENT)
    return dept


def assign(record: JobPosting | Employee, dept: Department) -> None:
    record.department_id = dept.id
    record.department = dept.name


def name_taken(session: Session, name: str, exclude_id: int | None = None) -> bool:
    key = normalize(name)
    return any(normalize(dept.name) == key and dept.id != exclude_id
               for dept in session.exec(select(Department)).all())


def rename_copies(session: Session, dept: Department) -> None:
    """After a rename, refresh the name copies on linked jobs and employees."""
    for model in (JobPosting, Employee):
        for record in session.exec(select(model).where(model.department_id == dept.id)).all():
            record.department = dept.name
            session.add(record)


def check_hiring_manager(session: Session, user_id: int | None) -> int | None:
    """A job's hiring manager must be an active user with the manager role."""
    if user_id is None:
        return None
    user = session.get(User, user_id)
    if user is None or user.role != "manager" or not user.is_active:
        raise HTTPException(status_code=422, detail="The hiring manager must be an active user with the manager role.")
    return user.id


def unlinked(session: Session) -> dict:
    """What HR still has to link: jobs and employees with no department, and managers who can't see any jobs."""
    jobs = session.exec(select(JobPosting).where(JobPosting.department_id.is_(None))
                        .order_by(JobPosting.created_at.desc(), JobPosting.id.desc())).all()
    rows = session.exec(
        select(Employee, User.username, User.role).join(User, User.id == Employee.user_id)
        .where(Employee.department_id.is_(None)).order_by(Employee.id)
    ).all()
    managers = session.exec(select(User).where(User.role == "manager", User.is_active == True)  # noqa: E712
                            .order_by(User.username)).all()
    profiled = set(session.exec(select(Employee.user_id).where(Employee.user_id.in_([m.id for m in managers] or [-1]))))
    heads = set(session.exec(select(Department.head_user_id).where(Department.is_active == True))) - {None}  # noqa: E712
    hiring = set(session.exec(select(JobPosting.hiring_manager_id).where(JobPosting.hiring_manager_id.is_not(None))))
    return {
        "jobs": [{"id": job.id, "title": job.title, "department_text": job.department, "status": job.status}
                 for job in jobs],
        "employees": [{"id": emp.id, "user_id": emp.user_id, "name": emp.full_name or username, "role": role,
                       "employee_code": emp.employee_code, "department_text": emp.department}
                      for emp, username, role in rows],
        "managers_without_profile": [
            {"user_id": m.id, "username": m.username, "heads_a_department": m.id in heads,
             "hiring_manager_for_a_job": m.id in hiring}
            for m in managers if m.id not in profiled
        ],
    }


def create_staff_profile(session: Session, user_id: int, dept: Department, employee_code: str | None) -> Employee:
    """An employee profile for an existing staff account (managers and HR are often created without one)."""
    user = session.get(User, user_id)
    if user is None or user.role not in ("employee", "manager", "hr"):
        raise HTTPException(status_code=404, detail="Staff user not found.")
    if session.exec(select(Employee).where(Employee.user_id == user_id)).first():
        raise HTTPException(status_code=409, detail="This user already has an employee profile.")
    from src.services.recruitment.hire import _next_employee_code  # same TF-00001 codes as hiring

    code = (employee_code or "").strip() or _next_employee_code(session)
    if session.exec(select(Employee).where(Employee.employee_code == code)).first():
        raise HTTPException(status_code=409, detail="That employee code is already in use.")
    employee = Employee(user_id=user_id, employee_code=code, full_name=user.username)
    assign(employee, dept)
    session.add(employee)
    return employee


def staff(session: Session) -> list[dict]:
    """Active managers and HR users with their department, whether or not they have an employee profile."""
    rows = session.exec(
        select(User, Employee.department_id, Employee.department)
        .outerjoin(Employee, Employee.user_id == User.id)
        .where(User.role.in_(("manager", "hr")), User.is_active == True)  # noqa: E712
        .order_by(User.username)
    ).all()
    return [{"user_id": user.id, "username": user.username, "role": user.role,
             "department_id": department_id, "department": department or ""}
            for user, department_id, department in rows]
