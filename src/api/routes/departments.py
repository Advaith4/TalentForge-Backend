
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from src.api.dependencies import get_current_user, require_roles
from src.database.connection import get_session
from src.models import Department, Employee, JobPosting, User
from src.services.workforce import departments as dept_service
from src.shared.time import utc_now_naive

router = APIRouter(prefix="/api/departments", tags=["departments"])

class DepartmentCreate(BaseModel):
    name: str = Field(max_length=120)
    description: str = Field(default="", max_length=500)
    head_user_id: int | None = None

class DepartmentUpdate(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    description: str | None = Field(default=None, max_length=500)
    head_user_id: int | None = None
    is_active: bool | None = None


class DepartmentAssignReq(BaseModel):
    job_ids: list[int] = Field(default_factory=list, max_length=500)
    employee_ids: list[int] = Field(default_factory=list, max_length=500)


class StaffProfileReq(BaseModel):
    user_id: int
    employee_code: str | None = Field(default=None, max_length=40)


def _check_head(session: Session, head_user_id: int | None) -> None:
    if head_user_id is None:
        return
    head = session.get(User, head_user_id)
    if head is None or head.role not in ("manager", "hr", "admin") or not head.is_active:
        raise HTTPException(status_code=422, detail="The department head must be an active manager, HR or admin user.")

def _dept_payload(dept: Department, session: Session) -> dict:
    head_name = ""
    if dept.head_user_id:
        user = session.get(User, dept.head_user_id)
        head_name = user.username if user else ""
    # count employees
    from src.models import Employee
    count = len(session.exec(select(Employee).where(Employee.department_id == dept.id)).all())
    return {
        "id": dept.id,
        "name": dept.name,
        "description": dept.description,
        "head_user_id": dept.head_user_id,
        "head_name": head_name,
        "is_active": dept.is_active,
        "employee_count": count,
        "created_at": dept.created_at.isoformat(),
    }

@router.get("")
def list_departments(session: Session = Depends(get_session), current_user: User = Depends(get_current_user)):
    depts = session.exec(select(Department).order_by(Department.name)).all()
    return [_dept_payload(d, session) for d in depts]

@router.post("", status_code=201)
def create_department(body: DepartmentCreate, session: Session = Depends(get_session), current_user: User = Depends(require_roles("hr"))):
    body.name = " ".join(body.name.split())
    if not body.name:
        raise HTTPException(status_code=422, detail="Enter a department name.")
    if dept_service.name_taken(session, body.name):
        raise HTTPException(status_code=409, detail="Department already exists.")
    _check_head(session, body.head_user_id)
    dept = Department(**body.model_dump())
    session.add(dept)
    session.commit()
    session.refresh(dept)
    return _dept_payload(dept, session)

@router.put("/{dept_id}")
def update_department(dept_id: int, body: DepartmentUpdate, session: Session = Depends(get_session), current_user: User = Depends(require_roles("hr"))):
    dept = session.get(Department, dept_id)
    if not dept:
        raise HTTPException(status_code=404, detail="Department not found.")
    changes = body.model_dump(exclude_none=True)
    if "name" in changes:
        changes["name"] = " ".join(changes["name"].split())
        if not changes["name"]:
            raise HTTPException(status_code=422, detail="Enter a department name.")
        if dept_service.name_taken(session, changes["name"], exclude_id=dept.id):
            raise HTTPException(status_code=409, detail="Department already exists.")
    _check_head(session, changes.get("head_user_id"))
    renamed = "name" in changes and changes["name"] != dept.name
    for k, v in changes.items():
        setattr(dept, k, v)
    dept.updated_at = utc_now_naive()
    session.add(dept)
    if renamed:
        dept_service.rename_copies(session, dept)
    session.commit()
    session.refresh(dept)
    return _dept_payload(dept, session)

@router.delete("/{dept_id}")
def deactivate_department(dept_id: int, session: Session = Depends(get_session), current_user: User = Depends(require_roles("hr"))):
    dept = session.get(Department, dept_id)
    if not dept:
        raise HTTPException(status_code=404, detail="Department not found.")
    dept.is_active = False
    dept.updated_at = utc_now_naive()
    session.add(dept)
    session.commit()
    return {"ok": True}


@router.get("/staff")
def list_staff(session: Session = Depends(get_session), current_user: User = Depends(require_roles("hr"))):
    """Active managers and HR users, for choosing department heads and hiring managers."""
    return dept_service.staff(session)


@router.get("/unlinked")
def list_unlinked(session: Session = Depends(get_session), current_user: User = Depends(require_roles("hr"))):
    """Jobs and employees with no department, and managers with no employee profile, for HR to fix."""
    return dept_service.unlinked(session)


@router.post("/{dept_id}/assign")
def assign_to_department(dept_id: int, body: DepartmentAssignReq, session: Session = Depends(get_session),
                         current_user: User = Depends(require_roles("hr"))):
    """Put jobs and employees into this department (any earlier department is replaced)."""
    dept = dept_service.resolve(session, department_id=dept_id)
    jobs = session.exec(select(JobPosting).where(JobPosting.id.in_(body.job_ids or [-1]))).all()
    employees = session.exec(select(Employee).where(Employee.id.in_(body.employee_ids or [-1]))).all()
    missing = (len(set(body.job_ids)) - len(jobs)) + (len(set(body.employee_ids)) - len(employees))
    if missing:
        raise HTTPException(status_code=404, detail="Some of those jobs or employees no longer exist. Refresh and try again.")
    for record in [*jobs, *employees]:
        dept_service.assign(record, dept)
        session.add(record)
    session.commit()
    for job in jobs:
        _sync_job(job)
    return {"department_id": dept.id, "jobs": len(jobs), "employees": len(employees)}


@router.post("/{dept_id}/staff-profile", status_code=201)
def create_staff_profile(dept_id: int, body: StaffProfileReq, session: Session = Depends(get_session),
                         current_user: User = Depends(require_roles("hr"))):
    """Give an existing staff account (for example a manager) an employee profile in this department."""
    dept = dept_service.resolve(session, department_id=dept_id)
    employee = dept_service.create_staff_profile(session, body.user_id, dept, body.employee_code)
    session.commit()
    session.refresh(employee)
    return {"id": employee.id, "user_id": employee.user_id, "employee_code": employee.employee_code,
            "department_id": employee.department_id, "department": employee.department}


def _sync_job(job: JobPosting) -> None:
    from src.api.routes.jobs import _sync_job_to_rag  # the job text in search carries the department name

    _sync_job_to_rag(job)
