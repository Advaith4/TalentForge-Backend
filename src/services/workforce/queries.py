from sqlmodel import Session, select

from src.models import AttendanceRecord, Employee, LeaveRequest, User

from .projections import (
    _attendance_payload,
    _get_employee_for_user,
    _leave_payload,
    leave_payload,
)


def attendance_history(session: Session, user_id: int):
    employee = _get_employee_for_user(session, user_id)
    records = session.exec(
        select(AttendanceRecord)
        .where(AttendanceRecord.employee_id == employee.id)
        .order_by(AttendanceRecord.work_date.desc(), AttendanceRecord.created_at.desc())
    ).all()
    return [_attendance_payload(record) for record in records]


def my_leave_requests(session: Session, user_id: int):
    employee = _get_employee_for_user(session, user_id)
    requests = session.exec(
        select(LeaveRequest)
        .where(LeaveRequest.employee_id == employee.id)
        .order_by(LeaveRequest.created_at.desc())
    ).all()
    return [_leave_payload(session, item) for item in requests]


def list_leave_requests(session: Session):
    requests = session.exec(select(LeaveRequest).order_by(LeaveRequest.created_at.desc())).all()
    # Batch-fetch related employees and users to avoid N+1 queries
    emp_ids = list({r.employee_id for r in requests if r.employee_id})
    user_ids = list({r.user_id for r in requests if r.user_id})
    emps_by_id: dict[int, Employee] = {}
    users_by_id: dict[int, User] = {}
    if emp_ids:
        for e in session.exec(select(Employee).where(Employee.id.in_(emp_ids))).all():
            emps_by_id[e.id] = e
    if user_ids:
        for u in session.exec(select(User).where(User.id.in_(user_ids))).all():
            users_by_id[u.id] = u
    return [
        leave_payload(request, emps_by_id.get(request.employee_id), users_by_id.get(request.user_id))
        for request in requests
    ]
