from datetime import date
from typing import Any

from fastapi import HTTPException
from sqlmodel import Session, select

from src.models import AttendanceRecord, Employee, LeaveRequest, User


def _get_employee_for_user(session: Session, user_id: int) -> Employee:
    employee = session.exec(select(Employee).where(Employee.user_id == user_id)).first()
    if not employee:
        raise HTTPException(status_code=404, detail="Employee profile not found")
    return employee


def _today_attendance(session: Session, employee: Employee) -> AttendanceRecord | None:
    return session.exec(
        select(AttendanceRecord)
        .where(AttendanceRecord.employee_id == employee.id)
        .where(AttendanceRecord.work_date == date.today())
        .order_by(AttendanceRecord.created_at.desc())
    ).first()


def _attendance_payload(record: AttendanceRecord) -> dict[str, Any]:
    return {
        "id": record.id,
        "employee_id": record.employee_id,
        "user_id": record.user_id,
        "work_date": record.work_date.isoformat() if record.work_date else None,
        "check_in": record.check_in.isoformat() + "Z" if record.check_in else None,
        "check_out": record.check_out.isoformat() + "Z" if record.check_out else None,
        "status": record.status,
    }


def _leave_payload(session: Session, leave: LeaveRequest) -> dict[str, Any]:
    employee = session.get(Employee, leave.employee_id)
    user = session.get(User, leave.user_id)
    return leave_payload(leave, employee, user)


def leave_payload(leave: LeaveRequest, employee: Employee | None, user: User | None) -> dict[str, Any]:
    return {
        "id": leave.id,
        "employee_id": leave.employee_id,
        "employee_code": employee.employee_code if employee else "",
        "username": user.username if user else "",
        "leave_type": leave.leave_type,
        "start_date": leave.start_date.isoformat() if leave.start_date else None,
        "end_date": leave.end_date.isoformat() if leave.end_date else None,
        "reason": leave.reason,
        "status": leave.status,
        "manager_note": leave.manager_note,
        "decided_by": leave.decided_by,
        "created_at": leave.created_at.isoformat() + "Z" if leave.created_at else None,
        "updated_at": leave.updated_at.isoformat() + "Z" if leave.updated_at else None,
    }
