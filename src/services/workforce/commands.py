from datetime import date

from fastapi import HTTPException
from sqlmodel import Session, select

from src.models import AttendanceRecord, LeaveRequest
from src.shared.time import utc_now_naive

from .projections import (
    _attendance_payload,
    _get_employee_for_user,
    _leave_payload,
    _today_attendance,
)
from .schemas import LeaveCreateReq, LeaveDecisionReq


def check_in(session: Session, user_id: int):
    employee = _get_employee_for_user(session, user_id)
    existing = _today_attendance(session, employee)
    if existing and existing.check_out is None:
        return {"success": True, "attendance": _attendance_payload(existing)}
    if existing and existing.check_out is not None:
        raise HTTPException(status_code=409, detail="Attendance is already completed for today.")

    now = utc_now_naive()
    record = AttendanceRecord(
        employee_id=employee.id,
        user_id=user_id,
        work_date=date.today(),
        check_in=now,
        status="Checked In",
        created_at=now,
        updated_at=now,
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return {"success": True, "attendance": _attendance_payload(record)}


def check_out(session: Session, user_id: int):
    employee = _get_employee_for_user(session, user_id)
    record = _today_attendance(session, employee)
    if not record:
        raise HTTPException(status_code=400, detail="Check in before checking out.")
    if record.check_out is not None:
        return {"success": True, "attendance": _attendance_payload(record)}

    record.check_out = utc_now_naive()
    record.status = "Completed"
    record.updated_at = utc_now_naive()
    session.add(record)
    session.commit()
    session.refresh(record)
    return {"success": True, "attendance": _attendance_payload(record)}


def submit_leave(req: LeaveCreateReq, session: Session, user_id: int):
    if req.end_date < req.start_date:
        raise HTTPException(status_code=400, detail="End date cannot be before start date.")

    employee = _get_employee_for_user(session, user_id)

    # Check for identical duplicate leave request (same start and end date)
    duplicate = session.exec(
        select(LeaveRequest)
        .where(LeaveRequest.employee_id == employee.id)
        .where(LeaveRequest.start_date == req.start_date)
        .where(LeaveRequest.end_date == req.end_date)
        .where(LeaveRequest.status != "Rejected")
    ).first()
    if duplicate:
        raise HTTPException(
            status_code=409,
            detail="A leave request for these dates is already pending or approved."
        )

    now = utc_now_naive()
    leave = LeaveRequest(
        employee_id=employee.id,
        user_id=user_id,
        leave_type=req.leave_type.strip() or "General",
        start_date=req.start_date,
        end_date=req.end_date,
        reason=req.reason.strip(),
        status="Pending",
        created_at=now,
        updated_at=now,
    )
    session.add(leave)
    session.commit()
    session.refresh(leave)
    return {"success": True, "leave": _leave_payload(session, leave)}


def decide_leave_request(leave_id: int, req: LeaveDecisionReq, session: Session, user_id: int):
    leave = session.get(LeaveRequest, leave_id)
    if not leave:
        raise HTTPException(status_code=404, detail="Leave request not found")
    leave.status = req.status
    leave.manager_note = req.manager_note.strip() or None
    leave.decided_by = user_id
    leave.updated_at = utc_now_naive()
    session.add(leave)
    session.commit()
    session.refresh(leave)
    return {"success": True, "leave": _leave_payload(session, leave)}
