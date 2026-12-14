from fastapi import APIRouter, Depends
from sqlmodel import Session

from src.api.dependencies import require_roles
from src.database.connection import get_session
from src.models import User
from src.services.workforce import commands, queries
from src.services.workforce.schemas import LeaveCreateReq, LeaveDecisionReq

router = APIRouter()


@router.post("/attendance/check-in", status_code=201)
def check_in(
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("employee")),
):
    return commands.check_in(session, current_user.id)


@router.post("/attendance/check-out")
def check_out(
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("employee")),
):
    return commands.check_out(session, current_user.id)


@router.get("/attendance")
def attendance_history(
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("employee")),
):
    return queries.attendance_history(session, current_user.id)


@router.post("/leave", status_code=201)
def submit_leave(
    req: LeaveCreateReq,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("employee")),
):
    return commands.submit_leave(req, session, current_user.id)


@router.get("/leave/me")
def my_leave_requests(
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("employee")),
):
    return queries.my_leave_requests(session, current_user.id)


@router.get("/leave")
def list_leave_requests(
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager")),
):
    return queries.list_leave_requests(session)


@router.post("/leave/{leave_id}/decision")
def decide_leave_request(
    leave_id: int,
    req: LeaveDecisionReq,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager")),
):
    return commands.decide_leave_request(leave_id, req, session, current_user.id)
