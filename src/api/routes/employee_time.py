from fastapi import APIRouter, Depends, Query
from sqlmodel import Session

from src.api.dependencies import require_roles
from src.database.connection import get_session
from src.models import User
from src.services.workforce import commands, queries
from src.services.workforce.schemas import LeaveCreateReq, LeaveDecisionReq
from src.shared.pagination import paginate_sequence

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
    status: str | None = None,
    page: int | None = Query(default=None, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager")),
):
    rows = queries.list_leave_requests(session)
    if status and status.lower() != "all":
        rows = [r for r in rows if str(r.get("status", "")).lower() == status.lower()]
    if page is not None:
        return paginate_sequence(rows, page, page_size)
    return rows


@router.post("/leave/{leave_id}/decision")
def decide_leave_request(
    leave_id: int,
    req: LeaveDecisionReq,
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("hr", "manager")),
):
    return commands.decide_leave_request(leave_id, req, session, current_user.id)
