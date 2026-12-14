from typing import Annotated

from fastapi import APIRouter, Depends
from sqlmodel import Session

from src.api.dependencies import require_roles
from src.database.connection import get_session
from src.models import User
from src.services.dashboard.candidate import candidate_projection
from src.services.dashboard.hr import hr_projection
from src.services.dashboard.reviews import review_projection

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])
DashboardSession = Annotated[Session, Depends(get_session)]
RecruitmentViewer = Annotated[User, Depends(require_roles("hr", "manager"))]
CandidateViewer = Annotated[User, Depends(require_roles("candidate"))]


@router.get("/hr")
def hr_dashboard(session: DashboardSession, current_user: RecruitmentViewer):
    return hr_projection(session)


@router.get("/candidate")
def candidate_dashboard(session: DashboardSession, current_user: CandidateViewer):
    return candidate_projection(session, current_user.id)


@router.get("/hr/reviews")
def get_hr_reviews(session: DashboardSession, current_user: RecruitmentViewer):
    return review_projection(session)
