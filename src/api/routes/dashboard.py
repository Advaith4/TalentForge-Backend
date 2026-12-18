from typing import Annotated

from fastapi import APIRouter, Depends
from sqlmodel import Session

from src.api.dependencies import require_roles
from src.database.connection import get_session
from src.models import User
from src.services.dashboard.candidate import candidate_projection
from src.services.dashboard.hr import hr_projection
from src.services.dashboard.reviews import review_projection
from src.services.recruitment import scope

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])
DashboardSession = Annotated[Session, Depends(get_session)]
RecruitmentViewer = Annotated[User, Depends(require_roles("hr", "manager"))]
CandidateViewer = Annotated[User, Depends(require_roles("candidate"))]


@router.get("/hr")
def hr_dashboard(session: DashboardSession, current_user: RecruitmentViewer):
    return hr_projection(session, job_condition=scope.job_condition(session, current_user))


@router.get("/candidate")
def candidate_dashboard(session: DashboardSession, current_user: CandidateViewer):
    return candidate_projection(session, current_user.id)


@router.get("/hr/reviews")
def get_hr_reviews(session: DashboardSession, current_user: RecruitmentViewer):
    if current_user.role == "manager":
        # Profile and document reviews, onboarding and training follow-ups are HR's queue, across all departments.
        return {"pending_profiles": [], "pending_documents": [], "pending_onboarding_assignments": [],
                "overdue_trainings": [], "incomplete_candidates": [], "incomplete_employees": []}
    return review_projection(session)
