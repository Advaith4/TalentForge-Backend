from dataclasses import dataclass

from src.models import User
from src.services.rag.chroma_service import DEFAULT_COLLECTIONS

PUBLIC_COLLECTIONS = ("company_policies", "job_descriptions")
PRIVATE_CANDIDATE_COLLECTIONS = ("candidate_profiles", "interview_reports")
EMPLOYEE_COLLECTIONS = ("company_policies", "employee_knowledge")
HR_COLLECTIONS = DEFAULT_COLLECTIONS
HR_ROLES = {"hr", "admin", "manager"}


@dataclass(frozen=True)
class RAGAccessPlan:
    collections: list[str]
    filters: dict[str, dict]


class RAGAccessControl:
    def build_plan(self, user: User, requested_collections: list[str] | None = None) -> RAGAccessPlan:
        requested = requested_collections or []
        invalid = [collection for collection in requested if collection not in DEFAULT_COLLECTIONS]
        if invalid:
            raise ValueError(f"Unsupported RAG collection(s): {', '.join(invalid)}")

        allowed = self._allowed_collections(user)
        selected = requested or allowed
        denied = [collection for collection in selected if collection not in allowed]
        if denied:
            raise PermissionError(f"Unauthorized RAG collection(s): {', '.join(denied)}")

        filters: dict[str, dict] = {}
        if user.role == "candidate":
            if "job_descriptions" in selected:
                filters["job_descriptions"] = {"status": "OPEN"}
            user_filter = {"user_id": str(user.id)}
            for collection in PRIVATE_CANDIDATE_COLLECTIONS:
                if collection in selected:
                    filters[collection] = user_filter
        if user.role == "manager":
            # Candidate profiles and interview reports only for jobs in the manager's own department
            # (see services/recruitment/scope.py). Job descriptions are public, so they stay unfiltered.
            job_ids = [str(job_id) for job_id in self._manager_job_ids(user)]
            for collection in PRIVATE_CANDIDATE_COLLECTIONS:
                if collection in selected:
                    filters[collection] = {"job_id": {"$in": job_ids}}
        return RAGAccessPlan(collections=list(selected), filters=filters)

    def _manager_job_ids(self, user: User) -> list[int]:
        from sqlmodel import Session

        from src.database.connection import engine
        from src.services.recruitment import scope

        with Session(engine) as session:
            return scope.visible_job_ids(session, user) or []

    def _allowed_collections(self, user: User) -> list[str]:
        if user.role in HR_ROLES:
            return list(HR_COLLECTIONS)
        if user.role == "candidate":
            return list(PUBLIC_COLLECTIONS + PRIVATE_CANDIDATE_COLLECTIONS)
        if user.role == "employee":
            return list(EMPLOYEE_COLLECTIONS)
        return list(PUBLIC_COLLECTIONS)
