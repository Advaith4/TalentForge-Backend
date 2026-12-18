"""The HR dashboard and review queue read their data in parallel; check they still return the right rows."""
import os
import uuid
from datetime import date, timedelta

os.environ["AUTO_CREATE_DB_SCHEMA"] = "true"

import pytest
from sqlmodel import Session

from src.database.connection import create_db_and_tables, engine
from src.models import (
    ApplicationAIAnalysis,
    CandidateApplication,
    CandidateDocument,
    CandidateProfile,
    Employee,
    EmployeeDocument,
    EmployeeOnboarding,
    EmployeeProfile,
    InterviewIntelligenceReport,
    InterviewSession,
    JobPosting,
    OnboardingTemplate,
    TrainingAssignment,
    TrainingProgram,
    User,
)
from src.services.dashboard.hr import hr_projection
from src.services.dashboard.reviews import review_projection

pytestmark = pytest.mark.integration
create_db_and_tables()


def _add(session, row):
    session.add(row)
    session.flush()
    return row


def _user(session, role):
    return _add(session, User(username=f"{role}_{uuid.uuid4().hex[:10]}", hashed_password="x", role=role))


@pytest.fixture()
def seeded():
    with Session(engine) as s:
        hr = _user(s, "hr")
        candidate = _user(s, "candidate")
        planned_user, unplanned_user = _user(s, "employee"), _user(s, "employee")
        planned = _add(s, Employee(user_id=planned_user.id, employee_code=uuid.uuid4().hex[:12], full_name="Planned Person"))
        unplanned = _add(s, Employee(user_id=unplanned_user.id, employee_code=uuid.uuid4().hex[:12], full_name="Unplanned Person"))
        template = _add(s, OnboardingTemplate(name="Starter", created_by=hr.id))
        _add(s, EmployeeOnboarding(employee_id=planned.id, template_id=template.id, assigned_by=hr.id))

        _add(s, CandidateProfile(user_id=candidate.id, full_name="Casey Candidate", is_complete=True, completion_percent=100))
        _add(s, EmployeeProfile(user_id=planned_user.id, employee_id=planned.id, is_complete=True))
        _add(s, EmployeeProfile(user_id=unplanned_user.id, employee_id=unplanned.id, is_complete=False, completion_percent=40))
        _add(s, CandidateDocument(user_id=candidate.id, document_type="ID", original_filename="id.pdf"))
        _add(s, EmployeeDocument(user_id=planned_user.id, document_type="ID", original_filename="emp.pdf"))

        program = _add(s, TrainingProgram(title="Safety basics", created_by=hr.id))
        overdue = _add(s, TrainingAssignment(program_id=program.id, employee_id=planned.id, assigned_by=hr.id,
                                             due_date=date.today() - timedelta(days=3)))
        _add(s, TrainingAssignment(program_id=program.id, employee_id=unplanned.id, assigned_by=hr.id,
                                   due_date=date.today() - timedelta(days=3), status="Completed"))

        job = _add(s, JobPosting(title="Data Analyst", description="Analyse", department="Ops", created_by=hr.id))
        application = _add(s, CandidateApplication(candidate_user_id=candidate.id, job_id=job.id, resume_text="CV"))
        _add(s, ApplicationAIAnalysis(application_id=application.id, fit_score=81))
        interview = _add(s, InterviewSession(user_id=candidate.id, session_token=uuid.uuid4().hex, role="Analyst",
                                             application_id=application.id, status="completed", avg_score=7.5))
        _add(s, InterviewIntelligenceReport(application_id=application.id, candidate_id=candidate.id,
                                            session_id=interview.id, overall_score=78, executive_summary="Solid"))
        s.commit()
        return {
            "candidate": candidate.id, "planned": planned.id, "unplanned": unplanned.id,
            "overdue": overdue.id, "application": application.id, "job": job.id,
        }


def test_review_queue_lists_seeded_work(seeded):
    with Session(engine) as s:
        result = review_projection(s)

    pending = {(p["type"], p["user_id"]) for p in result["pending_profiles"]}
    assert ("Candidate", seeded["candidate"]) in pending
    assert any(p["name"] == "Planned Person" for p in result["pending_profiles"])
    assert not any(p["name"] == "Unplanned Person" for p in result["pending_profiles"])

    documents = {(d["kind"], d["original_filename"]) for d in result["pending_documents"]}
    assert {("candidate", "id.pdf"), ("employee", "emp.pdf")} <= documents

    waiting = {row["employee_id"] for row in result["pending_onboarding_assignments"]}
    assert seeded["unplanned"] in waiting and seeded["planned"] not in waiting

    overdue = [t for t in result["overdue_trainings"] if t["id"] == seeded["overdue"]]
    assert overdue == [{
        "id": seeded["overdue"], "employee_id": seeded["planned"], "name": "Planned Person",
        "program_title": "Safety basics", "due_date": (date.today() - timedelta(days=3)).isoformat(),
        "status": "Not Started", "progress_percent": 0,
    }]
    assert not any(t["employee_id"] == seeded["unplanned"] for t in result["overdue_trainings"])
    assert any(e["name"] == "Unplanned Person" for e in result["incomplete_employees"])


def test_hr_dashboard_joins_application_details(seeded):
    with Session(engine) as s:
        result = hr_projection(s)

    application = next(a for a in result["applications"] if a["id"] == seeded["application"])
    assert application["job_title"] == "Data Analyst"
    assert application["candidate_user_id"] == seeded["candidate"]
    assert application["candidate_username"].startswith("candidate_")
    assert application["ai_analysis"]["fit_score"] == 81
    interview = application["interview_analysis"]
    assert (interview["status"], interview["avg_score"]) == ("completed", 7.5)
    assert (interview["ai_summary"], interview["overall_score"]) == ("Solid", 78)
    assert any(j["id"] == seeded["job"] for j in result["jobs"])
    assert any(c["id"] == seeded["candidate"] for c in result["candidates"])
