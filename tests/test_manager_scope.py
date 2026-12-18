"""Managers see hiring data for jobs in their department, departments they head, and jobs they hire for."""
import os
import uuid

os.environ["AUTO_CREATE_DB_SCHEMA"] = "true"

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from src.core.security import create_access_token
from src.database.connection import create_db_and_tables, engine
from src.main import app
from src.models import CandidateApplication, Department, Employee, InterviewSession, JobPosting, User
from src.services.rag.access_control import RAGAccessControl

pytestmark = pytest.mark.integration
create_db_and_tables()
client = TestClient(app)


def _user(session, role):
    user = User(username=f"{role}_{uuid.uuid4().hex[:10]}", hashed_password="x", role=role)
    session.add(user)
    session.flush()
    return user


def _ref(user):
    return {"id": user.id, "username": user.username, "role": user.role}


def _headers(user):
    return {"Authorization": f"Bearer {create_access_token(user['id'], user['username'], user['role'])}"}


@pytest.fixture()
def world():
    """Departments eng and fin, each with a manager, a job and one interviewed applicant; plus a department head,
    a manager who is only a job's hiring manager, and a manager with no profile."""
    tag = uuid.uuid4().hex[:8]
    out = {"tag": tag}
    with Session(engine) as s:
        hr = _user(s, "hr")
        out["hr"] = _ref(hr)
        for key in ("eng", "fin"):
            dept = Department(name=f"{key} {tag}")
            s.add(dept)
            manager = _user(s, "manager")
            s.flush()
            s.add(Employee(user_id=manager.id, employee_code=f"M{key}{tag}", department_id=dept.id,
                           department=dept.name))
            job = JobPosting(title=f"{key} role {tag}", description="Work", department_id=dept.id,
                             department=dept.name, created_by=hr.id)
            s.add(job)
            s.flush()
            candidate = _user(s, "candidate")
            application = CandidateApplication(candidate_user_id=candidate.id, job_id=job.id, resume_text="CV")
            s.add(application)
            s.flush()
            interview = InterviewSession(user_id=candidate.id, session_token=uuid.uuid4().hex, role=job.title,
                                         application_id=application.id, status="completed", avg_score=7)
            s.add(interview)
            s.flush()
            out[key] = {"dept": dept.id, "manager": _ref(manager), "job": job.id, "candidate": candidate.id,
                        "application": application.id, "interview": interview.id}
        head = _user(s, "manager")  # heads fin, has no profile
        s.get(Department, out["fin"]["dept"]).head_user_id = head.id
        out["head"] = _ref(head)
        hiring = _user(s, "manager")  # no profile, hiring manager for the eng job
        s.get(JobPosting, out["eng"]["job"]).hiring_manager_id = hiring.id
        out["hiring"] = _ref(hiring)
        out["lost"] = _ref(_user(s, "manager"))  # no profile, no links
        s.commit()
    return out


def _ids(rows, field="id"):
    return {row[field] for row in rows}


def _visible_apps(user):
    return _ids(client.get("/api/applications", headers=_headers(user)).json())


def test_lists_show_only_the_managers_department(world):
    eng = _headers(world["eng"]["manager"])
    tag = world["tag"]

    assert world["eng"]["application"] in _visible_apps(world["eng"]["manager"])
    assert world["fin"]["application"] not in _visible_apps(world["eng"]["manager"])

    jobs = [job for job in client.get("/api/jobs", headers=eng).json() if tag in job["title"]]
    assert _ids(jobs) == {world["eng"]["job"]}

    candidates = client.get("/api/candidates", headers=eng).json()
    assert world["eng"]["candidate"] in _ids(candidates) and world["fin"]["candidate"] not in _ids(candidates)

    dashboard = client.get("/api/dashboard/hr", headers=eng).json()
    assert world["fin"]["application"] not in _ids(dashboard["applications"])
    assert world["fin"]["job"] not in _ids(dashboard["jobs"])
    assert world["fin"]["candidate"] not in _ids(dashboard["candidates"])

    board = client.get("/api/pipeline", headers=eng).json()
    cards = [card for column in board["stages"] for card in column["cards"]]
    assert world["fin"]["application"] not in _ids(cards)

    leaderboard = client.get("/api/interview/intelligence/leaderboard", headers=eng).json()
    rows = leaderboard["leaderboard"] if isinstance(leaderboard, dict) else leaderboard
    assert world["fin"]["candidate"] not in _ids(rows, "candidate_id")
    assert world["eng"]["candidate"] in _ids(rows, "candidate_id")


def test_department_head_and_hiring_manager_see_their_jobs(world):
    head = _visible_apps(world["head"])
    assert world["fin"]["application"] in head and world["eng"]["application"] not in head
    hiring = _visible_apps(world["hiring"])
    assert world["eng"]["application"] in hiring and world["fin"]["application"] not in hiring


def test_other_departments_records_answer_404(world):
    eng = _headers(world["eng"]["manager"])
    fin = world["fin"]
    assert client.get(f"/api/applications/{fin['application']}/stage-history", headers=eng).status_code == 404
    assert client.get(f"/api/applications/rankings/{fin['job']}", headers=eng).status_code == 404
    assert client.get(f"/api/candidates/{fin['candidate']}", headers=eng).status_code == 404
    assert client.post(f"/api/jobs/{fin['job']}/close", headers=eng).status_code == 404
    assert client.get(f"/api/interview/intelligence/report/{fin['candidate']}", headers=eng).status_code == 404
    assert client.get(f"/api/interview/intelligence/followup-questions/{fin['interview']}",
                      headers=eng).status_code == 404

    own = world["eng"]
    assert client.get(f"/api/applications/{own['application']}/stage-history", headers=eng).status_code == 200
    assert client.get(f"/api/candidates/{own['candidate']}", headers=eng).status_code == 200


def test_hr_still_sees_everything(world):
    assert {world["eng"]["application"], world["fin"]["application"]} <= _visible_apps(world["hr"])
    assert client.get(f"/api/candidates/{world['fin']['candidate']}", headers=_headers(world["hr"])).status_code == 200


def test_manager_without_links_sees_no_hiring_data(world):
    lost = _headers(world["lost"])
    assert client.get("/api/applications", headers=lost).json() == []
    assert client.get("/api/candidates", headers=lost).json() == []
    assert client.get(f"/api/candidates/{world['eng']['candidate']}", headers=lost).status_code == 404


def test_manager_rag_plan_filters_candidate_documents(world):
    manager = User(id=world["eng"]["manager"]["id"], username="m", hashed_password="x", role="manager")
    plan = RAGAccessControl().build_plan(manager)
    expected = {"job_id": {"$in": [str(world["eng"]["job"])]}}
    assert plan.filters["candidate_profiles"] == expected
    assert plan.filters["interview_reports"] == expected
    assert "job_descriptions" not in plan.filters


def test_jobs_need_a_listed_department(world):
    hr = _headers(world["hr"])
    base = {"title": "Analyst", "description": "Numbers"}
    assert client.post("/api/jobs", headers=hr, json=base).status_code == 422
    assert client.post("/api/jobs", headers=hr, json={**base, "department": "cse"}).status_code == 422
    by_name = client.post("/api/jobs", headers=hr, json={**base, "department": f"  FIN {world['tag']} "})
    assert by_name.status_code == 201, by_name.text
    assert by_name.json()["department_id"] == world["fin"]["dept"]
    assert by_name.json()["department"] == f"fin {world['tag']}"

    job_id = by_name.json()["id"]
    bad_manager = client.put(f"/api/jobs/{job_id}", headers=hr, json={"hiring_manager_id": world["hr"]["id"]})
    assert bad_manager.status_code == 422
    moved = client.put(f"/api/jobs/{job_id}", headers=hr,
                       json={"department_id": world["eng"]["dept"], "hiring_manager_id": world["lost"]["id"]})
    assert moved.json()["department_id"] == world["eng"]["dept"]
    assert moved.json()["hiring_manager_id"] == world["lost"]["id"]
    cleared = client.put(f"/api/jobs/{job_id}", headers=hr, json={"hiring_manager_id": None})
    assert cleared.json()["hiring_manager_id"] is None


def test_hr_fixes_unlinked_records(world):
    hr = _headers(world["hr"])
    with Session(engine) as s:
        legacy = JobPosting(title=f"Legacy {world['tag']}", description="Old", department="cse",
                            created_by=world["hr"]["id"])
        s.add(legacy)
        s.commit()
        legacy_id = legacy.id

    unlinked = client.get("/api/departments/unlinked", headers=hr).json()
    assert legacy_id in _ids(unlinked["jobs"])
    no_profile = _ids(unlinked["managers_without_profile"], "user_id")
    assert {world["lost"]["id"], world["head"]["id"]} <= no_profile
    head_row = next(m for m in unlinked["managers_without_profile"] if m["user_id"] == world["head"]["id"])
    assert head_row["heads_a_department"] is True

    assigned = client.post(f"/api/departments/{world['eng']['dept']}/assign", headers=hr,
                           json={"job_ids": [legacy_id]})
    assert assigned.json()["jobs"] == 1
    assert legacy_id in _ids(client.get("/api/jobs", headers=_headers(world["eng"]["manager"])).json())

    profile = client.post(f"/api/departments/{world['fin']['dept']}/staff-profile", headers=hr,
                          json={"user_id": world["lost"]["id"]})
    assert profile.status_code == 201, profile.text
    assert world["fin"]["application"] in _visible_apps(world["lost"])
    again = client.post(f"/api/departments/{world['fin']['dept']}/staff-profile", headers=hr,
                        json={"user_id": world["lost"]["id"]})
    assert again.status_code == 409

    manager = _headers(world["eng"]["manager"])
    assert client.get("/api/departments/unlinked", headers=manager).status_code == 403


def test_department_names_are_unique_ignoring_case_and_renames_carry_over(world):
    hr = _headers(world["hr"])
    assert client.post("/api/departments", headers=hr, json={"name": f"  ENG {world['tag']}"}).status_code == 409
    renamed = client.put(f"/api/departments/{world['eng']['dept']}", headers=hr,
                         json={"name": f"Platform {world['tag']}"})
    assert renamed.status_code == 200
    with Session(engine) as s:
        assert s.get(JobPosting, world["eng"]["job"]).department == f"Platform {world['tag']}"
        employee = s.exec(select(Employee).where(Employee.user_id == world["eng"]["manager"]["id"])).one()
        assert employee.department == f"Platform {world['tag']}"


def test_staff_list_includes_managers_without_profiles(world):
    staff = client.get("/api/departments/staff", headers=_headers(world["hr"])).json()
    by_id = {row["user_id"]: row for row in staff}
    assert by_id[world["lost"]["id"]]["department_id"] is None
    assert by_id[world["eng"]["manager"]["id"]]["department_id"] == world["eng"]["dept"]
    assert by_id[world["hr"]["id"]]["role"] == "hr"
