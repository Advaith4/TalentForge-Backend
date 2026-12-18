"""Pipeline board and stage history endpoints."""
import os
import uuid

os.environ["AUTO_CREATE_DB_SCHEMA"] = "true"

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlmodel import Session, select

from src.core.security import create_access_token
from src.database.connection import create_db_and_tables, engine
from src.main import app
from src.models import ApplicationAIAnalysis, CandidateApplication, CandidateProfile, JobPosting, User
from src.services.recruitment.pipeline import move_stage, record_application
from src.services.recruitment.queries import pipeline_board

pytestmark = pytest.mark.integration
create_db_and_tables()
client = TestClient(app)


def _user(session, role, name=None):
    user = User(username=name or f"{role}_{uuid.uuid4().hex[:10]}", hashed_password="x", role=role)
    session.add(user)
    session.flush()
    return user


def _headers(user_id, username, role):
    return {"Authorization": f"Bearer {create_access_token(user_id, username, role)}"}


@pytest.fixture()
def board():
    """A job of its own with four applicants in three stages. Board reads filter by that job."""
    tag = uuid.uuid4().hex[:8]
    with Session(engine) as s:
        hr = _user(s, "hr")
        job = JobPosting(title=f"Treasury Analyst {tag}", description="Cash", department="Finance", created_by=hr.id)
        s.add(job)
        s.flush()
        ids = {}
        for name, score, stage in [("ana", 91, "Shortlisted"), ("ben", 40, "Applied"), ("cy", 75, "Applied"),
                                   ("dee", None, "Under Review")]:
            candidate = _user(s, "candidate", f"{name}_{tag}")
            if name == "ana":
                s.add(CandidateProfile(user_id=candidate.id, full_name=f"Ana Lima {tag}"))
            row = CandidateApplication(candidate_user_id=candidate.id, job_id=job.id, resume_text="CV")
            s.add(row)
            s.flush()
            record_application(s, row, actor_user_id=candidate.id)
            if score is not None:
                s.add(ApplicationAIAnalysis(application_id=row.id, fit_score=score))
            for step in {"Shortlisted": ["Under Review", "Shortlisted"], "Under Review": ["Under Review"]}.get(stage, []):
                move_stage(s, row, step, actor_user_id=hr.id)
            ids[name] = row.id
        s.commit()
        return {"job": job.id, "tag": tag, "hr": (hr.id, hr.username, "hr"), **ids}


def _stage(result, name):
    return next(stage for stage in result["stages"] if stage["stage"] == name)


def test_board_lists_every_stage_with_counts_and_cards(board):
    with Session(engine) as s:
        result = pipeline_board(s, job_id=board["job"])
    assert [stage["stage"] for stage in result["stages"]] == [
        "Applied", "Under Review", "Shortlisted", "Selected", "Hired", "Rejected"]
    assert {stage["stage"]: stage["count"] for stage in result["stages"]} == {
        "Applied": 2, "Under Review": 1, "Shortlisted": 1, "Selected": 0, "Hired": 0, "Rejected": 0}
    assert result["total"] == 4
    card = _stage(result, "Shortlisted")["cards"][0]
    assert card["candidate_name"] == f"Ana Lima {board['tag']}"  # profile name over username
    assert (card["fit_score"], card["version"], card["days_in_stage"], card["department"]) == (91, 3, 0, "Finance")
    assert any(job["id"] == board["job"] for job in result["jobs"])
    assert result["moves"]["Shortlisted"] == ["Under Review", "Selected", "Rejected"]
    assert result["moves"]["Hired"] == []


def test_board_search_sort_and_limit(board):
    with Session(engine) as s:
        by_fit = pipeline_board(s, job_id=board["job"], sort="fit")
        limited = pipeline_board(s, job_id=board["job"], sort="fit", limit=1)
        found = pipeline_board(s, job_id=board["job"], query=f"LIMA {board['tag']}")
        escaped = pipeline_board(s, job_id=board["job"], query="%")
    assert [c["id"] for c in _stage(by_fit, "Applied")["cards"]] == [board["cy"], board["ben"]]
    applied = _stage(limited, "Applied")
    assert ([c["id"] for c in applied["cards"]], applied["count"], applied["has_more"]) == ([board["cy"]], 2, True)
    assert found["total"] == 1 and _stage(found, "Shortlisted")["count"] == 1
    assert escaped["total"] == 0  # % is searched for literally, not as a wildcard


def test_board_pages_through_one_stage(board):
    with Session(engine) as s:
        second = pipeline_board(s, job_id=board["job"], sort="fit", limit=1, offset=1, stage="applied")
    applied = _stage(second, "Applied")
    assert ([c["id"] for c in applied["cards"]], applied["count"], applied["has_more"]) == ([board["ben"]], 2, False)
    assert _stage(second, "Shortlisted")["cards"] == [] and _stage(second, "Shortlisted")["count"] == 1
    assert (second["offset"], second["stage"]) == (1, "Applied")


def test_board_reads_in_three_queries(board):
    seen = []
    listener = lambda *args: seen.append(args[2])  # noqa: E731
    event.listen(engine, "before_cursor_execute", listener)
    try:
        with Session(engine) as s:
            pipeline_board(s, job_id=board["job"])
    finally:
        event.remove(engine, "before_cursor_execute", listener)
    assert len([sql for sql in seen if sql.lstrip().upper().startswith("SELECT")]) == 3


def test_board_and_history_endpoints(board):
    hr = _headers(*board["hr"])
    response = client.get("/api/pipeline", params={"job_id": board["job"], "sort": "fit"}, headers=hr)
    assert response.status_code == 200, response.text
    assert response.json()["total"] == 4
    assert client.get("/api/pipeline", params={"sort": "name"}, headers=hr).status_code == 422
    assert client.get("/api/pipeline", params={"limit": 0}, headers=hr).status_code == 422
    assert client.get("/api/pipeline", params={"offset": -1}, headers=hr).status_code == 422
    assert client.get("/api/pipeline", params={"stage": "Offer"}, headers=hr).status_code == 422

    history = client.get(f"/api/applications/{board['ana']}/stage-history", headers=hr)
    assert history.status_code == 200, history.text
    assert [(e["from_stage"], e["to_stage"]) for e in history.json()] == [
        ("Under Review", "Shortlisted"), ("Applied", "Under Review"), (None, "Applied")]
    assert history.json()[0]["actor_username"] == board["hr"][1]
    assert client.get("/api/applications/999999/stage-history", headers=hr).status_code == 404

    with Session(engine) as s:
        manager, candidate = _user(s, "manager"), _user(s, "candidate")
        s.commit()
        manager_auth = _headers(manager.id, manager.username, "manager")
        candidate_auth = _headers(candidate.id, candidate.username, "candidate")
    assert client.get("/api/pipeline", headers=manager_auth).status_code == 200
    assert client.get("/api/pipeline", headers=candidate_auth).status_code == 403
    assert client.get(f"/api/applications/{board['ana']}/stage-history", headers=candidate_auth).status_code == 403
