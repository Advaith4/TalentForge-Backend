"""Hiring pipeline stages: allowed moves, history, notifications, the stage endpoint and the existing writers."""
import os
import uuid

os.environ["AUTO_CREATE_DB_SCHEMA"] = "true"

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from src.database.connection import create_db_and_tables, engine
from src.main import app
from src.models import (
    ApplicationStageEvent,
    AuditLog,
    CandidateApplication,
    HRNotification,
    InterviewSession,
    JobPosting,
    User,
)
from src.services.interview_intelligence import commands as intelligence
from src.services.recruitment.hire import hire_candidate
from src.services.recruitment.pipeline import move_stage, record_application
from src.services.recruitment.schemas import HireApplicationReq

pytestmark = pytest.mark.integration
create_db_and_tables()
client = TestClient(app)


def _user(session, role):
    user = User(username=f"{role}_{uuid.uuid4().hex[:10]}", hashed_password="x", role=role)
    session.add(user)
    session.flush()
    return user


@pytest.fixture()
def application():
    """A fresh application in Applied, with its HR user. Returns their ids."""
    with Session(engine) as s:
        hr, candidate = _user(s, "hr"), _user(s, "candidate")
        job = JobPosting(title="Payroll Analyst", description="Run payroll", created_by=hr.id)
        s.add(job)
        s.flush()
        app_row = CandidateApplication(candidate_user_id=candidate.id, job_id=job.id, resume_text="CV")
        s.add(app_row)
        s.flush()
        record_application(s, app_row, actor_user_id=candidate.id)
        s.commit()
        return {"application": app_row.id, "hr": hr.id, "candidate": candidate.id, "hr_name": hr.username}


def _move(ids, to_stage, **kwargs):
    with Session(engine) as s:
        row = s.get(CandidateApplication, ids["application"])
        kwargs.setdefault("actor_user_id", ids["hr"])
        changed = move_stage(s, row, to_stage, job_title="Payroll Analyst", **kwargs)
        s.commit()
        return changed, row.status, row.version


def _events(ids):
    with Session(engine) as s:
        rows = s.exec(select(ApplicationStageEvent).where(ApplicationStageEvent.application_id == ids["application"])
                      .order_by(ApplicationStageEvent.id)).all()
        return [(e.from_stage, e.to_stage, e.source, e.reason) for e in rows]


def _notifications(ids):
    with Session(engine) as s:
        return s.exec(select(HRNotification).where(HRNotification.user_id == ids["candidate"])).all()


def test_a_move_records_history_audit_and_tells_the_candidate(application):
    assert _move(application, "Under Review") == (True, "Under Review", 2)
    assert _move(application, "shortlisted") == (True, "Shortlisted", 3)
    assert _events(application) == [
        (None, "Applied", "application", ""),
        ("Applied", "Under Review", "manual", ""),
        ("Under Review", "Shortlisted", "manual", ""),
    ]
    notes = _notifications(application)
    assert [n.title for n in notes] == ["You've been shortlisted"]  # Under Review is not announced
    assert "Payroll Analyst" in notes[0].message
    with Session(engine) as s:
        audits = s.exec(select(AuditLog).where(AuditLog.resource_type == "application",
                                               AuditLog.resource_id == application["application"])).all()
        assert [a.action for a in audits] == ["APPLICATION_STAGE_CHANGED"] * 2


def test_staying_in_the_same_stage_records_nothing(application):
    assert _move(application, "Applied") == (False, "Applied", 1)
    assert len(_events(application)) == 1


@pytest.mark.parametrize("target, status, detail", [
    ("Selected", 422, "can't move from Applied to Selected"),
    ("Hired", 422, "Use the hire form"),
    ("Rejected", 422, "reason"),
    ("Offer", 422, "Unknown stage"),
])
def test_manual_moves_follow_the_rules(application, target, status, detail):
    with pytest.raises(HTTPException) as error:
        _move(application, target)
    assert error.value.status_code == status and detail in error.value.detail
    assert len(_events(application)) == 1


def test_rejection_reason_stays_internal(application):
    _move(application, "Rejected", reason="Salary expectations too high")
    assert _events(application)[-1] == ("Applied", "Rejected", "manual", "Salary expectations too high")
    message = _notifications(application)[0].message
    assert "Salary" not in message
    assert _move(application, "Under Review")[1] == "Under Review"  # a rejection can be reopened


def test_a_stale_version_is_refused(application):
    _move(application, "Under Review")
    with pytest.raises(HTTPException) as error:
        _move(application, "Shortlisted", expected_version=1)
    assert error.value.status_code == 409


def test_a_hired_candidate_cannot_be_moved_again(application):
    _move(application, "Hired", source="hire")
    for source in ("manual", "interview"):
        with pytest.raises(HTTPException) as error:
            _move(application, "Rejected", source=source, reason="x")
        assert error.value.status_code == 409


def _token(username):
    from src.core.security import create_access_token
    with Session(engine) as s:
        user = s.exec(select(User).where(User.username == username)).one()
        return create_access_token(user.id, user.username, user.role)


def test_stage_endpoint(application):
    url = f"/api/applications/{application['application']}/stage"
    headers = {"Authorization": f"Bearer {_token(application['hr_name'])}"}
    moved = client.post(url, json={"to_stage": "Under Review", "version": 1}, headers=headers)
    assert moved.status_code == 200, moved.text
    assert moved.json()["status"] == "Under Review" and moved.json()["version"] == 2

    stale = client.post(url, json={"to_stage": "Shortlisted", "version": 1}, headers=headers)
    assert stale.status_code == 409
    blocked = client.post(url, json={"to_stage": "Rejected"}, headers=headers)
    assert blocked.status_code == 422
    missing = client.post("/api/applications/999999/stage", json={"to_stage": "Shortlisted"}, headers=headers)
    assert missing.status_code == 404

    with Session(engine) as s:
        manager = _user(s, "manager")
        s.commit()
        name = manager.username
    forbidden = client.post(url, json={"to_stage": "Shortlisted"},
                            headers={"Authorization": f"Bearer {_token(name)}"})
    assert forbidden.status_code == 403


def test_interview_actions_go_through_the_pipeline(application):
    with Session(engine) as s:
        interview = InterviewSession(user_id=application["candidate"], session_token=uuid.uuid4().hex,
                                     role="Analyst", application_id=application["application"])
        s.add(interview)
        s.commit()
        session_id = interview.id
    with Session(engine) as s:
        assert intelligence.intelligence_advance_candidate(session_id, s, application["hr"])["status"] == "Under Review"
        assert intelligence.intelligence_advance_candidate(session_id, s, application["hr"])["status"] == "Shortlisted"
        intelligence.intelligence_reject_candidate(session_id, s, application["hr"])
    assert [e[1:3] for e in _events(application)[1:]] == [
        ("Under Review", "interview"), ("Shortlisted", "interview"), ("Rejected", "interview"),
    ]


def test_hiring_records_the_hired_stage(application):
    with Session(engine) as s:
        hire_candidate(application["application"], HireApplicationReq(department="Engineering"), s, application["hr"])
    assert _events(application)[-1][1:3] == ("Hired", "hire")
    assert "Welcome aboard" in [n.title for n in _notifications(application)]
