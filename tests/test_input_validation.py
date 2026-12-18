"""Shared input rules (src/shared/validation.py), the 422 error shape, and the candidate profile that uses them."""
from datetime import date
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from src.core.security import create_access_token
from src.database.connection import create_db_and_tables, engine
from src.main import app
from src.models import User
from src.shared import validation as v


def _years_ago(years: int, days: int = 0) -> str:
    today = date.today()
    try:
        born = today.replace(year=today.year - years)
    except ValueError:  # 29 February
        born = today.replace(year=today.year - years, day=28)
    return date.fromordinal(born.toordinal() + days).isoformat()


# ── Rules ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw, saved", [
    ("98765 43210", "+919876543210"),
    ("098765-43210", "+919876543210"),
    ("+91 98765 43210", "+919876543210"),
    ("+44 20 7946 0958", "+442079460958"),
    ("", ""),
])
def test_phone_accepts_indian_mobiles_and_international_numbers(raw, saved):
    assert v.check_phone(raw) == saved


@pytest.mark.parametrize("raw", ["12345", "5876543210", "+91 12345 67890", "phone", "+1234"])
def test_phone_rejects_malformed_numbers(raw):
    with pytest.raises(ValueError, match="10-digit mobile"):
        v.check_phone(raw)


def test_names_urls_and_email():
    assert v.check_person_name("Anika  D'Souza-Rao") == "Anika D'Souza-Rao"
    with pytest.raises(ValueError):
        v.check_person_name("R2D2")
    assert v.check_linkedin("linkedin.com/in/anika") == "https://linkedin.com/in/anika"
    assert v.check_linkedin("https://in.linkedin.com/in/anika") == "https://in.linkedin.com/in/anika"
    with pytest.raises(ValueError, match="LinkedIn"):
        v.check_linkedin("https://example.com/anika")
    with pytest.raises(ValueError):
        v.check_url("javascript:alert(1)")
    assert v.check_email("Anika@Example.ORG") == "anika@example.org"
    with pytest.raises(ValueError):
        v.check_email("anika@example")


def test_dates_years_scores_and_money():
    assert v.check_date_of_birth(date.fromisoformat(_years_ago(16))) is not None
    for bad in (_years_ago(16, days=1), _years_ago(81, days=-1), date.today().replace(year=date.today().year + 1).isoformat()):
        with pytest.raises(ValueError):
            v.check_date_of_birth(date.fromisoformat(bad))
    assert v.check_graduation_year("2020") == "2020"
    for bad in ("1959", "20", str(date.today().year + 7)):
        with pytest.raises(ValueError):
            v.check_graduation_year(bad)
    assert v.check_score("8.5 / 10") == "8.5/10"
    assert v.check_score("78%") == "78%"
    for bad in ("11/10", "101%", "eight"):
        with pytest.raises(ValueError):
            v.check_score(bad)
    assert v.check_expected_salary("₹ 12,00,000") == "1200000"
    with pytest.raises(ValueError):
        v.check_expected_salary("12 LPA")
    assert v.check_skill_list(" Python ,SQL,, React ") == "Python, SQL, React"
    with pytest.raises(ValueError):
        v.check_skill_list("x" * 61)


# ── API ───────────────────────────────────────────────────────────────────────

@pytest.fixture()
def candidate_client():
    create_db_and_tables()
    with Session(engine) as session:
        user = User(username=f"validation-{uuid4().hex}", hashed_password="unused", role="candidate")
        session.add(user)
        session.commit()
        session.refresh(user)
        token = create_access_token(user.id, user.username, user.role)
    return TestClient(app, headers={"Authorization": f"Bearer {token}"})


def test_invalid_fields_come_back_by_name(candidate_client):
    response = candidate_client.put("/api/profile/candidate", json={
        "phone": "12345", "gender": "Unknown", "date_of_birth": "not-a-date", "years_of_experience": 70,
        "full_name": "x" * 201,
    })
    assert response.status_code == 422
    body = response.json()
    assert body["success"] is False
    assert body["error"] == "Check the 5 highlighted fields."
    assert body["fields"]["phone"].startswith("Enter a 10-digit mobile number")
    assert body["fields"]["gender"] == "Choose one of the options."
    assert body["fields"]["date_of_birth"] == "Enter a valid date."
    assert body["fields"]["years_of_experience"] == "Enter a number no more than 50."
    assert body["fields"]["full_name"] == "Use at most 200 characters."
    assert body["details"]  # the older string list is still sent


def test_a_draft_may_be_incomplete_but_is_saved_normalized(candidate_client):
    response = candidate_client.put("/api/profile/candidate", json={
        "full_name": "  Anika Rao ", "phone": "98765 43210", "date_of_birth": "",
        "linkedin_url": "linkedin.com/in/anika", "expected_salary": "12,00,000", "cgpa_percentage": "8.5/10",
    })
    assert response.status_code == 200, response.text
    profile = response.json()
    assert profile.get("full_name") == "Anika Rao", profile
    assert profile["phone"] == "+919876543210"
    assert profile["date_of_birth"] is None
    assert profile["linkedin_url"] == "https://linkedin.com/in/anika"
    assert profile["expected_salary"] == "1200000"
    assert profile["is_complete"] is False


def test_employed_candidates_must_say_where_and_for_how_long(candidate_client):
    base = {
        "full_name": "Anika Rao", "phone": "9876543210", "date_of_birth": _years_ago(25), "gender": "Female",
        "location": "Pune", "address": "12 MG Road, Pune 411001", "degree": "B.Tech", "institution": "COEP",
        "graduation_year": "2020", "technical_skills": "Python, SQL",
    }
    response = candidate_client.put("/api/profile/candidate", json={**base, "current_status": "Fresher"})
    missing = response.json()["missing_information"]
    assert missing == ["document:Resume"]

    response = candidate_client.put("/api/profile/candidate", json={**base, "current_status": "Employed"})
    missing = response.json()["missing_information"]
    assert set(missing) == {"current_company", "current_role", "years_of_experience", "notice_period", "document:Resume"}

    response = candidate_client.put("/api/profile/candidate", json={
        **base, "current_status": "Employed", "current_company": "Acme", "current_role": "Analyst",
        "years_of_experience": 3, "notice_period": "30 days",
    })
    assert response.json()["missing_information"] == ["document:Resume"]


def test_document_type_is_checked(candidate_client):
    pdf = b"%PDF-1.7\nfixture"
    response = candidate_client.post("/api/profile/documents?document_type=%20%20",
                                     files={"file": ("resume.pdf", pdf, "application/pdf")})
    assert response.status_code == 422
    assert response.json()["fields"]["document_type"] == "Choose which document this is."
    response = candidate_client.post(f"/api/profile/documents?document_type={'x' * 81}",
                                     files={"file": ("resume.pdf", pdf, "application/pdf")})
    assert response.status_code == 422


def test_field_error_helper_uses_the_same_shape():
    from fastapi import FastAPI
    from fastapi.exceptions import RequestValidationError

    from src.core.exceptions import validation_exception_handler

    mini = FastAPI()
    mini.add_exception_handler(RequestValidationError, validation_exception_handler)

    @mini.post("/x")
    def boom():
        raise v.field_error({"salary": "Enter an amount above 0."})

    body = TestClient(mini).post("/x").json()
    assert body["fields"] == {"salary": "Enter an amount above 0."}
    assert body["error"] == "Check the highlighted field."


def test_employee_profile_can_reach_complete_with_an_employee_record():
    """Completing the profile adds a lifecycle event dated today; this used to fail with NameError (500)."""
    from src.models import Employee

    create_db_and_tables()
    with Session(engine) as session:
        user = User(username=f"employee-{uuid4().hex}", hashed_password="unused", role="employee")
        session.add(user)
        session.commit()
        session.refresh(user)
        session.add(Employee(user_id=user.id, employee_code=f"T-{uuid4().hex[:8]}"))
        session.commit()
        token = create_access_token(user.id, user.username, user.role)
    client = TestClient(app, headers={"Authorization": f"Bearer {token}"})
    pdf = b"%PDF-1.7\nfixture"
    for kind in ("Government ID", "Resume"):
        assert client.post(f"/api/profile/documents?document_type={kind}",
                           files={"file": ("doc.pdf", pdf, "application/pdf")}).status_code == 201
    response = client.put("/api/profile/employee", json={
        "phone": "9876543210", "address": "12 MG Road, Pune", "emergency_contact": "Ravi, brother, 9876500000",
        "blood_group": "O+", "marital_status": "Single", "skills": "Python", "career_goals": "Lead a team",
    })
    assert response.status_code == 200, response.text
    assert response.json()["is_complete"] is True
