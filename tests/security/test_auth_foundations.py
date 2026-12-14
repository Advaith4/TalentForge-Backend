from uuid import uuid4

from fastapi.testclient import TestClient
from sqlmodel import Session

from src.api.routes import auth
from src.config import settings
from src.core.auth_throttle import AuthThrottle
from src.core.security import create_access_token
from src.database.connection import create_db_and_tables, engine
from src.main import app
from src.models import User


def test_candidate_registration_and_login_share_the_auth_response():
    create_db_and_tables()
    client = TestClient(app)
    credentials = {"username": f"candidate-{uuid4().hex}", "password": "RegistrationFixture!42"}

    registered = client.post("/api/auth/register", json=credentials)
    assert registered.status_code == 201
    assert client.post("/api/auth/register", json=credentials).status_code == 409
    logged_in = client.post("/api/auth/login", json=credentials)
    assert logged_in.status_code == 200

    for response in (registered, logged_in):
        data = response.json()
        assert data["access_token"]
        assert data["user_id"] == registered.json()["user_id"]
        assert data["username"] == credentials["username"]
        assert data["role"] == "candidate"
        assert data["has_resume"] is False


def test_login_throttle_returns_retry_headers(monkeypatch):
    monkeypatch.setattr(settings, "AUTH_THROTTLE_ENABLED", True)
    monkeypatch.setattr(auth, "login_throttle", AuthThrottle(5, 20))
    monkeypatch.setattr(auth, "login_ip_throttle", AuthThrottle(30, 120))
    client = TestClient(app)

    for _ in range(5):
        response = client.post("/api/auth/login", json={"username": "throttle-fixture", "password": "fixture"})
        assert response.status_code == 401

    response = client.post("/api/auth/login", json={"username": "THROTTLE-FIXTURE", "password": "fixture"})
    assert response.status_code == 429
    assert 1 <= int(response.headers["Retry-After"]) <= 60
    assert response.headers["X-RateLimit-Limit"] == "5"
    assert response.headers["X-RateLimit-Remaining"] == "0"
    assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_api_security_headers_and_cors():
    client = TestClient(app, base_url="https://testserver")
    response = client.get("/health")
    assert response.status_code == 200
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert response.headers["Strict-Transport-Security"] == "max-age=31536000"

    origin = settings.ALLOWED_ORIGINS[0]
    response = client.options(
        "/api/auth/login",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers["Access-Control-Allow-Origin"] == origin


def test_document_upload_validates_content_and_downloads_stored_bytes():
    create_db_and_tables()
    with Session(engine) as session:
        user = User(username=f"document-{uuid4().hex}", hashed_password="unused", role="candidate")
        session.add(user)
        session.commit()
        session.refresh(user)
        token = create_access_token(user.id, user.username, user.role)

    client = TestClient(app, headers={"Authorization": f"Bearer {token}"})
    upload_url = "/api/profile/documents?document_type=Resume"
    response = client.post(upload_url, files={"file": ("resume.pdf", b"plain text", "application/pdf")})
    assert response.status_code == 415

    pdf = b"%PDF-1.7\nfixture"
    response = client.post(upload_url, files={"file": ("folder/resume.pdf", pdf, "application/octet-stream")})
    assert response.status_code == 201
    document = response.json()
    assert document["original_filename"] == "resume.pdf"

    response = client.get(f"/api/profile/documents/candidate/{document['id']}/download")
    assert response.status_code == 200
    assert response.content == pdf
    assert response.headers["Content-Type"] == "application/pdf"
    assert response.headers["Content-Disposition"] == "attachment; filename*=UTF-8''resume.pdf"
