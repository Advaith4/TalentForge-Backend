"""Tests for Resend email integration, user email registration, and HR email dispatch."""
import os
from unittest.mock import MagicMock, patch

os.environ["AUTO_CREATE_DB_SCHEMA"] = "true"
os.environ["SECRET_KEY"] = "test-secret-key-for-talentforge"

from fastapi.testclient import TestClient
from sqlmodel import Session, select

from src.config import settings
from src.core.security import create_access_token
from src.database.connection import create_db_and_tables, engine
from src.main import app
from src.models import User
from src.services.email_service import EmailDeliveryError, send_email

create_db_and_tables()
client = TestClient(app)


def test_send_email_console_mode(monkeypatch):
    monkeypatch.setattr(settings, "EMAIL_PROVIDER", "console")
    result = send_email(to="candidate@example.com", subject="Test", text_body="Hello")
    assert result["provider"] == "console"
    assert result["status"] == "logged"


def test_send_email_resend_success(monkeypatch):
    monkeypatch.setattr(settings, "EMAIL_PROVIDER", "resend")
    monkeypatch.setattr(settings, "RESEND_API_KEY", "re_test_123")
    monkeypatch.setattr(settings, "EMAIL_FROM", "TalentForge AI <onboarding@resend.dev>")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = b'{"id": "email_abc123"}'
    mock_resp.json.return_value = {"id": "email_abc123"}

    with patch("src.services.email_service.requests.post", return_value=mock_resp) as mock_post:
        result = send_email(to="advaith.2301006@srec.ac.in", subject="Hello World", text_body="Congrats!")

    assert result == {"status": "sent", "provider": "resend", "id": "email_abc123"}
    mock_post.assert_called_once()
    call_kwargs = mock_post.call_args.kwargs
    assert call_kwargs["json"]["to"] == ["advaith.2301006@srec.ac.in"]
    assert call_kwargs["json"]["subject"] == "Hello World"


def test_send_email_resend_error_raises(monkeypatch):
    monkeypatch.setattr(settings, "EMAIL_PROVIDER", "resend")
    monkeypatch.setattr(settings, "RESEND_API_KEY", "re_test_123")

    mock_resp = MagicMock()
    mock_resp.status_code = 403
    mock_resp.text = "Forbidden"
    mock_resp.json.return_value = {"message": "Invalid API key"}

    with patch("src.services.email_service.requests.post", return_value=mock_resp):
        try:
            send_email(to="candidate@example.com", subject="Test", text_body="Body")
            assert False, "Expected EmailDeliveryError"
        except EmailDeliveryError as exc:
            assert "Invalid API key" in str(exc)


def test_register_stores_email_and_dispatch_sends_email(monkeypatch):
    monkeypatch.setattr(settings, "EMAIL_PROVIDER", "resend")
    monkeypatch.setattr(settings, "RESEND_API_KEY", "re_test_123")

    reg = client.post(
        "/api/auth/register",
        json={"username": "cand_email_1", "password": "Password123!", "email": "Cand1@Example.com"},
    )
    assert reg.status_code == 201, reg.text
    assert reg.json()["email"] == "cand1@example.com"

    with Session(engine) as session:
        user = session.exec(select(User).where(User.username == "cand_email_1")).first()
        assert user is not None
        user.role = "hr"
        session.add(user)
        session.commit()
        session.refresh(user)
        hr_token = create_access_token(user.id, user.username, "hr")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = b'{"id": "email_dispatch_99"}'
    mock_resp.json.return_value = {"id": "email_dispatch_99"}

    with patch("src.services.email_service.requests.post", return_value=mock_resp):
        resp = client.post(
            "/api/notifications/email/dispatch",
            headers={"Authorization": f"Bearer {hr_token}"},
            json={
                "draft_id": "draft-12345678",
                "approved": True,
                "recipient_email": "cand1@example.com",
                "subject": "Interview Invitation",
                "body": "We would love to interview you.",
            },
        )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["success"] is True
    assert data["provider"] == "resend"
    assert data["provider_message_id"] == "email_dispatch_99"
