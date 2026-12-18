"""Transactional email service supporting Resend API and console fallback."""
from __future__ import annotations

import html
import logging
from typing import Any

import requests

from src.config import settings

logger = logging.getLogger(__name__)

RESEND_EMAILS_URL = "https://api.resend.com/emails"


class EmailDeliveryError(RuntimeError):
    """Raised when the configured email provider fails to send a message."""


def _plain_to_html(body: str) -> str:
    escaped = html.escape(body)
    paragraphs = [f"<p>{line.replace(chr(10), '<br/>')}</p>" for line in escaped.split("\n\n") if line.strip()]
    return "\n".join(paragraphs) or f"<p>{escaped}</p>"


def send_email(
    *,
    to: str,
    subject: str,
    html_body: str | None = None,
    text_body: str | None = None,
    from_address: str | None = None,
) -> dict[str, Any]:
    """Send a transactional email through the configured provider."""
    recipient = (to or "").strip()
    if not recipient or "@" not in recipient:
        raise ValueError("A valid recipient email address is required.")

    sender = from_address or settings.EMAIL_FROM
    rendered_html = html_body or _plain_to_html(text_body or "")

    if settings.EMAIL_PROVIDER != "resend":
        logger.info("[EMAIL-CONSOLE] from=%s to=%s subject=%s", sender, recipient, subject)
        return {"status": "logged", "provider": "console", "id": None}

    if not settings.RESEND_API_KEY:
        raise EmailDeliveryError("RESEND_API_KEY is not configured.")

    payload: dict[str, Any] = {
        "from": sender,
        "to": [recipient],
        "subject": subject,
        "html": rendered_html,
    }
    if text_body:
        payload["text"] = text_body

    try:
        response = requests.post(
            RESEND_EMAILS_URL,
            headers={
                "Authorization": f"Bearer {settings.RESEND_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=10,
        )
    except requests.RequestException as exc:
        logger.error("Resend request failed for %s: %s", recipient, exc)
        raise EmailDeliveryError(f"Email delivery request failed: {exc}") from exc

    if response.status_code >= 400:
        detail = response.text
        try:
            detail = response.json().get("message") or detail
        except ValueError:
            pass
        logger.error("Resend returned %s for %s: %s", response.status_code, recipient, detail)
        raise EmailDeliveryError(f"Resend error ({response.status_code}): {detail}")

    data = response.json() if response.content else {}
    return {"status": "sent", "provider": "resend", "id": data.get("id")}


def send_application_confirmation(to_email: str, candidate_name: str, job_title: str) -> dict[str, Any] | None:
    """Send an application confirmation email without raising in background tasks."""
    safe_name = html.escape(candidate_name or "Candidate")
    safe_title = html.escape(job_title or "the open position")
    subject = f"Application Received: {job_title} at {settings.APP_NAME}"
    html_body = (
        f"<p>Hi {safe_name},</p>"
        f"<p>Thank you for applying for the <strong>{safe_title}</strong> position at {html.escape(settings.APP_NAME)}.</p>"
        f"<p>We have received your application and our team will review your profile shortly.</p>"
        f"<p>Best regards,<br/>Talent Acquisition Team<br/>{html.escape(settings.APP_NAME)}</p>"
    )
    text_body = (
        f"Hi {candidate_name or 'Candidate'},\n\n"
        f"Thank you for applying for the {job_title} position at {settings.APP_NAME}.\n"
        f"We have received your application and our team will review your profile shortly.\n\n"
        f"Best regards,\nTalent Acquisition Team\n{settings.APP_NAME}"
    )
    try:
        return send_email(to=to_email, subject=subject, html_body=html_body, text_body=text_body)
    except Exception as exc:
        logger.warning("Failed to send application confirmation to %s: %s", to_email, exc)
        return None
