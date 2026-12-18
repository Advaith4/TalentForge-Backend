"""
Shared input rules for request models.

Every rule here has a twin in frontend/src/validation/rules.js with the same message, so a mistake caught in the
browser and one caught here read the same. Change both together.

Text rules allow an empty value: profiles are saved as drafts, and "required" is decided by the completion check
or by the model that uses the type (wrap it with `Field(min_length=1)` or check it in the route).
"""
from __future__ import annotations

import re
from datetime import date
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

from fastapi.exceptions import RequestValidationError
from pydantic import AfterValidator, BeforeValidator

GENDERS = ("Female", "Male", "Non-binary", "Prefer not to say")
CANDIDATE_STATUSES = ("Student", "Fresher", "Employed", "Seeking Opportunities")
NOTICE_PERIODS = ("Immediate", "15 days", "30 days", "60 days", "90 days")

MIN_AGE = 16
MAX_AGE = 80
MIN_GRADUATION_YEAR = 1960
MAX_EXPECTED_SALARY = 100_000_000  # ₹10 crore a year
MAX_SKILL_LENGTH = 60


# ── Errors ────────────────────────────────────────────────────────────────────

def field_error(fields: dict[str, str]) -> RequestValidationError:
    """An error for named body fields, answered as 422 in the same shape as Pydantic's own errors.

    Usage: ``raise field_error({"salary": "Enter an amount above 0."})``.
    """
    return RequestValidationError(
        [{"loc": ("body", name), "msg": message, "type": "value_error"} for name, message in fields.items()]
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _strip(value: Any) -> Any:
    return value.strip() if isinstance(value, str) else value


def _blank_to_none(value: Any) -> Any:
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _years_between(born: date, today: date) -> int:
    return today.year - born.year - ((today.month, today.day) < (born.month, born.day))


# ── Rules ─────────────────────────────────────────────────────────────────────

def check_person_name(value: str) -> str:
    if not value:
        return value
    value = re.sub(r"\s+", " ", value)
    letters = sum(1 for ch in value if ch.isalpha())
    if letters < 2 or any(not (ch.isalpha() or ch in " .'-") for ch in value):
        raise ValueError("Use letters, spaces, dots, apostrophes or hyphens only.")
    return value


def check_phone(value: str) -> str:
    """Accepts a 10-digit Indian mobile, or any number with a country code. Saved as +<digits>."""
    if not value:
        return value
    compact = re.sub(r"[\s\-().]", "", value)
    if re.fullmatch(r"[6-9]\d{9}", compact):
        return "+91" + compact
    if re.fullmatch(r"0[6-9]\d{9}", compact):
        return "+91" + compact[1:]
    if re.fullmatch(r"\+\d{10,15}", compact):
        if compact.startswith("+91") and not re.fullmatch(r"\+91[6-9]\d{9}", compact):
            raise ValueError("Enter a 10-digit mobile number, or include the country code, e.g. +44 20 7946 0958.")
        return compact
    raise ValueError("Enter a 10-digit mobile number, or include the country code, e.g. +44 20 7946 0958.")


def check_email(value: str) -> str:
    if not value:
        return value
    value = value.lower()
    if len(value) > 255 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[a-z]{2,}", value):
        raise ValueError("Enter a complete email address, such as name@example.com.")
    return value


def _normalize_url(value: str) -> str:
    if value and not re.match(r"^[a-z][a-z0-9+.-]*://", value, re.IGNORECASE):
        value = "https://" + value
    return value


def check_url(value: str) -> str:
    if not value:
        return value
    value = _normalize_url(value)
    parsed = urlparse(value)
    if parsed.scheme not in ("http", "https") or "." not in (parsed.hostname or "") or " " in value:
        raise ValueError("Enter a web address, such as https://example.com.")
    return value


def check_linkedin(value: str) -> str:
    if not value:
        return value
    value = check_url(value)
    host = (urlparse(value).hostname or "").lower()
    if not (host == "linkedin.com" or host.endswith(".linkedin.com")):
        raise ValueError("Enter your LinkedIn profile address, such as https://www.linkedin.com/in/your-name.")
    return value


def check_date_of_birth(value: date | None) -> date | None:
    if value is None:
        return value
    today = date.today()
    if value > today:
        raise ValueError("Date of birth can't be in the future.")
    age = _years_between(value, today)
    if age < MIN_AGE or age > MAX_AGE:
        raise ValueError(f"Age must be between {MIN_AGE} and {MAX_AGE}.")
    return value


def check_graduation_year(value: str) -> str:
    if not value:
        return value
    latest = date.today().year + 6
    if not re.fullmatch(r"\d{4}", value) or not MIN_GRADUATION_YEAR <= int(value) <= latest:
        raise ValueError(f"Enter a year from {MIN_GRADUATION_YEAR} to {latest}.")
    return value


def check_score(value: str) -> str:
    """CGPA out of 10 saved as "8.5/10", or a percentage saved as "78%"."""
    if not value:
        return value
    compact = value.replace(" ", "")
    cgpa = re.fullmatch(r"(\d{1,2}(?:\.\d{1,2})?)/10", compact)
    if cgpa and 0 <= float(cgpa.group(1)) <= 10:
        return f"{cgpa.group(1)}/10"
    percent = re.fullmatch(r"(\d{1,3}(?:\.\d{1,2})?)%", compact)
    if percent and 0 <= float(percent.group(1)) <= 100:
        return f"{percent.group(1)}%"
    raise ValueError("Enter a CGPA from 0 to 10, or a percentage from 0 to 100.")


def check_expected_salary(value: str) -> str:
    """Rupees a year, saved as whole digits."""
    if not value:
        return value
    compact = re.sub(r"[\s,₹]", "", value)
    if not re.fullmatch(r"\d{1,9}", compact) or int(compact) > MAX_EXPECTED_SALARY:
        raise ValueError("Enter a yearly amount in rupees, up to 10 crore.")
    return str(int(compact))


def check_skill_list(value: str) -> str:
    if not value:
        return value
    items = [item.strip() for item in value.split(",") if item.strip()]
    if any(len(item) > MAX_SKILL_LENGTH for item in items):
        raise ValueError(f"Keep each skill under {MAX_SKILL_LENGTH} characters and separate them with commas.")
    return ", ".join(items)


def check_min_length(minimum: int):
    def rule(value: str) -> str:
        if value and len(value) < minimum:
            raise ValueError(f"Use at least {minimum} characters.")
        return value
    return rule


# ── Types for request models ──────────────────────────────────────────────────

Text = Annotated[str, BeforeValidator(_strip)]
PersonName = Annotated[str, BeforeValidator(_strip), AfterValidator(check_person_name)]
Phone = Annotated[str, BeforeValidator(_strip), AfterValidator(check_phone)]
Email = Annotated[str, BeforeValidator(_strip), AfterValidator(check_email)]
WebUrl = Annotated[str, BeforeValidator(_strip), AfterValidator(check_url)]
LinkedInUrl = Annotated[str, BeforeValidator(_strip), AfterValidator(check_linkedin)]
DateOfBirth = Annotated[date | None, BeforeValidator(_blank_to_none), AfterValidator(check_date_of_birth)]
GraduationYear = Annotated[str, BeforeValidator(_strip), AfterValidator(check_graduation_year)]
Score = Annotated[str, BeforeValidator(_strip), AfterValidator(check_score)]
ExpectedSalary = Annotated[str, BeforeValidator(_strip), AfterValidator(check_expected_salary)]
SkillList = Annotated[str, BeforeValidator(_strip), AfterValidator(check_skill_list)]
OptionalNumber = Annotated[float | None, BeforeValidator(_blank_to_none)]

Gender = Literal["", "Female", "Male", "Non-binary", "Prefer not to say"]
CandidateStatus = Literal["", "Student", "Fresher", "Employed", "Seeking Opportunities"]
NoticePeriod = Literal["", "Immediate", "15 days", "30 days", "60 days", "90 days"]


def min_length(minimum: int):
    """Use as an extra annotation: ``Annotated[Text, min_length(10)]``. Empty still passes (drafts)."""
    return AfterValidator(check_min_length(minimum))
