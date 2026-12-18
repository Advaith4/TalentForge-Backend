"""
src/api/dependencies.py
FastAPI dependency injectors — DB session and JWT-authenticated current user.
"""
import os

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlmodel import Session, select

from src.core.auth_throttle import AuthThrottle
from src.core.security import decode_token
from src.database.connection import get_session
from src.models import USER_ROLES, User

_bearer = HTTPBearer(auto_error=False)


def _resolve_current_user(
    credentials: HTTPAuthorizationCredentials | None,
    session: Session,
) -> User | None:
    if credentials is None:
        return None

    payload = decode_token(credentials.credentials)
    if payload is None:
        return None

    try:
        user_id = int(payload["sub"])
    except (KeyError, TypeError, ValueError):
        return None

    stmt = select(User).where(User.id == user_id)
    user = session.exec(stmt).first()
    if user is None:
        return None

    if not getattr(user, "is_active", True):
        return None

    token_role = str(payload.get("role") or "").lower()
    user_role = (user.role or "candidate").lower()
    if token_role not in USER_ROLES or user_role not in USER_ROLES or token_role != user_role:
        return None

    return user


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer),
    session: Session = Depends(get_session),
) -> User:
    """Extract and validate JWT. Raise 401 if missing or invalid."""
    if credentials is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")

    user = _resolve_current_user(credentials, session)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")

    return user


def get_current_user_optional(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer),
    session: Session = Depends(get_session),
) -> User | None:
    """Return the current user when a valid bearer token is present, otherwise None."""
    return _resolve_current_user(credentials, session)


def require_roles(*roles: str):
    allowed = {role.lower() for role in roles}

    def dependency(current_user: User = Depends(get_current_user)) -> User:
        user_role = (current_user.role or "candidate").lower()
        if user_role == "admin" or user_role in allowed:
            return current_user
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions")

    return dependency


candidate_required = require_roles("candidate")
management_required = require_roles("hr", "manager", "admin")
hr_admin_required = require_roles("hr", "admin")


# Per-user limits on AI features, so one account can't run up the free AI quota for everyone. Limits are per API
# worker process. Override with AI_RATE_LIMIT_<FEATURE>=per_minute,per_hour, e.g. AI_RATE_LIMIT_CHAT=20,300.
_AI_LIMITS = {"chat": (20, 300), "analysis": (10, 60), "interview": (30, 400)}
_ai_throttles: dict[str, AuthThrottle] = {}


def _ai_throttle(feature: str) -> AuthThrottle:
    if feature not in _ai_throttles:
        per_minute, per_hour = _AI_LIMITS[feature]
        override = os.getenv(f"AI_RATE_LIMIT_{feature.upper()}", "")
        try:
            per_minute, per_hour = (int(part) for part in override.split(",")) if override else (per_minute, per_hour)
        except ValueError:
            pass
        _ai_throttles[feature] = AuthThrottle(
            per_minute, per_hour, message="You're sending AI requests too quickly. Wait a moment and try again.")
    return _ai_throttles[feature]


def ai_rate_limit(feature: str):
    """Dependency limiting how often one user may call an AI feature ("chat", "analysis" or "interview")."""
    if feature not in _AI_LIMITS:
        raise ValueError(f"Unknown AI feature: {feature}")

    def dependency(current_user: User = Depends(get_current_user)) -> User:
        _ai_throttle(feature).check(f"user:{current_user.id}")
        return current_user

    return dependency
