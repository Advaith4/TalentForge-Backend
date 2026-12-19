"""
src/api/dependencies.py
FastAPI dependency injectors — DB session and JWT-authenticated current user.
"""
import os
from collections.abc import AsyncIterator
from threading import Lock

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.concurrency import run_in_threadpool
from redis.exceptions import RedisError
from sqlmodel import Session

from src.core.auth_throttle import AuthThrottle
from src.core.redis_client import get_redis
from src.core.redis_throttle import check_shared_limit
from src.core.security import decode_token
from src.config import settings
from src.core.tenancy import TenantContext, current_tenant, resolve_tenant_context, tenant_work_key
from src.database.connection import get_session
from src.database.tenant_sessions import bind_tenant
from src.models import User
from src.services.authentication import load_verified_identity
from src.services.browser_sessions import ACCESS_COOKIE, require_browser_request

_bearer = HTTPBearer(auto_error=False)


def _resolve_token_context(
    credentials: HTTPAuthorizationCredentials | None,
    session: Session,
) -> TenantContext | None:
    if credentials is None:
        return None

    payload = decode_token(credentials.credentials)
    if payload is None:
        return None
    if settings.TENANT_ISOLATION_MODE == "enforced" and "tid" not in payload:
        return None

    try:
        user_id = int(payload["sub"])
    except (KeyError, TypeError, ValueError):
        return None

    user = load_verified_identity(session, user_id)
    if user is None:
        return None

    public_id = payload.get("tid")
    if "tid" in payload and (not isinstance(public_id, str) or not public_id or len(public_id) > 36):
        return None
    context = resolve_tenant_context(session, user, public_id)
    if context is None:
        return None
    generation = payload.get("tenant_generation", 0)
    if type(generation) is not int or generation != context.access_generation:
        return None

    token_role = str(payload.get("role") or "").lower()
    if token_role != context.legacy_role:
        return None
    if "mid" in payload and payload["mid"] != context.membership_id:
        return None

    bind_tenant(session, context)
    return context


async def _optional_tenant_context(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(_bearer),
    session: Session = Depends(get_session),
) -> AsyncIterator[TenantContext | None]:
    if credentials is None and (token_cookie := request.cookies.get(ACCESS_COOKIE)):
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            require_browser_request(request)
        credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token_cookie)
    context = await run_in_threadpool(_resolve_token_context, credentials, session)
    requested_slug = request.headers.get("x-talentforge-tenant")
    if context is not None and requested_slug and requested_slug != context.tenant_slug:
        raise HTTPException(status_code=403, detail="tenant_mismatch")
    if context is not None:
        request.state.tenant_context = context
    token = current_tenant.set(context)
    try:
        yield context
    finally:
        current_tenant.reset(token)


def get_tenant_context(
    context: TenantContext | None = Depends(_optional_tenant_context),
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> TenantContext:
    if context is None:
        detail = "Not authenticated" if credentials is None else "Invalid or expired token"
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=detail)
    return context


def get_current_user(context: TenantContext = Depends(get_tenant_context)) -> User:
    return context.user


def get_current_user_optional(
    context: TenantContext | None = Depends(_optional_tenant_context),
) -> User | None:
    """Return the current user when a valid bearer token is present, otherwise None."""
    return context.user if context else None


def require_roles(*roles: str):
    allowed = {role.lower() for role in roles}

    def dependency(context: TenantContext = Depends(get_tenant_context)) -> User:
        user_role = context.legacy_role
        if user_role == "admin" or user_role in allowed:
            return context.user
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions")

    return dependency


candidate_required = require_roles("candidate")
management_required = require_roles("hr", "manager", "admin")
hr_admin_required = require_roles("hr", "admin")


# Per-tenant/user limits. REDIS_URL shares the windows across API workers.
# Override with AI_RATE_LIMIT_<FEATURE>=per_minute,per_hour, e.g. AI_RATE_LIMIT_CHAT=20,300.
_AI_LIMITS = {"chat": (20, 300), "analysis": (10, 60), "interview": (30, 400)}
_ai_throttles: dict[str, AuthThrottle] = {}
_ai_throttles_lock = Lock()


def _ai_throttle(feature: str) -> AuthThrottle:
    with _ai_throttles_lock:
        if feature not in _ai_throttles:
            per_minute, per_hour = _AI_LIMITS[feature]
            override = os.getenv(f"AI_RATE_LIMIT_{feature.upper()}", "")
            try:
                per_minute, per_hour = (int(part) for part in override.split(",")) if override else (per_minute, per_hour)
                if min(per_minute, per_hour) < 1:
                    per_minute, per_hour = _AI_LIMITS[feature]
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
        key = tenant_work_key(feature, user_id=current_user.id)
        throttle = _ai_throttle(feature)
        # Keep the per-worker window warm so an outage cannot reset this worker's limits.
        throttle.check(key)
        client = get_redis()
        if client is not None:
            try:
                check_shared_limit(client, key, throttle)
            except RedisError:
                pass
        return current_user

    return dependency
