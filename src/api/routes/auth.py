"""
src/api/routes/auth.py
POST /api/auth/register  – create account with bcrypt password
POST /api/auth/login     – verify credentials, return JWT
"""
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field
from redis.exceptions import RedisError
from sqlmodel import Session

from src.config import settings
from src.api.dependencies import get_tenant_context
from src.core.auth_throttle import AuthThrottle
from src.core.redis_client import get_redis
from src.core.redis_throttle import check_shared_limit
from src.core.security import create_access_token
from src.core.tenancy import (
    TenantContext, list_tenant_contexts, resolve_tenant_context, tenant_switching_enabled,
)
from src.database.connection import get_session
from src.database.tenant_sessions import bind_tenant
from src.models import Tenant, User
from src.services.authentication import authenticate, has_resume, load_verified_identity, register_candidate
from src.services.browser_sessions import (
    ACCESS_COOKIE, REFRESH_COOKIE, clear_browser_cookies, issue_browser_session, lock_browser_session,
    require_browser_request, revoke_browser_session,
)
from src.shared.time import utc_now_naive

router = APIRouter(prefix="/api/auth", tags=["auth"])
login_throttle = AuthThrottle(per_minute=5, per_hour=20)
login_ip_throttle = AuthThrottle(per_minute=30, per_hour=120)
registration_throttle = AuthThrottle(per_minute=3, per_hour=10)
login_tenant_throttle = AuthThrottle(per_minute=5, per_hour=20)


def client_host(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _check_limit(throttle: AuthThrottle, bucket: str, key: str) -> None:
    throttle.check(key)
    client = get_redis()
    if client is not None:
        try:
            check_shared_limit(client, f"{bucket}:{key}", throttle, namespace="auth-rate")
        except RedisError:
            pass


class RegisterReq(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=3, max_length=50)
    password: str = Field(min_length=6, max_length=128)


class LoginReq(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=3, max_length=50)
    password: str = Field(min_length=1, max_length=128)
    tenant_public_id: str | None = Field(default=None, min_length=1, max_length=36)


class TenantOut(BaseModel):
    public_id: str
    slug: str
    name: str
    role: str
    accent: str | None = None


class SwitchTenantReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tenant_public_id: str = Field(min_length=1, max_length=36)


class SessionProfile(BaseModel):
    user_id: int
    username: str
    role: str
    has_resume: bool
    tenant: TenantOut
    organizations_enabled: bool


class AuthResponse(SessionProfile):
    access_token: str | None = None
    token_type: str = "bearer"


def _tenant_response(context: TenantContext) -> TenantOut:
    return TenantOut(
        public_id=context.tenant_public_id, slug=context.tenant_slug, name=context.tenant_name, role=context.role,
        accent=context.accent,
    )


def _profile(session: Session, context: TenantContext, *, check_resume: bool = True) -> SessionProfile:
    user = context.user
    return SessionProfile(
        user_id=user.id,
        username=user.username,
        role=context.legacy_role,
        has_resume=check_resume and has_resume(session, user.id),
        tenant=_tenant_response(context),
        organizations_enabled=tenant_switching_enabled(),
    )


def _auth_response(
    session: Session, context: TenantContext, request: Request, response: Response, *, check_resume: bool = True,
) -> AuthResponse:
    profile = _profile(session, context, check_resume=check_resume)
    browser = request.headers.get("x-talentforge-browser") is not None
    if browser:
        require_browser_request(request)
    token = create_access_token(
        context.user.id, context.user.username, context.legacy_role, tenant_public_id=context.tenant_public_id,
        browser=browser or settings.TENANT_ISOLATION_MODE == "enforced", membership_id=context.membership_id,
        access_generation=context.access_generation,
    )
    if browser:
        record, _ = lock_browser_session(session, request)
        if record:
            record.revoked_at = utc_now_naive()
            session.add(record)
            session.flush()
        load_verified_identity(session, context.user.id)
        issue_browser_session(session, response, context, token)
    return AuthResponse(**profile.model_dump(), access_token=None if browser else token)


def auth_response(
    session: Session, user: User, request: Request, response: Response, *, check_resume: bool = False,
    tenant_public_id: str | None = None,
) -> AuthResponse:
    context = resolve_tenant_context(session, user, tenant_public_id)
    if context is None and tenant_public_id is None and check_resume and tenant_switching_enabled():
        context = next(iter(list_tenant_contexts(session, user)), None)
    if context is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account unavailable")
    bind_tenant(session, context)
    return _auth_response(session, context, request, response, check_resume=check_resume)


@router.get("/session", response_model=SessionProfile)
def browser_session(
    response: Response, session: Annotated[Session, Depends(get_session)],
    context: Annotated[TenantContext, Depends(get_tenant_context)],
):
    response.headers["Cache-Control"] = "no-store"
    return _profile(session, context)


@router.post("/refresh", response_model=SessionProfile)
def refresh(request: Request, response: Response, session: Annotated[Session, Depends(get_session)]):
    require_browser_request(request)
    record, user = lock_browser_session(session, request)
    if record is None or user is None:
        raise HTTPException(status_code=401, detail="Session expired")
    tenant = session.get(Tenant, record.tenant_id)
    context = resolve_tenant_context(session, user, tenant.public_id) if tenant else None
    if context is None:
        revoke_browser_session(session, record)
        raise HTTPException(status_code=401, detail="Session expired")
    bind_tenant(session, context)
    profile = _profile(session, context)
    access = create_access_token(
        user.id, user.username, context.legacy_role, tenant_public_id=context.tenant_public_id,
        browser=True, membership_id=context.membership_id,
        access_generation=context.access_generation,
    )
    issue_browser_session(session, response, context, access, record)
    return profile


@router.post("/logout", status_code=204)
def logout(request: Request, response: Response, session: Annotated[Session, Depends(get_session)]):
    require_browser_request(request)
    record, _ = lock_browser_session(session, request)
    if record:
        revoke_browser_session(session, record)
    clear_browser_cookies(response)


@router.get("/tenants", response_model=list[TenantOut])
def list_my_tenants(
    session: Annotated[Session, Depends(get_session)],
    context: Annotated[TenantContext, Depends(get_tenant_context)],
):
    identity = session.get(User, context.user.id)
    return [_tenant_response(item) for item in list_tenant_contexts(session, identity)]


@router.post("/switch-tenant", response_model=AuthResponse)
def switch_tenant(
    req: SwitchTenantReq,
    request: Request,
    response: Response,
    session: Annotated[Session, Depends(get_session)],
    context: Annotated[TenantContext, Depends(get_tenant_context)],
):
    if not tenant_switching_enabled():
        raise HTTPException(status_code=403, detail="Tenant switching is unavailable")
    identity = session.get(User, context.user.id)
    target = resolve_tenant_context(session, identity, req.tenant_public_id)
    if target is None:
        raise HTTPException(status_code=404, detail="Tenant membership unavailable")
    # The request's original transaction stays bound to the source tenant.
    # The next request uses the new token to establish the target context.
    if (ACCESS_COOKIE in request.cookies or REFRESH_COOKIE in request.cookies):
        require_browser_request(request)
    return _auth_response(session, target, request, response)


@router.post("/register", response_model=AuthResponse, status_code=201)
def register(req: RegisterReq, request: Request, response: Response, session: Annotated[Session, Depends(get_session)]):
    if "x-talentforge-browser" in request.headers:
        require_browser_request(request)
    if settings.AUTH_THROTTLE_ENABLED:
        _check_limit(registration_throttle, "register", client_host(request))
    user = register_candidate(session, req.username, req.password)
    if user is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Username already taken")

    return auth_response(session, user, request, response)


@router.post("/login", response_model=AuthResponse)
def login(req: LoginReq, request: Request, response: Response, session: Annotated[Session, Depends(get_session)]):
    if "x-talentforge-browser" in request.headers:
        require_browser_request(request)
    if settings.AUTH_THROTTLE_ENABLED:
        host = client_host(request)
        account = f"{host}:{req.username.strip().casefold()}"
        _check_limit(login_ip_throttle, "login-ip", host)
        _check_limit(login_throttle, "login-account", account)
        _check_limit(login_tenant_throttle, "login-tenant", f"{account}:{req.tenant_public_id or 'default'}")
    user = authenticate(session, req.username, req.password)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Incorrect username or password")

    return auth_response(session, user, request, response, check_resume=True, tenant_public_id=req.tenant_public_id)
