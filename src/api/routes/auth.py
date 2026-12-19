"""
src/api/routes/auth.py
POST /api/auth/register  – create account with bcrypt password
POST /api/auth/login     – verify credentials, return JWT
"""
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field
from sqlmodel import Session

from src.config import settings
from src.core.auth_throttle import AuthThrottle
from src.core.security import create_access_token
from src.core.tenancy import resolve_default_tenant
from src.database.connection import get_session
from src.database.tenant_sessions import bind_tenant
from src.models import User
from src.services.authentication import authenticate, has_resume, register_candidate

router = APIRouter(prefix="/api/auth", tags=["auth"])
login_throttle = AuthThrottle(per_minute=5, per_hour=20)
login_ip_throttle = AuthThrottle(per_minute=30, per_hour=120)
registration_throttle = AuthThrottle(per_minute=3, per_hour=10)


def client_host(request: Request) -> str:
    return request.client.host if request.client else "unknown"


class RegisterReq(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=3, max_length=50)
    password: str = Field(min_length=6, max_length=128)


class LoginReq(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=3, max_length=50)
    password: str = Field(min_length=1, max_length=128)


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: int
    username: str
    role: str
    has_resume: bool


def auth_response(session: Session, user: User, *, check_resume: bool = False) -> AuthResponse:
    context = resolve_default_tenant(session, user)
    if context is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account unavailable")
    bind_tenant(session, context)
    return AuthResponse(
        access_token=create_access_token(user.id, user.username, context.legacy_role,
                                         tenant_public_id=context.tenant_public_id),
        user_id=user.id,
        username=user.username,
        role=context.legacy_role,
        has_resume=check_resume and has_resume(session, user.id),
    )


@router.post("/register", response_model=AuthResponse, status_code=201)
def register(req: RegisterReq, request: Request, session: Annotated[Session, Depends(get_session)]):
    if settings.AUTH_THROTTLE_ENABLED:
        registration_throttle.check(client_host(request))
    user = register_candidate(session, req.username, req.password)
    if user is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Username already taken")

    return auth_response(session, user)


@router.post("/login", response_model=AuthResponse)
def login(req: LoginReq, request: Request, session: Annotated[Session, Depends(get_session)]):
    if settings.AUTH_THROTTLE_ENABLED:
        host = client_host(request)
        login_ip_throttle.check(host)
        login_throttle.check(f"{host}:{req.username.strip().casefold()}")
    user = authenticate(session, req.username, req.password)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Incorrect username or password")

    return auth_response(session, user, check_resume=True)
