from datetime import timedelta, timezone
from hashlib import sha256
from hmac import compare_digest
from uuid import UUID, uuid4

from fastapi import HTTPException, Request, Response
from jose import JWTError
from sqlmodel import Session, select

from src.config import settings
from src.core.security import decode_jwt, encode_jwt
from src.core.tenancy import TenantContext
from src.models.tenancy import BrowserSession
from src.services.authentication import load_verified_identity
from src.shared.time import utc_now_naive

ACCESS_COOKIE = "tf_access"
REFRESH_COOKIE = "tf_refresh"
REFRESH_PATH = "/api/auth"
REFRESH_LIFETIME = timedelta(days=7)


def require_browser_request(request: Request) -> None:
    # A cross-origin browser cannot send this header without an approved CORS preflight.
    origin = request.headers.get("origin")
    if request.headers.get("x-talentforge-browser") != "1" or (origin and origin not in settings.ALLOWED_ORIGINS):
        raise HTTPException(status_code=403, detail="Browser request verification failed")


def _digest(token: str) -> str:
    return sha256(token.encode("ascii")).hexdigest()


def issue_browser_session(
    session: Session, response: Response, context: TenantContext, access_token: str, record: BrowserSession | None = None,
) -> None:
    if record is None:
        record = BrowserSession(
            id=str(uuid4()), user_id=context.user.id, tenant_id=context.tenant_id,
            expires_at=utc_now_naive() + REFRESH_LIFETIME,
        )
    refresh_token = encode_jwt(
        {"sub": str(record.user_id), "sid": record.id, "jti": uuid4().hex,
         "iss": "talentforge", "aud": "talentforge-refresh", "exp": record.expires_at.replace(tzinfo=timezone.utc)},
    )
    record.token_hash = _digest(refresh_token)
    session.add(record)
    session.commit()
    options = {"httponly": True, "secure": settings.AUTH_COOKIE_SECURE, "samesite": "lax"}
    response.set_cookie(ACCESS_COOKIE, access_token, max_age=900, path="/api", **options)
    remaining = max(0, int((record.expires_at - utc_now_naive()).total_seconds()))
    response.set_cookie(REFRESH_COOKIE, refresh_token, max_age=remaining, path=REFRESH_PATH, **options)
    response.headers["Cache-Control"] = "no-store"


def lock_browser_session(session: Session, request: Request):
    token = request.cookies.get(REFRESH_COOKIE)
    if not token:
        return None, None
    try:
        claims = decode_jwt(token, audience="talentforge-refresh", issuer="talentforge",
                            options={"require_exp": True, "require_aud": True, "require_iss": True})
        user_id = int(claims["sub"])
        session_id = str(UUID(claims["sid"]))
    except (JWTError, ValueError, KeyError, TypeError):
        return None, None
    user = load_verified_identity(session, user_id)
    record = session.exec(select(BrowserSession).where(
        BrowserSession.id == session_id, BrowserSession.user_id == user_id,
    ).with_for_update()).one_or_none()
    if record is None or record.revoked_at or record.expires_at <= utc_now_naive():
        return None, None
    if not compare_digest(record.token_hash, _digest(token)):
        revoke_browser_session(session, record)
        return None, None
    return record, user


def revoke_browser_session(session: Session, record: BrowserSession) -> None:
    record.revoked_at = utc_now_naive()
    session.add(record)
    session.commit()


def clear_browser_cookies(response: Response) -> None:
    response.delete_cookie(ACCESS_COOKIE, path="/api", secure=settings.AUTH_COOKIE_SECURE, httponly=True)
    response.delete_cookie(REFRESH_COOKIE, path=REFRESH_PATH, secure=settings.AUTH_COOKIE_SECURE, httponly=True)
    response.headers["Cache-Control"] = "no-store"
