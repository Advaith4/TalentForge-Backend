"""
src/core/security.py
Handles password hashing (bcrypt) and JWT creation/verification.
"""
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import bcrypt
from jose import JWTError, jwt

from src.config import settings

# ── Password helpers ──────────────────────────────────────────────────────────

def hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode(), bcrypt.gensalt()).decode()


def verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode(), hashed.encode())


# ── JWT helpers ───────────────────────────────────────────────────────────────

def create_access_token(
    user_id: int, username: str, role: str = "candidate", *, tenant_public_id: str | None = None,
    browser: bool = False, membership_id: int | None = None, access_generation: int = 0,
) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=15 if browser else settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {
        "sub": str(user_id),
        "username": username,
        "role": role,
        "exp": expire,
    }
    if tenant_public_id is not None:
        payload["tid"] = tenant_public_id
        payload["tenant_generation"] = access_generation
    if browser:
        payload.update(mid=membership_id, jti=uuid4().hex, iss="talentforge", aud="talentforge-api")
    return encode_jwt(payload)


def encode_jwt(payload: dict) -> str:
    return jwt.encode(payload, settings.SECRET_KEY, algorithm=settings.ALGORITHM, headers={"kid": settings.JWT_KEY_ID})


def decode_jwt(token: str, *, audience: str, **kwargs) -> dict:
    key_id = jwt.get_unverified_header(token).get("kid")
    if key_id is None:
        key = settings.JWT_PREVIOUS_KEYS.get("legacy", settings.SECRET_KEY)
    elif not isinstance(key_id, str):
        raise JWTError("Invalid key identifier")
    elif key_id == settings.JWT_KEY_ID:
        key = settings.SECRET_KEY
    else:
        key = settings.JWT_PREVIOUS_KEYS.get(key_id)
    if not key:
        raise JWTError("Unknown key identifier")
    return jwt.decode(token, key, algorithms=[settings.ALGORITHM], audience=audience, **kwargs)


def decode_token(token: str) -> dict | None:
    """Returns the decoded payload or None if invalid/expired."""
    try:
        claims = decode_jwt(token, audience="talentforge-api", options={"require_exp": True})
        if "aud" in claims and claims.get("iss") != "talentforge":
            return None
        return claims
    except JWTError:
        return None
