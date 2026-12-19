from sqlmodel import Session, select, text

from src.config import settings
from src.core.security import hash_password, verify_password
from src.models import Resume, User

_DUMMY_PASSWORD_HASH = hash_password("unused-login-placeholder")


def _find_user(session: Session, username: str) -> User | None:
    return session.exec(select(User).where(User.username == username)).first()


def register_candidate(session: Session, username: str, password: str) -> User | None:
    if settings.TENANT_ISOLATION_MODE == "enforced":
        user_id = session.connection().execute(text(
            "SELECT public.tf_register_candidate(:username, :verifier)",
        ), {"username": username, "verifier": hash_password(password)}).scalar_one()
        session.commit()
        return load_verified_identity(session, user_id) if user_id is not None else None
    if _find_user(session, username):
        return None

    user = User(username=username, hashed_password=hash_password(password), role="candidate")
    session.add(user)
    session.commit()
    session.refresh(user)
    return user


def authenticate(session: Session, username: str, password: str) -> User | None:
    if settings.TENANT_ISOLATION_MODE == "enforced":
        if "\x00" in password or "\x00" in username:
            return None
        user_id = session.connection().execute(text(
            "SELECT public.tf_verify_login(:username, :password)",
        ), {"username": username, "password": password}).scalar_one()
        return load_verified_identity(session, user_id) if user_id is not None else None
    user = _find_user(session, username)
    stored_hash = (user.hashed_password or "").strip() if user else ""
    try:
        verified = verify_password(password, stored_hash or _DUMMY_PASSWORD_HASH)
    except ValueError:
        return None
    return user if stored_hash and verified else None


def load_verified_identity(session: Session, user_id: int) -> User | None:
    """Load the account identified by a verified credential or bearer token."""
    if settings.TENANT_ISOLATION_MODE == "enforced":
        session.connection().execute(text(
            "SELECT set_config('app.user_id', :user_id, true)",
        ), {"user_id": str(user_id)})
    return session.get(User, user_id)


def has_resume(session: Session, user_id: int) -> bool:
    return session.exec(select(Resume.id).where(Resume.user_id == user_id)).first() is not None
