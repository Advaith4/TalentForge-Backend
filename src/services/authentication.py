from sqlmodel import Session, select

from src.core.security import hash_password, verify_password
from src.models import Resume, User

_DUMMY_PASSWORD_HASH = hash_password("unused-login-placeholder")


def _find_user(session: Session, username: str) -> User | None:
    return session.exec(select(User).where(User.username == username)).first()


def register_candidate(
    session: Session,
    username: str,
    password: str,
    email: str | None = None,
) -> User | None:
    if _find_user(session, username):
        return None

    clean_email = email.strip().lower() if email and email.strip() else None
    user = User(
        username=username,
        email=clean_email,
        hashed_password=hash_password(password),
        role="candidate",
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    return user


def authenticate(session: Session, username: str, password: str) -> User | None:
    user = _find_user(session, username)
    stored_hash = (user.hashed_password or "").strip() if user else ""
    try:
        verified = verify_password(password, stored_hash or _DUMMY_PASSWORD_HASH)
    except ValueError:
        return None
    return user if stored_hash and verified else None


def has_resume(session: Session, user_id: int) -> bool:
    return session.exec(select(Resume.id).where(Resume.user_id == user_id)).first() is not None
