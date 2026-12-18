from datetime import datetime, timezone


def utc_now_naive() -> datetime:
    """Return UTC in the timezone-naive format used by the existing database columns."""
    return datetime.now(timezone.utc).replace(tzinfo=None)
