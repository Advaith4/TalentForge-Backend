from datetime import UTC, datetime


def utc_now_naive() -> datetime:
    """Return UTC in the timezone-naive format used by the existing database columns."""
    return datetime.now(UTC).replace(tzinfo=None)
