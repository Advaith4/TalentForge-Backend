from functools import lru_cache

from redis import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from src.config import settings


@lru_cache(maxsize=4)
def _connect(url: str) -> Redis:
    return Redis.from_url(
        url, socket_connect_timeout=1.0, socket_timeout=1.0,
        retry=Retry(NoBackoff(), 0), decode_responses=True,
    )


def get_redis() -> Redis | None:
    return _connect(settings.REDIS_URL) if settings.REDIS_URL else None
