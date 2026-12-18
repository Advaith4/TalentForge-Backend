from collections import OrderedDict, deque
from math import ceil
from threading import Lock
from time import monotonic

from fastapi import HTTPException


class AuthThrottle:
    """Thread-safe sliding windows for one API worker."""

    def __init__(self, per_minute: int, per_hour: int, max_keys: int = 10_000,
                 message: str = "Too many authentication attempts. Try again later."):
        self.message = message
        self.per_minute = per_minute
        self.per_hour = per_hour
        self.max_keys = max_keys
        self.attempts: OrderedDict[str, deque[float]] = OrderedDict()
        self.lock = Lock()

    def check(self, key: str) -> None:
        with self.lock:
            now = monotonic()
            while self.attempts:
                oldest_key = next(iter(self.attempts))
                if self.attempts[oldest_key][-1] > now - 3600:
                    break
                self.attempts.popitem(last=False)

            if key not in self.attempts:
                if len(self.attempts) >= self.max_keys:
                    oldest = next(iter(self.attempts.values()))
                    self.reject(ceil(oldest[-1] + 3600 - now), self.per_hour, self.message)
                self.attempts[key] = deque()

            attempts = self.attempts[key]
            while attempts and attempts[0] <= now - 3600:
                attempts.popleft()

            if len(attempts) >= self.per_hour:
                self.reject(ceil(attempts[0] + 3600 - now), self.per_hour, self.message)
            if len(attempts) >= self.per_minute:
                retry_after = ceil(attempts[-self.per_minute] + 60 - now)
                if retry_after > 0:
                    self.reject(retry_after, self.per_minute, self.message)

            attempts.append(now)
            self.attempts.move_to_end(key)

    @staticmethod
    def reject(retry_after: int, limit: int, message: str = "Too many authentication attempts. Try again later.") -> None:
        raise HTTPException(
            status_code=429,
            detail=message,
            headers={
                "Retry-After": str(retry_after),
                "X-RateLimit-Limit": str(limit),
                "X-RateLimit-Remaining": "0",
            },
        )
