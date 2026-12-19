"""Admit only as many concurrent API requests as the database pool can serve.

A request checks out its pooled connection inside a worker thread and keeps it until the
request ends, so it needs another worker thread for every later sync step. If more requests
start than the pool has connections, the newcomers fill every worker thread while they block
on checkout, the requests holding connections cannot get a thread to finish, and the API
stalls until the pool timeout fails them. Queuing excess requests on the event loop, before
they take a thread, keeps one connection available for every admitted request.
"""
import asyncio
from weakref import WeakKeyDictionary

from starlette.types import ASGIApp, Receive, Scope, Send

from src.config import settings
from src.database import connection as database
from src.database.parallel import MAX_PARALLEL_READS


def request_capacity(pool) -> int:
    """Concurrent requests a pool can serve, keeping headroom for one set of parallel reads."""
    if settings.API_MAX_CONCURRENT_REQUESTS > 0:
        return settings.API_MAX_CONCURRENT_REQUESTS
    size = getattr(pool, "size", lambda: 0)()
    overflow = max(getattr(pool, "_max_overflow", 0), 0)
    capacity = size + overflow
    if capacity <= 0:  # NullPool/StaticPool and similar: no fixed limit to protect.
        return 0
    return max(1, capacity - MAX_PARALLEL_READS)


class DatabaseAdmissionMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self._gates: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore | None] = WeakKeyDictionary()

    def _gate(self) -> asyncio.Semaphore | None:
        loop = asyncio.get_running_loop()
        if loop not in self._gates:
            capacity = request_capacity(database.engine.pool)
            self._gates[loop] = asyncio.Semaphore(capacity) if capacity else None
        return self._gates[loop]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith("/api"):
            await self.app(scope, receive, send)
            return
        gate = self._gate()
        if gate is None:
            await self.app(scope, receive, send)
            return
        async with gate:
            await self.app(scope, receive, send)
