"""
src/core/memory.py
Dual-Tier Memory Architecture for Agentic Workflows.
Tier 1: Ephemeral Short-Term Working Memory (Session cache)
Tier 2: Persistent Long-Term Memory (Database & Vector Store bridge)
"""
import json
import logging
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any

from src.core.redis_client import get_redis
from src.core.tenancy import tenant_work_key

logger = logging.getLogger(__name__)

_TTL_SECONDS = 3600
_APPEND = """
if redis.call('EXISTS', KEYS[1]) == 0 then
    redis.call('HSET', KEYS[1], 'data:initialized', 'true')
end
local history = cjson.decode(redis.call('HGET', KEYS[1], 'history') or '[]')
history[#history + 1] = cjson.decode(ARGV[1])
redis.call('HSET', KEYS[1], 'history', cjson.encode(history))
redis.call('EXPIRE', KEYS[1], ARGV[2])
"""


class ShortTermWorkingMemory:
    """
    Tenant-scoped context buffer for active agentic tasks.
    Uses an expiring, JSON-only Redis hash when configured, or a local LRU.
    """
    def __init__(self, capacity: int = 100):
        self.capacity = capacity
        self._store: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def set_context(self, session_id: str, key: str, value: Any) -> None:
        storage_key = tenant_work_key(session_id)
        client = get_redis()
        if client is not None:
            remote = f"talentforge:ai-memory:v1:{storage_key}"
            with client.pipeline() as batch:
                batch.hset(remote, f"data:{key}", json.dumps(value))
                batch.expire(remote, _TTL_SECONDS)
                batch.execute()
            return
        if storage_key not in self._store:
            if len(self._store) >= self.capacity:
                self._store.popitem(last=False)
            self._store[storage_key] = {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "data": {},
                "history": [],
            }
        self._store[storage_key]["data"][key] = value
        self._store[storage_key]["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._store.move_to_end(storage_key)

    def get_context(self, session_id: str, key: str, default: Any = None) -> Any:
        storage_key = tenant_work_key(session_id)
        client = get_redis()
        if client is not None:
            raw = client.hget(f"talentforge:ai-memory:v1:{storage_key}", f"data:{key}")
            return json.loads(raw) if raw is not None else default
        if storage_key in self._store:
            self._store.move_to_end(storage_key)
            return self._store[storage_key]["data"].get(key, default)
        return default

    def append_step(self, session_id: str, agent: str, action: str, output: Any) -> None:
        storage_key = tenant_work_key(session_id)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent": agent,
            "action": action,
            "output": output,
        }
        client = get_redis()
        if client is not None:
            client.eval(_APPEND, 1, f"talentforge:ai-memory:v1:{storage_key}", json.dumps(entry), _TTL_SECONDS)
            return
        if storage_key not in self._store:
            self.set_context(session_id, "initialized", True)
        self._store[storage_key]["history"].append(entry)

    def get_history(self, session_id: str) -> list[dict[str, Any]]:
        storage_key = tenant_work_key(session_id)
        client = get_redis()
        if client is not None:
            raw = client.hget(f"talentforge:ai-memory:v1:{storage_key}", "history")
            return json.loads(raw) if raw is not None else []
        entry = self._store.get(storage_key)
        return list(entry["history"]) if entry is not None else []

    def clear(self, session_id: str) -> None:
        storage_key = tenant_work_key(session_id)
        client = get_redis()
        if client is not None:
            client.delete(f"talentforge:ai-memory:v1:{storage_key}")
        else:
            self._store.pop(storage_key, None)


# Global singleton instance for short-term working memory
working_memory = ShortTermWorkingMemory(capacity=200)

