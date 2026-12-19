"""Tenant-owned interview cache with persisted records as the source of truth."""

import json
from collections import OrderedDict
from copy import deepcopy
from threading import Lock

from redis.exceptions import RedisError

from src.core.redis_client import get_redis
from src.core.tenancy import tenant_work_key
from src.models import InterviewSession, MockInterviewSession


class InterviewStateCache:
    _ttl_seconds = 3600
    _local_capacity = 512

    def __init__(self):
        self._local = OrderedDict()
        self._lock = Lock()

    @staticmethod
    def _key(record: InterviewSession | MockInterviewSession) -> str:
        namespace = f"interview:{record.__tablename__}:{record.session_token}"
        return f"talentforge:state:v1:{tenant_work_key(namespace, user_id=record.user_id)}"

    def get(self, record: InterviewSession | MockInterviewSession) -> dict | None:
        key = self._key(record)
        client = get_redis()
        if client is None:
            with self._lock:
                value = self._local.get(key)
                if value is not None:
                    self._local.move_to_end(key)
        else:
            try:
                raw = client.get(key)
                value = json.loads(raw) if raw else None
            except (RedisError, ValueError):
                return None
        if not isinstance(value, dict):
            return None
        try:
            matches = (
                value.get("messages") == json.loads(record.messages or "[]")
                and value.get("personalization_context") == json.loads(record.personalization_context or "{}")
                and value.get("difficulty") == record.difficulty
            )
        except ValueError:
            return None
        return deepcopy(value) if matches else None

    def put(self, record: InterviewSession | MockInterviewSession, state: dict) -> None:
        key = self._key(record)
        client = get_redis()
        if client is None:
            with self._lock:
                self._local[key] = deepcopy(state)
                self._local.move_to_end(key)
                if len(self._local) > self._local_capacity:
                    self._local.popitem(last=False)
        else:
            try:
                client.set(key, json.dumps(state), ex=self._ttl_seconds)
            except (RedisError, TypeError, ValueError):
                # An optional cache failure cannot invalidate a persisted answer.
                pass

    def discard(self, record: InterviewSession | MockInterviewSession) -> None:
        key = self._key(record)
        client = get_redis()
        if client is None:
            with self._lock:
                self._local.pop(key, None)
        else:
            try:
                client.delete(key)
            except RedisError:
                pass


interview_state_cache = InterviewStateCache()
