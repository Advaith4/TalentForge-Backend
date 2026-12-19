import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from redis import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlmodel import Session

from src.ai import guardrails
from src.api import dependencies
from src.config import settings
from src.core.auth_throttle import AuthThrottle
from src.core.memory import ShortTermWorkingMemory
from src.core.redis_throttle import check_shared_limit
from src.core.tenancy import TenantContext, current_tenant, tenant_work_key
from src.database.connection import engine
from src.models import CandidateDocument, EmployeeDocument, InterviewSession, Tenant, User
from src.services.document_storage import legacy_document_path
from src.services.interview_state_cache import InterviewStateCache
from src.services.tenant_ai_budget import reserve_completion, settle_completion


def test_tenants_and_users_have_independent_local_ai_state(monkeypatch):
    monkeypatch.setattr(settings, "REDIS_URL", "")
    user = User(id=12, username="actor", hashed_password="")
    another_user = User(id=13, username="other", hashed_password="")
    first = TenantContext(1, "first", user, "candidate")
    other_tenant = TenantContext(2, "other", user, "candidate")
    colleague = TenantContext(1, "first", another_user, "candidate")
    memory = ShortTermWorkingMemory()
    throttle = AuthThrottle(per_minute=1, per_hour=2)
    monkeypatch.setattr(dependencies, "_ai_throttle", lambda _feature: throttle)
    check_rate = dependencies.ai_rate_limit("interview")
    prompt = f"I have five years of Python experience. {uuid4()}"
    calls = []
    monkeypatch.setattr(guardrails, "_guard_score", lambda body: calls.append(body) or 0.0)

    state = {}
    restore = current_tenant.set(first)
    try:
        memory.set_context("same-session", "note", "first tenant")
        state[tenant_work_key("same-session")] = "first interview"
        check_rate(user)
        guardrails.injection_check(prompt)
        guardrails.injection_check(prompt)
        assert calls == [prompt]

        current_tenant.set(other_tenant)
        assert memory.get_context("same-session", "note") is None
        assert state.get(tenant_work_key("same-session")) is None
        memory.append_step("same-session", "Agent", "created", "second tenant")
        check_rate(user)
        guardrails.injection_check(prompt)
        assert calls == [prompt, prompt]

        current_tenant.set(colleague)
        assert memory.get_context("same-session", "note") is None
        assert state.get(tenant_work_key("same-session")) is None
        check_rate(another_user)

        current_tenant.set(first)
        assert memory.get_context("same-session", "note") == "first tenant"
        assert memory.get_history("same-session") == []
        assert state[tenant_work_key("same-session")] == "first interview"
        with pytest.raises(HTTPException) as rejected:
            check_rate(user)
        assert rejected.value.status_code == 429
    finally:
        current_tenant.reset(restore)


def test_enforced_ai_state_requires_context(monkeypatch):
    monkeypatch.setattr(settings, "TENANT_ISOLATION_MODE", "enforced")
    monkeypatch.setattr(settings, "REDIS_URL", "")
    with pytest.raises(PermissionError, match="Tenant context"):
        ShortTermWorkingMemory().set_context("same-session", "note", "unscoped")
    calls = []
    monkeypatch.setattr(guardrails, "_guard_score", lambda body: calls.append(body) or 0.0)
    prompt = f"I have five years of Python experience. {uuid4()}"
    guardrails.injection_check(prompt)
    guardrails.injection_check(prompt)
    assert calls == [prompt, prompt]


def test_ai_local_limit_stays_warm_during_redis_outage(monkeypatch):
    throttle = AuthThrottle(per_minute=2, per_hour=5)

    class RedisStub:
        available = True

        def eval(self, *_args):
            if not self.available:
                raise RedisConnectionError("Redis unavailable")
            return 0, 0

    redis = RedisStub()
    monkeypatch.setattr(dependencies, "_ai_throttle", lambda _feature: throttle)
    monkeypatch.setattr(dependencies, "get_redis", lambda: redis)
    user = User(id=123, username="fixture", hashed_password="")
    token = current_tenant.set(TenantContext(1, "first", user, "candidate"))
    try:
        check = dependencies.ai_rate_limit("chat")
        check(user)
        redis.available = False
        check(user)
        with pytest.raises(HTTPException) as limited:
            check(user)
        assert limited.value.status_code == 429
    finally:
        current_tenant.reset(token)


def test_monthly_budget_is_shared_and_reconciles_provider_usage(monkeypatch):
    monkeypatch.setattr("src.services.tenant_ai_budget.litellm.token_counter", lambda **kwargs: 10)
    user = User(id=123, username="fixture", hashed_password="")
    tag = uuid4().hex
    with Session(engine) as session:
        first = Tenant(slug=f"budget-a-{tag}", name="First")
        second = Tenant(slug=f"budget-b-{tag}", name="Second")
        session.add_all([first, second])
        session.flush()
        contexts = [TenantContext(tenant.id, tenant.public_id, user, "employee", 30)
                    for tenant in (first, second)]
        session.commit()

    def reserve():
        return reserve_completion({"model": "fixture/fixture", "max_tokens": 10}, ())

    token = current_tenant.set(contexts[0])
    try:
        first_reservation = reserve()
        assert first_reservation.tokens == 20
        with pytest.raises(HTTPException) as limited:
            reserve()
        assert limited.value.status_code == 429
        settle_completion(first_reservation, SimpleNamespace(usage=SimpleNamespace(total_tokens=10)))
        assert reserve().tokens == 20
        current_tenant.set(contexts[1])
        assert reserve().tokens == 20
    finally:
        current_tenant.reset(token)


def test_legacy_document_paths_cannot_cross_tenant_or_user_roots(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DOCUMENT_STORAGE_ROOT", str(tmp_path))
    monkeypatch.setattr(settings, "TENANT_ISOLATION_MODE", "enforced")
    user = User(id=123, username="fixture", hashed_password="")
    token = current_tenant.set(TenantContext(1, "first", user, "employee"))
    try:
        own = tmp_path / "tenants" / "first" / "document.pdf"
        unrelated = tmp_path / "tenants" / "second" / "document.pdf"
        candidate_file = tmp_path / "users" / "123" / "document.pdf"
        for path in (own, unrelated, candidate_file):
            path.parent.mkdir(parents=True)
            path.write_bytes(b"document")
        employee = EmployeeDocument(tenant_id=1, user_id=123, document_type="Resume", original_filename="document.pdf",
                                    stored_path=str(own))
        assert legacy_document_path(employee) == own
        employee.stored_path = str(unrelated)
        assert legacy_document_path(employee) is None
        employee.stored_path = str(candidate_file)
        assert legacy_document_path(employee) is None
        candidate = CandidateDocument(user_id=123, document_type="Resume", original_filename="document.pdf",
                                      stored_path=str(candidate_file))
        assert legacy_document_path(candidate) == candidate_file
        candidate.user_id = 456
        assert legacy_document_path(candidate) is None
    finally:
        current_tenant.reset(token)


def test_redis_shares_limits_and_memory_without_crossing_tenants(monkeypatch):
    url = os.getenv("TEST_REDIS_URL")
    if not url:
        pytest.skip("Set TEST_REDIS_URL to the disposable Redis test service")
    monkeypatch.setattr(settings, "REDIS_URL", url)
    client = Redis.from_url(url)
    second_worker = Redis.from_url(url)
    user = User(id=12, username="actor", hashed_password="")
    first = TenantContext(1, "first", user, "candidate")
    second = TenantContext(2, "second", user, "candidate")
    scope = uuid4().hex
    throttle = AuthThrottle(per_minute=3, per_hour=8)
    first_memory, other_memory = ShortTermWorkingMemory(), ShortTermWorkingMemory()
    interview = InterviewSession(
        user_id=user.id, session_token=scope, role="Developer", messages='[{"role":"ai","content":"Question?"}]',
    )
    interview_state = {"messages": [{"role": "ai", "content": "Question?"}],
                       "personalization_context": {}, "difficulty": interview.difficulty}

    def try_request(redis, key):
        try:
            check_shared_limit(redis, key, throttle)
            return 200
        except HTTPException as exc:
            assert int(exc.headers["Retry-After"]) > 0
            return exc.status_code

    restore = current_tenant.set(first)
    keys = []
    try:
        first_key = tenant_work_key(scope)
        keys.append(first_key)
        with ThreadPoolExecutor(8) as workers:
            results = list(workers.map(lambda index: try_request(
                client if index % 2 == 0 else second_worker, first_key,
            ), range(8)))
        assert results.count(200) == 3
        assert results.count(429) == 5
        first_memory.set_context(scope, "note", {"owner": "first"})
        other_memory.append_step(scope, "Agent", "recorded", 1)
        assert other_memory.get_context(scope, "note") == {"owner": "first"}
        assert first_memory.get_history(scope)[0]["output"] == 1
        verdict = guardrails.Verdict(True, "model", 0.85, ("test",))
        guardrails._Cache().put(first_key, verdict)
        assert guardrails._Cache().get(first_key) == verdict
        InterviewStateCache().put(interview, interview_state)
        assert InterviewStateCache().get(interview) == interview_state
        interview.messages = '[]'
        assert InterviewStateCache().get(interview) is None
        interview.messages = '[{"role":"ai","content":"Question?"}]'

        current_tenant.set(second)
        second_key = tenant_work_key(scope)
        keys.append(second_key)
        assert try_request(second_worker, second_key) == 200
        assert other_memory.get_context(scope, "note") is None
        assert other_memory.get_history(scope) == []
        assert guardrails._Cache().get(second_key) is None
        assert InterviewStateCache().get(interview) is None
        other_memory.set_context(scope, "note", "second")
        current_tenant.set(first)
        assert first_memory.get_context(scope, "note") == {"owner": "first"}
        assert client.ttl(f"talentforge:ai-memory:v1:{first_key}") > 0
        InterviewStateCache().discard(interview)
    finally:
        current_tenant.reset(restore)
        for key in keys:
            client.delete(
                f"talentforge:ai-rate:v1:{key}", f"talentforge:ai-memory:v1:{key}", f"talentforge:guard:v1:{key}",
            )
        client.close()
        second_worker.close()
