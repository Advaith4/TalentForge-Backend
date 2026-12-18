"""The shared model list: every AI call moves to the next model when one is retired, slow or out of keys."""
from types import SimpleNamespace

import pytest

from src.services import llm_router
from src.services.llm_router import ChatModel, _classify, _routed_completion


class FakeCatalog:
    def offers(self, chat_model):
        return True


@pytest.fixture
def router(monkeypatch):
    """Two providers, two Groq keys, a catalog that offers everything, nobody resting."""
    monkeypatch.setattr(llm_router, "catalog", FakeCatalog())
    monkeypatch.setattr(llm_router, "_resting_until", {})
    manager = llm_router.key_manager
    monkeypatch.setattr(manager, "keys_by_provider", {"groq": ["gsk_one", "gsk_two"], "nvidia_nim": ["nvapi-one"]})
    monkeypatch.setattr(manager, "health", {})
    monkeypatch.setattr(manager, "cooldown_until", {})
    for key in ("gsk_one", "gsk_two", "nvapi-one"):
        manager.health[key] = True
        manager.cooldown_until[key] = 0.0
    monkeypatch.setenv("AI_MODELS", "groq:first,groq:second,nvidia_nim:third")
    calls = []

    def install(behaviour):
        def fake(*args, **kwargs):
            calls.append((kwargs["model"], kwargs.get("api_key"), kwargs.get("timeout"), kwargs.get("num_retries")))
            result = behaviour(kwargs["model"], kwargs.get("api_key"))
            if isinstance(result, Exception):
                raise result
            return SimpleNamespace(model=kwargs["model"], text=result)
        monkeypatch.setattr(llm_router, "_original_completion", fake)
        return calls
    return install


def test_classify():
    assert _classify(Exception("Error code: 429 - Rate limit reached")) == "rate_limit"
    assert _classify(Exception("401 Invalid API Key")) == "auth"
    assert _classify(Exception("The model `llama-3.1-8b-instant` has been decommissioned")) == "gone"
    assert _classify(type("NotFoundError", (Exception,), {})("404 page not found")) == "gone"
    assert _classify(Exception("Error code: 410 - The model has reached its end of life")) == "gone"
    assert _classify(type("Timeout", (Exception,), {})("Request timed out")) == "unavailable"
    assert _classify(ValueError("context length exceeded")) == "other"


def test_retired_model_moves_to_the_next_and_rests(router):
    calls = router(lambda model, key: Exception("model decommissioned") if model == "groq/first" else "ok")
    result = _routed_completion(model="groq/first", messages=[])
    assert result.model == "groq/second"
    assert [c[0] for c in calls] == ["groq/first", "groq/second"]
    assert calls[0][2] == llm_router.DEFAULT_TIMEOUT_SECONDS and calls[0][3] == 0
    # Next call skips the retired model while it rests.
    calls.clear()
    assert _routed_completion(model="groq/second", messages=[]).model == "groq/second"
    assert llm_router.available_models()[-1] == ChatModel("groq", "first")


def test_rate_limited_key_rotates_then_provider_falls_back(router):
    calls = router(lambda model, key: Exception("429 rate limit") if model.startswith("groq/") else "ok")
    result = _routed_completion(model="groq/first", messages=[])
    assert result.model == "nvidia_nim/third"
    assert [(c[0], c[1]) for c in calls][:2] == [("groq/first", "gsk_one"), ("groq/first", "gsk_two")]


def test_request_errors_are_not_retried(router):
    calls = router(lambda model, key: ValueError("context length exceeded"))
    with pytest.raises(ValueError):
        _routed_completion(model="groq/first", messages=[])
    assert len(calls) == 1


def test_unsupported_model_uses_the_shared_list_and_fallback_false_tries_one(router):
    calls = router(lambda model, key: "ok")
    assert _routed_completion(model="gpt-4o-mini", messages=[]).model == "groq/first"
    calls.clear()
    router(lambda model, key: Exception("timed out"))
    with pytest.raises(Exception):
        _routed_completion(model="groq/second", messages=[], fallback=False)
    assert len(calls) == 1


def test_default_model_skips_providers_without_keys(router, monkeypatch):
    monkeypatch.setattr(llm_router.key_manager, "keys_by_provider", {"groq": [], "nvidia_nim": ["nvapi-one"]})
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert llm_router.get_completion_model() == "nvidia_nim/third"
    assert llm_router.get_completion_model(provider="nvidia_nim", model="x/y") == "nvidia_nim/x/y"
