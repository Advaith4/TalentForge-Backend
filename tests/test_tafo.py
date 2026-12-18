"""Tafo: simple messages, model fallback, role-limited records and the chat endpoint."""
import os
import uuid
from types import SimpleNamespace

os.environ["AUTO_CREATE_DB_SCHEMA"] = "true"

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from src.api.routes.tafo import get_tafo_service
from src.core.security import create_access_token
from src.database.connection import create_db_and_tables, engine
from src.main import app
from src.models import User
from src.services.llm_router import APIKeyManager
from src.services.rag.chat_service import GatheredContext
from src.services.tafo import intents
from src.services.tafo.models import ChatModel, TafoModels, configured_models
from src.services.tafo.prompts import canned_reply, system_prompt
from src.services.tafo.records import Records, records_for
from src.services.tafo.service import TafoChatService, TafoUnavailable, used_sources

NO_RECORDS = lambda user, question: Records()


@pytest.mark.parametrize("message,kind", [
    ("hi", "greeting"), ("Hi!", "greeting"), ("hello tafo", "greeting"), ("Good morning", "greeting"),
    ("heyyy", "greeting"), ("thanks", "thanks"), ("Thank you so much!", "thanks"), ("bye", "farewell"),
    ("what can you do?", "help"), ("Who are you", "help"),
    ("hi, what is my leave balance?", "question"), ("How many leave days do I have?", "question"),
    ("history of the company", "question"), ("", "question"),
])
def test_classify(message, kind):
    assert intents.classify(message) == kind


def _user(role, name="asha_k", user_id=7):
    return User(id=user_id, username=name, role=role, hashed_password="x")


def test_greetings_and_prompts_follow_the_role():
    assert "your applications" in canned_reply("greeting", _user("candidate"))
    assert canned_reply("greeting", _user("hr")).startswith("Hi asha k!")
    assert "hiring, candidates, employees" in canned_reply("help", _user("hr"))
    prompt = system_prompt(_user("employee"))
    assert "signed-in employee" in prompt and "use only the facts in RECORDS" in prompt
    assert "protected characteristics" in prompt


def _response(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


class FakeCatalog:
    def __init__(self, missing=()):
        self.missing = set(missing)

    def offers(self, chat_model):
        return chat_model.model not in self.missing


def test_models_skip_missing_failing_and_empty_ones(monkeypatch):
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-test")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    calls = []

    def completion(model, **kwargs):
        calls.append(model)
        if model.endswith("broken"):
            raise RuntimeError("provider down")
        return _response("" if model.endswith("quiet") else "Hello from " + model)

    models = [ChatModel("nvidia_nim", "gone"), ChatModel("nvidia_nim", "broken"), ChatModel("groq", "quiet"),
              ChatModel("groq", "good"), ChatModel("groq", "never-reached")]
    result = TafoModels(models, catalog=FakeCatalog(missing={"gone"}), completion=completion).complete(
        [{"role": "user", "content": "hi"}])
    assert result.text == "Hello from groq/good" and result.model == ChatModel("groq", "good")
    assert calls == ["nvidia_nim/broken", "groq/quiet", "groq/good"]

    def always_down(**kwargs):
        raise RuntimeError("down")
    assert TafoModels(models, catalog=FakeCatalog(), completion=always_down).complete([]) is None


def test_models_need_a_key_and_follow_tafo_models(monkeypatch):
    monkeypatch.delenv("NVIDIA_NIM_API_KEY", raising=False)
    monkeypatch.setattr("src.services.llm_router.key_manager.keys_by_provider", {"groq": ["gsk_x"], "nvidia_nim": []})
    models = TafoModels([ChatModel("nvidia_nim", "a"), ChatModel("groq", "b")], catalog=FakeCatalog())
    assert models.available() == [ChatModel("groq", "b")]
    monkeypatch.setenv("TAFO_MODELS", "groq:openai/gpt-oss-20b, nvidia_nim:nvidia/x")
    assert configured_models() == [ChatModel("groq", "openai/gpt-oss-20b"), ChatModel("nvidia_nim", "nvidia/x")]


def test_keys_for_another_provider_are_ignored(monkeypatch):
    for name in [n for n in os.environ if n.startswith(("GROQ_API_KEY", "NVIDIA_NIM_API_KEY"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_real")
    monkeypatch.setenv("GROQ_API_KEY_1", "xai-not-groq")
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-real")
    manager = APIKeyManager()
    assert manager.keys_by_provider == {"groq": ["gsk_real"], "nvidia_nim": ["nvapi-real"]}


class FakeRag:
    def __init__(self, context="--- Document: leave.pdf ---\nAnnual leave is 18 days."):
        self.context = context
        self.calls = []

    def gather_context(self, query, collections, filters=None, user=None):
        self.calls.append((query, collections, filters, user.role))
        return GatheredContext(self.context, [{"filename": "leave.pdf"}], ["company_policies"])


class FakeModels:
    def __init__(self, text="You get 18 days of annual leave (Source: leave.pdf)."):
        self.text = text
        self.messages = None

    def complete(self, messages, **kwargs):
        self.messages = messages
        return SimpleNamespace(text=self.text, model=ChatModel("nvidia_nim", "test")) if self.text else None


def test_service_answers_greetings_without_search_or_ai():
    rag, models = FakeRag(), FakeModels()
    result = TafoChatService(rag, models, records=NO_RECORDS).reply(_user("candidate"), "hi")
    assert result["kind"] == "greeting" and "your applications" in result["answer"]
    assert rag.calls == [] and models.messages is None


def test_service_answers_questions_from_role_limited_records():
    rag, models = FakeRag(), FakeModels()
    result = TafoChatService(rag, models, records=NO_RECORDS).reply(_user("candidate", user_id=42), "What is the leave policy?")
    assert result == {"answer": "You get 18 days of annual leave (Source: leave.pdf).", "kind": "question",
                      "sources": [{"filename": "leave.pdf"}], "collections_used": ["company_policies"],
                      "model": "nvidia_nim:test"}
    query, collections, filters, role = rag.calls[0]
    assert role == "candidate" and "employee_knowledge" not in collections
    assert filters["candidate_profiles"] == {"user_id": "42"}  # candidates only see their own records
    assert "Annual leave is 18 days." in models.messages[1]["content"]
    assert "signed-in candidate" in models.messages[0]["content"]


def test_service_says_when_nothing_was_found_and_when_ai_is_down():
    models = FakeModels()
    TafoChatService(FakeRag(context=""), models, records=NO_RECORDS).reply(_user("employee"), "Where is the office?")
    assert "No matching records were found" in models.messages[1]["content"]
    with pytest.raises(TafoUnavailable):
        TafoChatService(FakeRag(), FakeModels(text=""), records=NO_RECORDS).reply(_user("hr"), "How many open jobs?")


@pytest.mark.integration
@pytest.mark.parametrize("role", ["candidate", "employee", "manager", "hr", "admin"])
def test_chat_endpoint_for_every_role(role):
    create_db_and_tables()
    with Session(engine) as s:
        user = User(username=f"tafo_{role}_{uuid.uuid4().hex[:8]}", hashed_password="x", role=role)
        s.add(user)
        s.commit()
        s.refresh(user)
        headers = {"Authorization": f"Bearer {create_access_token(user.id, user.username, user.role)}"}
    models = FakeModels()
    app.dependency_overrides[get_tafo_service] = lambda: TafoChatService(FakeRag(), models, records=NO_RECORDS)
    client = TestClient(app)
    try:
        hello = client.post("/api/tafo/chat", headers=headers, json={"message": "Hello"})
        assert hello.status_code == 200 and hello.json()["kind"] == "greeting"
        answer = client.post("/api/tafo/chat", headers=headers, json={"message": "What is the leave policy?"})
        assert answer.status_code == 200 and answer.json()["sources"] == [{"filename": "leave.pdf"}]
        assert client.post("/api/tafo/chat", headers=headers, json={"message": ""}).status_code == 422
        assert client.post("/api/tafo/chat", headers=headers, json={"message": "x" * 2001}).status_code == 422
        models.text = ""
        down = client.post("/api/tafo/chat", headers=headers, json={"message": "Any open jobs?"})
        assert down.status_code == 503 and "can't reach its AI service" in down.json()["error"]
    finally:
        app.dependency_overrides.pop(get_tafo_service, None)
    assert client.post("/api/tafo/chat", json={"message": "hi"}).status_code in (401, 403)


def test_a_failed_model_goes_to_the_back_of_the_queue(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    calls, kwargs_seen = [], []

    def completion(model, **kwargs):
        calls.append(model)
        kwargs_seen.append(kwargs)
        if model == "groq/slow":
            raise TimeoutError("too slow")
        return _response("ok")

    models = TafoModels([ChatModel("groq", "slow"), ChatModel("groq", "fast")], catalog=FakeCatalog(), completion=completion)
    models.complete([])
    models.complete([])
    assert calls == ["groq/slow", "groq/fast", "groq/fast"]
    assert kwargs_seen[0]["num_retries"] == 0


def test_only_sources_the_answer_used_are_shown():
    sources = [{"filename": "leave.pdf"}, {"filename": "cultural_diversity.txt"}, {"collection": "database"},
               {"collection": "database"}, {"filename": "leave.pdf"}]
    assert used_sources("Annual leave is 18 days (Source: leave.pdf).", sources) == [
        {"filename": "leave.pdf"}, {"collection": "database"}]


def test_service_puts_live_records_before_documents():
    models = FakeModels()
    live = lambda user, question: Records("SOURCE: Live TalentForge records\nEmployees: 3", [{"collection": "database"}])
    result = TafoChatService(FakeRag(), models, records=live).reply(_user("hr"), "Tell me about the employees")
    content = models.messages[1]["content"]
    assert content.index("Employees: 3") < content.index("Annual leave is 18 days.")
    assert result["sources"] == [{"collection": "database"}, {"filename": "leave.pdf"}]


@pytest.mark.integration
def test_records_follow_the_role():
    from src.models import Employee
    create_db_and_tables()
    tag = uuid.uuid4().hex[:6]
    with Session(engine, expire_on_commit=False) as s:
        users = {name: User(username=f"{name}_{tag}", hashed_password="x", role=role) for name, role in
                 [("hr", "hr"), ("boss", "manager"), ("other_boss", "manager"), ("ana", "employee"), ("ben", "employee")]}
        s.add_all(users.values())
        s.commit()
        for u in users.values():
            s.refresh(u)
        s.add_all([
            Employee(user_id=users["ana"].id, employee_code=f"A{tag}", full_name=f"Ana Zeta{tag}", department="Finance",
                     designation="Analyst", salary=99999, phone="555-0100", manager_id=users["boss"].id),
            Employee(user_id=users["ben"].id, employee_code=f"B{tag}", full_name=f"Ben Zeta{tag}", department="Sales",
                     designation="Lead", manager_id=users["other_boss"].id),
        ])
        s.commit()
        hr, boss, ana = users["hr"], users["boss"], users["ana"]

    company = records_for(hr, f"tell me about zeta{tag}").text
    assert f"Ana Zeta{tag}" in company and f"Ben Zeta{tag}" in company and "matching the question" in company
    assert "99999" not in company and "555-0100" not in company  # no salary or phone in chat records
    team = records_for(boss, "who is on my team?").text
    assert f"Ana Zeta{tag}" in team and f"Ben Zeta{tag}" not in team and "Direct reports: 1" in team
    own = records_for(ana, "what is my department?")
    assert f"Ben Zeta{tag}" not in own.text and own.sources[0]["collection"] == "database"
