"""Tafo's answers: simple messages answered directly, questions answered by an AI from records the user may see."""
import logging
import time

from src.models import User
from src.services.rag.access_control import RAGAccessControl
from src.services.rag.chat_service import RAGChatService

from . import intents
from .models import TafoModels
from .prompts import canned_reply, system_prompt, user_prompt
from .records import records_for

logger = logging.getLogger(__name__)


def used_sources(answer: str, sources: list[dict]) -> list[dict]:
    """Sources worth showing: documents the answer names, plus live records once. A document that was searched
    but not used would only mislead."""
    lowered = answer.lower()
    shown, seen = [], set()
    for source in sources:
        if source.get("collection") == "database":
            key = "database"
        else:
            name = (source.get("filename") or "").strip()
            if not name or name.lower() not in lowered:
                continue
            key = name.lower()
        if key not in seen:
            seen.add(key)
            shown.append(source)
    return shown


class TafoUnavailable(RuntimeError):
    """No AI model could answer. The caller should say so instead of guessing."""


class TafoChatService:
    def __init__(self, rag: RAGChatService | None = None, models: TafoModels | None = None,
                 access: RAGAccessControl | None = None, records=records_for):
        self.records = records
        self.rag = rag or RAGChatService()
        self.models = models or TafoModels()
        self.access = access or RAGAccessControl()

    def reply(self, user: User, message: str) -> dict:
        started = time.monotonic()
        text = (message or "").strip()
        if not text:
            raise ValueError("Type a message for Tafo.")
        kind = intents.classify(text)
        if kind != intents.QUESTION:
            return self._result(canned_reply(kind, user), kind=kind)

        # Only collections and records this user's role may see; candidates only their own.
        plan = self.access.build_plan(user)
        live = self.records(user, text)
        gathered = self.rag.gather_context(text, plan.collections, filters=plan.filters, user=user)
        # The router may add the same personal records; don't send them twice.
        context = gathered.context if live.text and live.text in gathered.context else \
            "\n\n".join(part for part in (live.text, gathered.context) if part.strip())
        completion = self.models.complete([
            {"role": "system", "content": system_prompt(user)},
            {"role": "user", "content": user_prompt(text, context)},
        ])
        if completion is None:
            raise TafoUnavailable("No AI model is available.")
        logger.info("Tafo reply user_id=%s role=%s kind=%s model=%s sources=%d %.1fs", user.id, user.role, kind,
                    completion.model.label, len(gathered.sources), time.monotonic() - started)
        sources = used_sources(completion.text, live.sources + gathered.sources)
        return self._result(completion.text, kind=kind, sources=sources,
                            collections_used=gathered.collections_used, model=completion.model.label)

    @staticmethod
    def _result(answer: str, *, kind: str, sources=None, collections_used=None, model=None) -> dict:
        return {"answer": answer, "kind": kind, "sources": sources or [], "collections_used": collections_used or [],
                "model": model}
