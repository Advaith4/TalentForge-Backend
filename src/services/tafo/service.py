"""Tafo's answers: simple messages answered directly, questions answered by an AI from records the user may see."""
import logging
import time

from src.models import User
from src.services.rag.access_control import RAGAccessControl
from src.services.rag.chat_service import RAGChatService

from . import intents
from .models import TafoModels
from .prompts import canned_reply, system_prompt, user_prompt

logger = logging.getLogger(__name__)


class TafoUnavailable(RuntimeError):
    """No AI model could answer. The caller should say so instead of guessing."""


class TafoChatService:
    def __init__(self, rag: RAGChatService | None = None, models: TafoModels | None = None,
                 access: RAGAccessControl | None = None):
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
        gathered = self.rag.gather_context(text, plan.collections, filters=plan.filters, user=user)
        completion = self.models.complete([
            {"role": "system", "content": system_prompt(user)},
            {"role": "user", "content": user_prompt(text, gathered.context)},
        ])
        if completion is None:
            raise TafoUnavailable("No AI model is available.")
        logger.info("Tafo reply user_id=%s role=%s kind=%s model=%s sources=%d %.1fs", user.id, user.role, kind,
                    completion.model.label, len(gathered.sources), time.monotonic() - started)
        return self._result(completion.text, kind=kind, sources=gathered.sources,
                            collections_used=gathered.collections_used, model=completion.model.label)

    @staticmethod
    def _result(answer: str, *, kind: str, sources=None, collections_used=None, model=None) -> dict:
        return {"answer": answer, "kind": kind, "sources": sources or [], "collections_used": collections_used or [],
                "model": model}
