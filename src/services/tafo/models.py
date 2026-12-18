"""Which chat model answers Tafo. The model list is shared with every AI feature (see llm_router).

Tafo walks the list itself, rather than leaving it to the router, so that it can also move on when a model returns
an empty answer, and can tell the user which model answered.
"""
import logging
import os
import time
from dataclasses import dataclass

import litellm

from src.services.llm_router import (  # noqa: F401 - ChatModel and configured_models are re-exported for callers
    ChatModel,
    ModelCatalog,
    catalog as shared_catalog,
    configured_models,
    has_llm_api_key,
)

logger = logging.getLogger(__name__)

# A model that failed or timed out is skipped for this long, so one slow provider doesn't delay every answer.
FAILURE_COOLDOWN_SECONDS = 5 * 60


@dataclass(frozen=True)
class Completion:
    text: str
    model: ChatModel


class TafoModels:
    """Sends a chat to the first model that can answer it. Returns None when none can."""

    def __init__(self, models: list[ChatModel] | None = None, catalog: ModelCatalog | None = None,
                 completion=None, timeout: float | None = None):
        self.models = models
        self.catalog = catalog or shared_catalog
        self.completion = completion
        self.timeout = timeout or float(os.getenv("TAFO_MODEL_TIMEOUT", "15"))
        self._failed_until: dict[ChatModel, float] = {}

    def available(self) -> list[ChatModel]:
        candidates = self.models if self.models is not None else configured_models()
        now = time.monotonic()
        usable = [m for m in candidates if has_llm_api_key(m.provider) and self.catalog.offers(m)]
        resting = [m for m in usable if self._failed_until.get(m, 0) > now]
        # Models that failed recently go last rather than vanishing, in case every model is having a bad minute.
        return [m for m in usable if m not in resting] + resting

    def complete(self, messages: list[dict], *, max_tokens: int = 800, temperature: float = 0.3) -> Completion | None:
        complete = self.completion or litellm.completion  # read late so llm_router's key handling applies
        for chat_model in self.available():
            started = time.monotonic()
            try:
                response = complete(
                    model=chat_model.litellm_name,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=self.timeout,
                    num_retries=0,  # litellm otherwise retries a timeout twice, tripling the wait
                    fallback=False,  # Tafo walks the model list itself
                )
                text = (response.choices[0].message.content or "").strip()
            except Exception as exc:  # noqa: BLE001 - any provider failure moves on to the next model
                logger.warning("Tafo model %s failed after %.1fs: %s", chat_model.label, time.monotonic() - started,
                               type(exc).__name__)
                self._failed_until[chat_model] = time.monotonic() + FAILURE_COOLDOWN_SECONDS
                continue
            if text:
                logger.info("Tafo answered with %s in %.1fs", chat_model.label, time.monotonic() - started)
                return Completion(text, chat_model)
            logger.warning("Tafo model %s returned an empty answer; trying the next one.", chat_model.label)
            self._failed_until[chat_model] = time.monotonic() + FAILURE_COOLDOWN_SECONDS
        return None
