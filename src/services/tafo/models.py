"""Which chat model answers Tafo, with fallback across providers.

Tafo tries an ordered list of (provider, model) pairs. A pair is skipped when its provider has no key or no longer
offers the model; a call that fails or comes back empty moves on to the next pair. Set TAFO_MODELS to change the
order, for example "groq:openai/gpt-oss-120b,nvidia_nim:nvidia/nemotron-3-ultra-550b-a55b".
"""
import logging
import os
import time
from dataclasses import dataclass
from threading import Lock

import httpx
import litellm

from src.services.llm_router import get_completion_model, has_llm_api_key, key_manager

logger = logging.getLogger(__name__)

# Free models, fastest good answer first (timed on a real Tafo question, 18 December 2026): Groq's gpt-oss models
# answer in about a second; NVIDIA's take 5-10 seconds and back Groq up when its daily request limit runs out.
# nemotron-3.5-super-vl-120b timed out on real questions, and nemotron-3.5-lightning returned empty answers.
DEFAULT_MODELS = (
    ("groq", "openai/gpt-oss-120b"),
    ("groq", "openai/gpt-oss-20b"),
    ("nvidia_nim", "nvidia/nemotron-3-ultra-550b-a55b"),
    ("nvidia_nim", "minimaxai/minimax-m3.1-flash"),
)
MODEL_LIST_URLS = {
    "nvidia_nim": lambda: f"{os.getenv('NVIDIA_NIM_BASE_URL') or 'https://integrate.api.nvidia.com/v1'}/models",
    "groq": lambda: "https://api.groq.com/openai/v1/models",
}
MODEL_LIST_TTL_SECONDS = 30 * 60
# A model that failed or timed out is skipped for this long, so one slow provider doesn't delay every answer.
FAILURE_COOLDOWN_SECONDS = 5 * 60


@dataclass(frozen=True)
class ChatModel:
    provider: str
    model: str

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"


def configured_models() -> list[ChatModel]:
    """TAFO_MODELS if set; otherwise the configured provider's own model, then the defaults. Duplicates removed."""
    pairs: list[tuple[str, str]] = []
    custom = os.getenv("TAFO_MODELS", "").strip()
    if custom:
        for item in custom.split(","):
            provider, _, model = item.strip().partition(":")
            if provider and model:
                pairs.append((provider.strip().lower(), model.strip()))
    else:
        pairs.extend(DEFAULT_MODELS)
        if os.getenv("NVIDIA_NIM_MODEL"):
            pairs.append(("nvidia_nim", os.environ["NVIDIA_NIM_MODEL"].strip()))
        if os.getenv("MODEL_NAME"):
            pairs.append(("groq", os.environ["MODEL_NAME"].strip()))
    return [ChatModel(provider, model) for provider, model in dict.fromkeys(pairs)]


class ModelCatalog:
    """Each provider's offered models, fetched at most every 30 minutes. Unknown when the list can't be fetched."""

    def __init__(self, fetch=None):
        self._fetch = fetch or self._fetch_models
        self._cache: dict[str, tuple[float, set[str] | None]] = {}
        self._lock = Lock()

    def offers(self, chat_model: ChatModel) -> bool:
        with self._lock:
            fetched_at, models = self._cache.get(chat_model.provider, (0.0, None))
            if time.time() - fetched_at > MODEL_LIST_TTL_SECONDS:
                models = self._fetch(chat_model.provider)
                self._cache[chat_model.provider] = (time.time(), models)
        # If the list couldn't be fetched, try the model anyway: the call itself will say if it's gone.
        return models is None or chat_model.model in models

    @staticmethod
    def _fetch_models(provider: str) -> set[str] | None:
        url = MODEL_LIST_URLS.get(provider)
        key = key_manager.get_healthy_key(provider) or os.getenv(
            {"nvidia_nim": "NVIDIA_NIM_API_KEY", "groq": "GROQ_API_KEY"}.get(provider, ""), "").strip()
        if not url or not key:
            return None
        try:
            response = httpx.get(url(), headers={"Authorization": f"Bearer {key}"}, timeout=10)
            response.raise_for_status()
            return {item["id"] for item in response.json().get("data", [])}
        except Exception as exc:  # noqa: BLE001 - an unreachable list must not stop the chat
            logger.warning("Could not list %s models (%s); trying configured models anyway.", provider, type(exc).__name__)
            return None


@dataclass(frozen=True)
class Completion:
    text: str
    model: ChatModel


class TafoModels:
    """Sends a chat to the first model that can answer it. Returns None when none can."""

    def __init__(self, models: list[ChatModel] | None = None, catalog: ModelCatalog | None = None,
                 completion=None, timeout: float | None = None):
        self.models = models
        self.catalog = catalog or ModelCatalog()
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
                    model=get_completion_model(provider=chat_model.provider, model=chat_model.model),
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    timeout=self.timeout,
                    num_retries=0,  # litellm otherwise retries a timeout twice, tripling the wait
                    max_retries=0,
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
