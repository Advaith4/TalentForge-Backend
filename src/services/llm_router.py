import logging
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from threading import Lock

import httpx
import litellm
from crewai import LLM
from sqlalchemy.exc import SQLAlchemyError
from src.core.tenant_ai_credentials import configured_tenant_credentials
from src.services.tenant_ai_budget import refund_completion, reserve_completion, settle_completion

logger = logging.getLogger(__name__)

# Global Litellm Configuration
litellm.drop_params = True
_original_completion = litellm.completion

# Real keys from each provider start with these. A key with another prefix (an xAI key in a Groq slot, say) is
# skipped with a warning instead of failing every request it is tried on.
KEY_PREFIXES = {"groq": "gsk_", "nvidia_nim": "nvapi-"}


class APIKeyManager:
    """Manages API key pools per provider, tracking health and rate limits."""
    def __init__(self, configured_keys=None):
        self.keys_by_provider = {"groq": [], "nvidia_nim": []}
        self.health = {}
        self.cooldown_until = {}
        self.lock = Lock()
        if configured_keys is None:
            self._load_keys()
        else:
            for provider, key in configured_keys:
                self._register_key(provider, key)

    @property
    def keys(self) -> list[str]:
        """Backward-compatible accessor: every usable key, Groq first."""
        return [key for name in PROVIDERS for key in self.keys_by_provider.get(name, [])]

    def _register_key(self, provider: str, value: str, name: str = ""):
        val = value.strip()
        if not val:
            return
        prefix = KEY_PREFIXES.get(provider)
        if prefix and not val.startswith(prefix):
            logger.warning("Ignoring %s: it does not look like a %s key (expected it to start with %s).",
                           name or provider, provider, prefix)
            return
        pool = self.keys_by_provider.setdefault(provider, [])
        if val not in pool:
            pool.append(val)
            self.health[val] = True
            self.cooldown_until[val] = 0.0

    def _load_keys(self):
        for k, v in os.environ.items():
            if k.startswith("GROQ_API_KEY"):
                self._register_key("groq", v, k)
            elif k.startswith("NVIDIA_NIM_API_KEY"):
                self._register_key("nvidia_nim", v, k)

        if not self.keys_by_provider["nvidia_nim"] and not self.keys_by_provider["groq"]:
            logger.warning("No NVIDIA_NIM_API_KEY or GROQ_API_KEY found in environment.")
        else:
            logger.info(
                "Loaded %d NVIDIA NIM key(s) and %d Groq key(s).",
                len(self.keys_by_provider["nvidia_nim"]),
                len(self.keys_by_provider["groq"]),
            )

    def get_healthy_key(self, provider: str | None = None) -> str:
        target = (provider or get_active_provider()).strip().lower()
        if target not in self.keys_by_provider:
            return ""
        pool = self.keys_by_provider.get(target, [])
        with self.lock:
            now = time.time()
            for key in pool:
                if now >= self.cooldown_until.get(key, 0.0):
                    self.health[key] = True

            healthy = [k for k in pool if self.health.get(k, False)]
            if not healthy:
                if pool:
                    logger.warning("All %s keys are on cooldown. Falling back to primary key.", target)
                    return pool[0]
                return ""
            return healthy[0]

    def mark_unhealthy(self, key: str, cooldown_seconds: float = 60.0):
        if not key:
            return
        with self.lock:
            self.health[key] = False
            self.cooldown_until[key] = time.time() + cooldown_seconds
            logger.warning("Provider key marked unhealthy for %ss", cooldown_seconds)


@lru_cache(maxsize=128)
def _tenant_key_manager(tenant: str, configured_keys: tuple[tuple[str, str], ...]) -> APIKeyManager:
    return APIKeyManager(configured_keys)


def active_key_manager() -> APIKeyManager:
    scoped = configured_tenant_credentials()
    if scoped is None:
        return key_manager
    tenant, credentials = scoped
    keys = tuple((provider, secret.get_secret_value()) for provider in PROVIDERS
                 for secret in credentials.get(provider, []))
    return _tenant_key_manager(tenant, keys)


def _provider_scope() -> str:
    scoped = configured_tenant_credentials()
    return f"tenant:{scoped[0]}" if scoped is not None else "platform"


def get_active_provider() -> str:
    """The provider of the first usable model, else LLM_PROVIDER. Kept for callers that ask for one provider."""
    for chat_model in available_models():
        return chat_model.provider
    return (os.getenv("LLM_PROVIDER") or "nvidia_nim").strip().lower()


_KEY_ENV = {"groq": "GROQ_API_KEY", "nvidia_nim": "NVIDIA_NIM_API_KEY"}


def has_llm_api_key(provider: str | None = None) -> bool:
    """Whether the given provider, or with no provider any provider, has at least one usable key."""
    if provider is None:
        return any(has_llm_api_key(name) for name in PROVIDERS)
    target = provider.strip().lower()
    manager = active_key_manager()
    if manager is not key_manager:
        return bool(manager.keys_by_provider.get(target))
    env_key = os.getenv(_KEY_ENV.get(target, ""), "").strip()
    return bool(key_manager.keys_by_provider.get(target)) or env_key.startswith(KEY_PREFIXES.get(target, "\0"))


# ---------------------------------------------------------------------------------------------------------------
# Models. Every AI feature uses one ordered list of free models; a call moves to the next model when one is
# retired, missing, slow or failing. AI_MODELS overrides the list, for example
# "groq:openai/gpt-oss-120b,nvidia_nim:nvidia/nemotron-3-ultra-550b-a55b".
# ---------------------------------------------------------------------------------------------------------------
PROVIDERS = ("groq", "nvidia_nim")

# Fastest good answer first (timed on a real question, 18 December 2026): Groq's gpt-oss models answer in about a
# second; NVIDIA's take 5-10 seconds and back Groq up when its daily request limit runs out.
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
SLOW_MODEL_COOLDOWN_SECONDS = 5 * 60      # timed out or the provider failed
GONE_MODEL_COOLDOWN_SECONDS = 6 * 60 * 60  # retired or not offered
DEFAULT_TIMEOUT_SECONDS = float(os.getenv("AI_MODEL_TIMEOUT", "30"))


@dataclass(frozen=True)
class ChatModel:
    provider: str
    model: str

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"

    @property
    def litellm_name(self) -> str:
        return f"{self.provider}/{self.model}"


def _parse_models(value: str) -> list[tuple[str, str]]:
    pairs = []
    for item in value.split(","):
        provider, _, model = item.strip().partition(":")
        if provider.strip().lower() in PROVIDERS and model.strip():
            pairs.append((provider.strip().lower(), model.strip()))
    return pairs


def configured_models() -> list[ChatModel]:
    """AI_MODELS (or TAFO_MODELS) if set; otherwise the defaults, then any older single-model settings."""
    custom = (os.getenv("AI_MODELS") or os.getenv("TAFO_MODELS") or "").strip()
    pairs = _parse_models(custom) if custom else []
    if not pairs:
        pairs = list(DEFAULT_MODELS)
        if os.getenv("NVIDIA_NIM_MODEL"):
            pairs.append(("nvidia_nim", os.environ["NVIDIA_NIM_MODEL"].strip()))
        if os.getenv("MODEL_NAME"):
            pairs.append(("groq", os.environ["MODEL_NAME"].strip()))
    return [ChatModel(provider, model) for provider, model in dict.fromkeys(pairs)]


class ModelCatalog:
    """Each provider's offered models, fetched at most every 30 minutes. Unknown (None) when the list can't be read."""

    def __init__(self, fetch=None):
        self._fetch = fetch or self._fetch_models
        self._cache: dict[tuple[str, str], tuple[float, set[str] | None]] = {}
        self._lock = Lock()

    def offers(self, chat_model: ChatModel) -> bool:
        key = (_provider_scope(), chat_model.provider)
        with self._lock:
            fetched_at, models = self._cache.get(key, (0.0, None))
            if time.time() - fetched_at > MODEL_LIST_TTL_SECONDS:
                models = self._fetch(chat_model.provider)
                self._cache[key] = (time.time(), models)
        # If the list couldn't be fetched, try the model anyway: the call itself will say if it's gone.
        return models is None or chat_model.model in models

    @staticmethod
    def _fetch_models(provider: str) -> set[str] | None:
        url = MODEL_LIST_URLS.get(provider)
        key = active_key_manager().get_healthy_key(provider)
        if not url or not key:
            return None
        try:
            response = httpx.get(url(), headers={"Authorization": f"Bearer {key}"}, timeout=10)
            response.raise_for_status()
            return {item["id"] for item in response.json().get("data", [])}
        except Exception as exc:  # noqa: BLE001 - an unreachable list must not stop AI features
            logger.warning("Could not list %s models (%s); trying configured models anyway.", provider, type(exc).__name__)
            return None


catalog = ModelCatalog()
_resting_until: dict[tuple[str, ChatModel], float] = {}
_resting_lock = Lock()


def rest_model(chat_model: ChatModel, seconds: float) -> None:
    """Send a model to the back of the queue for a while."""
    with _resting_lock:
        _resting_until[(_provider_scope(), chat_model)] = time.monotonic() + seconds


def available_models(models: list[ChatModel] | None = None) -> list[ChatModel]:
    """Models with a key whose provider offers them, resting ones last (in case every model is having a bad minute)."""
    candidates = models if models is not None else configured_models()
    usable = [m for m in candidates if has_llm_api_key(m.provider) and catalog.offers(m)]
    now = time.monotonic()
    with _resting_lock:
        resting = [m for m in usable if _resting_until.get((_provider_scope(), m), 0) > now]
    return [m for m in usable if m not in resting] + resting


def default_model(provider: str | None = None) -> ChatModel:
    """The first usable model, or the first for the given provider. Falls back to the first configured one."""
    usable = available_models()
    if provider:
        usable = [m for m in usable if m.provider == provider.strip().lower()] or usable
    if usable:
        return usable[0]
    models = configured_models()
    return models[0] if models else ChatModel(*DEFAULT_MODELS[0])


def get_completion_model(provider: str | None = None, model: str | None = None) -> str:
    """LiteLLM name for a model: the given one, or the best usable model (of the given provider, if any)."""
    if model:
        target = (provider or default_model().provider).strip().lower()
        if target not in PROVIDERS:
            raise ValueError(f"Unknown provider: {target}")
        model = model.strip()
        return model if model.startswith(f"{target}/") else f"{target}/{model}"
    if provider and provider.strip().lower() not in PROVIDERS:
        raise ValueError(f"Unknown provider: {provider}")
    return default_model(provider).litellm_name


def get_llm(temperature=0.5, provider=None, model=None):
    """A CrewAI LLM for the best usable model. Calls still go through _routed_completion, so keys rotate and a failing
    model is replaced by the next one."""
    model_name = get_completion_model(provider=provider, model=model)
    chosen_provider = model_name.split("/", 1)[0]
    return LLM(
        model=model_name,
        temperature=temperature,
        api_key=active_key_manager().get_healthy_key(chosen_provider) or "missing-key",
        base_url=os.getenv("NVIDIA_NIM_BASE_URL", "https://integrate.api.nvidia.com/v1") if chosen_provider == "nvidia_nim" else None,
        timeout=DEFAULT_TIMEOUT_SECONDS,
    )


def _chat_model_for(model_name: str) -> ChatModel | None:
    provider, _, model = model_name.partition("/")
    return ChatModel(provider, model) if provider in PROVIDERS and model else None


def _classify(error: Exception) -> str:
    """rate_limit, auth, gone (model retired or unknown), unavailable (timeout, network, 5xx) or other."""
    text = f"{type(error).__name__} {error}".lower()
    if "rate limit" in text or "ratelimit" in text or "429" in text or "too many requests" in text:
        return "rate_limit"
    if "401" in text or "invalid api key" in text or "authentication" in text or "unauthorized" in text:
        return "auth"
    if any(marker in text for marker in ("decommission", "notfound", "not found", "does not exist", "404", "410",
                                         "end of life", "no longer available", "model_not_found",
                                         "no longer supported", "unknown model")):
        return "gone"
    if any(marker in text for marker in ("timeout", "timed out", "connection", "serviceunavailable", "503", "502",
                                         "500", "internalserver", "overloaded", "bad gateway")):
        return "unavailable"
    return "other"


def _routed_completion(*args, **kwargs):
    """Every litellm.completion call (CrewAI's included) comes through here.

    Keys rotate on rate limits and rejections; when a model is retired, missing, slow or failing, the call moves to
    the next model in the shared list. Pass fallback=False to try only the requested model (Tafo does its own).
    Errors about the request itself (a bad prompt, say) are raised straight away.
    """
    allow_fallback = kwargs.pop("fallback", True)
    for msg in kwargs.get("messages") or []:
        if isinstance(msg, dict):
            msg.pop("cache_breakpoint", None)
    kwargs.setdefault("timeout", DEFAULT_TIMEOUT_SECONDS)
    kwargs.setdefault("num_retries", 0)  # litellm's own retries would repeat a slow call; we move on instead

    requested_name = str(kwargs.pop("model", None) or (args[0] if args else ""))
    args = args[1:] if args else args
    requested = _chat_model_for(requested_name.strip())
    if requested is None:
        # A model from no configured provider (CrewAI's OpenAI default, say) would fail without a key: use ours.
        logger.warning("AI call asked for unsupported model %r; using the shared model list instead.", requested_name)
    chain = [requested] if requested else []
    if allow_fallback or requested is None:
        chain += [m for m in available_models() if m != requested]
    if not chain:
        raise RuntimeError("No AI model is configured. Set GROQ_API_KEY or NVIDIA_NIM_API_KEY.")

    manager = active_key_manager()
    last_exc: Exception | None = None
    for chat_model in chain:
        call = dict(kwargs, model=chat_model.litellm_name)
        call.pop("api_base", None)
        call.pop("base_url", None)
        if chat_model.provider == "nvidia_nim":
            call["api_base"] = os.getenv("NVIDIA_NIM_BASE_URL", "https://integrate.api.nvidia.com/v1")
        keys = manager.keys_by_provider.get(chat_model.provider, [])
        if manager is not key_manager and not keys:
            continue
        for _attempt in range(max(1, len(keys))):
            key = manager.get_healthy_key(chat_model.provider)
            if key:
                call["api_key"] = key
            reservation = reserve_completion(call, args)
            started = time.monotonic()
            try:
                response = _original_completion(*args, **call)
            except Exception as exc:  # noqa: BLE001 - classified below; unknown errors are re-raised
                last_exc = exc
                kind = _classify(exc)
                logger.warning("AI call to %s failed after %.1fs (%s: %s)", chat_model.label,
                               time.monotonic() - started, kind, type(exc).__name__)
                status_code = getattr(exc, "status_code", None)
                if type(status_code) is int:
                    rejected = 400 <= status_code < 500 and status_code not in (408, 499)
                else:
                    rejected = kind in {"rate_limit", "auth", "gone"}
                if rejected:
                    try:
                        refund_completion(reservation)
                    except SQLAlchemyError as refund_error:
                        logger.error("AI token refund failed after %s rejected the request (%s)",
                                     chat_model.label, type(refund_error).__name__)
                        raise exc from refund_error
                if kind == "rate_limit":
                    manager.mark_unhealthy(key, cooldown_seconds=60.0)
                    continue
                if kind == "auth":
                    manager.mark_unhealthy(key, cooldown_seconds=3600.0)
                    continue
                if kind == "gone":
                    rest_model(chat_model, GONE_MODEL_COOLDOWN_SECONDS)
                    break
                if kind == "unavailable":
                    rest_model(chat_model, SLOW_MODEL_COOLDOWN_SECONDS)
                    break
                raise
            else:
                settle_completion(reservation, response)
                return response
        else:
            # Every key of this provider was rate limited or rejected: let the next model try.
            rest_model(chat_model, 60.0)
    logger.error("Every AI model failed for this call. Last error: %s", type(last_exc).__name__ if last_exc else None)
    raise last_exc if last_exc else RuntimeError("No AI model could answer.")


key_manager = APIKeyManager()

# Apply global monkey-patch
litellm.completion = _routed_completion
