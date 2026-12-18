import logging
import os
import time
from threading import Lock

import litellm
from crewai import LLM

logger = logging.getLogger(__name__)

# Global Litellm Configuration
litellm.drop_params = True
_original_completion = litellm.completion

# Real keys from each provider start with these. A key with another prefix (an xAI key in a Groq slot, say) is
# skipped with a warning instead of failing every request it is tried on.
KEY_PREFIXES = {"groq": "gsk_", "nvidia_nim": "nvapi-"}


class APIKeyManager:
    """Manages API key pools per provider, tracking health and rate limits."""
    def __init__(self):
        self.keys_by_provider = {"groq": [], "nvidia_nim": []}
        self.health = {}
        self.cooldown_until = {}
        self.lock = Lock()
        self._load_keys()

    @property
    def keys(self) -> list[str]:
        """Backward-compatible accessor for active/Groq key pool."""
        return self.keys_by_provider.get(get_active_provider(), []) or self.keys_by_provider["groq"]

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
            logger.warning(f"Key ending with ...{key[-4:]} marked unhealthy. Cooldown for {cooldown_seconds}s.")


def get_active_provider() -> str:
    """Return the configured LLM provider ('nvidia_nim' or 'groq')."""
    return (os.getenv("LLM_PROVIDER") or "nvidia_nim").strip().lower()


def has_llm_api_key(provider: str | None = None) -> bool:
    """Check whether at least one API key is configured for the active or given provider."""
    target = (provider or get_active_provider()).strip().lower()
    if target == "nvidia_nim":
        return bool(os.getenv("NVIDIA_NIM_API_KEY", "").strip() or key_manager.keys_by_provider["nvidia_nim"])
    if target == "groq":
        return bool(os.getenv("GROQ_API_KEY", "").strip() or key_manager.keys_by_provider["groq"])
    return False


def get_completion_model(provider: str | None = None, model: str | None = None) -> str:
    """Resolve the LiteLLM model identifier for the active provider."""
    active_provider = (provider or get_active_provider()).strip().lower()
    if active_provider == "nvidia_nim":
        model_name = (model or os.getenv("NVIDIA_NIM_MODEL") or "meta/llama-3.1-8b-instruct").strip()
        if not model_name.startswith("nvidia_nim/"):
            model_name = f"nvidia_nim/{model_name}"
        return model_name
    if active_provider == "groq":
        model_name = (model or os.getenv("MODEL_NAME") or "llama-3.1-8b-instant").strip()
        if not model_name.startswith("groq/"):
            model_name = f"groq/{model_name}"
        return model_name
    raise ValueError(f"Unknown provider: {active_provider}")


key_manager = APIKeyManager()

def _routed_completion(*args, **kwargs):
    """
    Intercepts litellm.completion to inject healthy keys and handle rate limit retries transparently.
    Also removes incompatible parameters like 'cache_breakpoint'.
    """
    if kwargs.get("messages"):
        for msg in kwargs["messages"]:
            msg.pop("cache_breakpoint", None)

    model_str = str(kwargs.get("model") or (args[0] if args else "")).lower()
    provider = "nvidia_nim" if model_str.startswith("nvidia_nim/") else "groq"
    if provider == "nvidia_nim" and not kwargs.get("api_base"):
        kwargs["api_base"] = os.getenv("NVIDIA_NIM_BASE_URL", "https://integrate.api.nvidia.com/v1")

    max_retries = max(1, len(key_manager.keys_by_provider.get(provider, [])))
    last_exc = None

    for _attempt in range(max_retries):
        key = key_manager.get_healthy_key(provider)
        if key:
            kwargs["api_key"] = key

        try:
            return _original_completion(*args, **kwargs)
        except Exception as e:
            last_exc = e
            err_str = str(e).lower()
            if "rate limit" in err_str or "429" in err_str or "decommission" in err_str:
                logger.warning(f"Rate limit or 429 hit on key ...{key[-4:] if key else 'None'}. Marking unhealthy.")
                key_manager.mark_unhealthy(key, cooldown_seconds=60.0)
            elif key and ("401" in err_str or "invalid api key" in err_str or "authentication" in err_str):
                logger.warning(f"Key ...{key[-4:]} was rejected by {provider}. Trying the next one.")
                key_manager.mark_unhealthy(key, cooldown_seconds=3600.0)
            else:
                raise e

    logger.error("All available LLM keys exhausted or failed due to rate limits.")
    raise last_exc

# Apply global monkey-patch
litellm.completion = _routed_completion

def get_llm(temperature=0.5, provider=None, model=None):
    """
    Returns a configured CrewAI LLM using the centralized router logic.
    Supports NVIDIA NIM and Groq providers.
    """
    active_provider = (provider or get_active_provider()).strip().lower()
    model_name = get_completion_model(provider=active_provider, model=model)

    if active_provider == "nvidia_nim":
        return LLM(
            model=model_name,
            temperature=temperature,
            api_key=key_manager.get_healthy_key("nvidia_nim") or os.getenv("NVIDIA_NIM_API_KEY", "dummy"),
            base_url=os.getenv("NVIDIA_NIM_BASE_URL", "https://integrate.api.nvidia.com/v1"),
            timeout=25.0,
        )
    if active_provider == "groq":
        return LLM(
            model=model_name,
            temperature=temperature,
            api_key=key_manager.get_healthy_key("groq") or os.getenv("GROQ_API_KEY", "dummy"),
            timeout=25.0,
        )
    raise ValueError(f"Unknown provider: {active_provider}")
