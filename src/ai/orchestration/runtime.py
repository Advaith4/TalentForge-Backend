import json
import logging
import re
import time

logger = logging.getLogger(__name__)


def extract_json(raw: str, task_name: str = "LLM") -> dict | None:
    logger.debug("%s raw output length: %d", task_name, len(raw) if raw else 0)
    if not raw:
        return None

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    try:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return json.loads(match.group())
    except json.JSONDecodeError:
        pass

    logger.warning("extract_json could not parse JSON from %s output", task_name)
    return None


def run_with_retries(func, *args):
    """Exponential backoff for rate-limited LLM APIs."""
    last_exc = None
    for attempt in range(4):
        try:
            return func(*args)
        except Exception as exc:
            last_exc = exc
            err = str(exc).lower()
            if "rate limit" in err or "429" in err or "decommission" in err:
                match = re.search(r"try again in ([0-9.]+)s", err)
                delay = float(match.group(1)) + 2.0 if match else 20 * (attempt + 1)
                logger.warning(
                    "Rate limit hit in %s. Retrying in %.1fs... (attempt %d/4)",
                    func.__name__,
                    delay,
                    attempt + 1,
                )
                time.sleep(delay)
            else:
                raise
    logger.error(
        "%s failed after 4 retries. Last error: %s",
        func.__name__,
        last_exc,
    )
    raise last_exc
