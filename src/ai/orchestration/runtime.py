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
    """Run an AI step, retrying once after a short pause if every model was rate limited.

    The model router already moves between keys and models, so a rate limit here means all of them are busy; one
    short pause is worth trying, longer waits only hold up the user. Other errors are raised at once.
    """
    try:
        return func(*args)
    except Exception as exc:  # noqa: BLE001 - only rate limits are retried
        err = str(exc).lower()
        if "rate limit" not in err and "429" not in err:
            raise
        match = re.search(r"try again in ([0-9.]+)s", err)
        delay = min(float(match.group(1)) + 1.0 if match else 5.0, 10.0)
        logger.warning("Every AI model is rate limited in %s; retrying once in %.1fs.", func.__name__, delay)
        time.sleep(delay)
        return func(*args)
