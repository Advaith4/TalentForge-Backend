import os
import sys
from pathlib import Path

import appdirs


def _configure_console_encoding() -> None:
    """
    Prefer UTF-8 output on Windows without replacing pytest/stdout capture objects.
    Reconfiguring the existing streams avoids teardown errors during test runs.
    """
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                continue



def _disable_broken_local_proxies() -> None:
    """
    Some Windows setups inject dead proxy vars like 127.0.0.1:9, which break
    outbound HTTP for Groq, Jooble, RapidAPI, and related SDKs. Clear only
    those known-bad values and leave legitimate proxy configs untouched.
    """
    proxy_vars = (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "GIT_HTTP_PROXY",
        "GIT_HTTPS_PROXY",
    )
    bad_markers = ("127.0.0.1:9", "localhost:9")

    for var in proxy_vars:
        value = os.getenv(var, "")
        if value and any(marker in value for marker in bad_markers):
            os.environ.pop(var, None)


def _prepare_crewai_storage() -> None:
    os.environ.setdefault("CREWAI_STORAGE_DIR", "talentforge_local")
    os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("CREWAI_DISABLE_TRACKING", "true")
    storage_root = Path.cwd() / "data" / ".crewai_storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    appdirs.user_data_dir = lambda appname=None, appauthor=None, version=None, roaming=False: str(
        storage_root / (appauthor or "CrewAI") / (appname or "talentforge_local")
    )


def configure_runtime() -> None:
    _configure_console_encoding()
    _disable_broken_local_proxies()
    _prepare_crewai_storage()
