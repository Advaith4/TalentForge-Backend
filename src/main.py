"""ASGI entry point for TalentForge."""

import logging

from src.app.bootstrap import configure_runtime

configure_runtime()

from src.app.factory import create_app  # noqa: E402
from src.config import settings  # noqa: E402

logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)

app = create_app()
