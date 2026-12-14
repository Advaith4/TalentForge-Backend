import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Response, status
from sqlalchemy import text

from src.config import settings
from src.database.connection import engine
from src.services.rag.chroma_service import ChromaService

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health", tags=["system"])
@router.get("/api/health", include_in_schema=False)
def health_check():
    """Liveness probe: fast non-blocking response confirming process is alive."""
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "service": "talentforge-ai",
        "version": "2.0.0",
    }


@router.get("/ready", tags=["system"])
@router.get("/api/ready", tags=["system"])
def readiness_check(response: Response):
    """Readiness probe: verifies all dependent subsystems (Database, Vector DB, AI Gateway)."""
    components = {
        "database": "unknown",
        "vector_store": "unknown",
        "llm_gateway": "ready" if (getattr(settings, "NVIDIA_NIM_API_KEY", None) or getattr(settings, "GROQ_API_KEY", None)) else "fallback_mode",
    }
    healthy = True

    # 1. Database Ping
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        components["database"] = "connected"
    except Exception as exc:
        logger.error("Readiness check DB error: %s", exc)
        components["database"] = f"error: {exc!s}"
        healthy = False

    # 2. Vector Store Ping (Supabase pgvector / ChromaDB)
    try:
        chroma = ChromaService()
        chroma.heartbeat()
        components["vector_store"] = "connected"
    except Exception as exc:
        logger.warning("Readiness check ChromaDB warning: %s", exc)
        components["vector_store"] = f"warning: {exc!s}"

    status_str = "ready" if healthy else "degraded"
    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return {
        "status": status_str,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "components": components,
    }


@router.get("/", tags=["system"], include_in_schema=False)
def root():
    """Root backend service info."""
    return {
        "service": "talentforge-ai",
        "status": "ok",
        "docs": "/api/docs",
    }
