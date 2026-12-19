"""
src/core/logging_middleware.py
Unified Request Context, Tracing, and Structured Logging Middleware for TalentForge AI.
"""
import asyncio
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from src.config import settings
from src.core.tenancy import TenantContext, current_tenant

logger = logging.getLogger("talentforge.audit")

EVIDENCE_LOGS_DIR = Path("evidence/logs")
AUDIT_LOG_FILE = EVIDENCE_LOGS_DIR / "audit_trace.jsonl"


def _persist_audit_log_to_db(entry: dict[str, Any], context: TenantContext | None) -> None:
    """Persist a structured audit entry to the database llmops_traces table."""
    from src.database.connection import tenant_session
    from src.models import LLMOpsTrace

    row = LLMOpsTrace(
        timestamp=datetime.now(timezone.utc),
        request_id=str(entry.get("request_id") or "req-unknown"),
        user_id=str(entry["user_id"]) if entry.get("user_id") is not None else None,
        agent=str(entry.get("agent") or "UnknownAgent"),
        tool=str(entry["tool"]) if entry.get("tool") is not None else None,
        latency_ms=float(entry.get("latency_ms") or 0.0),
        input_tokens=int(entry.get("input_tokens") or 0),
        output_tokens=int(entry.get("output_tokens") or 0),
        status=str(entry.get("status") or "SUCCESS"),
        details_json=json.dumps(entry.get("details") or {}),
    )
    with tenant_session(context) as session:
        session.add(row)
        session.commit()


def log_agent_execution(
    request_id: str,
    user_id: int | str | None,
    agent: str,
    tool: str | list[str] | None = None,
    latency_ms: float = 0.0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    status: str = "SUCCESS",
    details: dict[str, Any] | None = None,
    tenant: TenantContext | None = None,
) -> dict[str, Any]:
    """
    Standardized logger for Agent and Tool executions.
    Persists structured audit entries to the PostgreSQL database and emits to logger.
    """
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "user_id": user_id,
        "agent": agent,
        "tool": tool,
        "latency_ms": round(latency_ms, 2),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "status": status,
        "details": details or {},
    }

    context = tenant or current_tenant.get()
    if context is not None:
        entry["tenant_id"] = context.tenant_id
    if context is not None or settings.TENANT_ISOLATION_MODE == "compatibility":
        try:
            _persist_audit_log_to_db(entry, context)
        except Exception as exc:
            logger.warning("Failed to persist audit log to database: %s", exc)

    if os.getenv("AUDIT_LOG_TO_FILE", "").strip().lower() in {"1", "true", "yes"}:
        try:
            EVIDENCE_LOGS_DIR.mkdir(parents=True, exist_ok=True)
            with open(AUDIT_LOG_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as exc:
            logger.warning("Failed to write to audit log file: %s", exc)

    logger.info("AUDIT_TRACE: %s", json.dumps(entry))
    return entry


class RequestTracingMiddleware(BaseHTTPMiddleware):
    """
    FastAPI middleware that assigns a UUID X-Request-ID to every incoming request
    and tracks HTTP latency.
    """
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        request_id = request.headers.get("X-Request-ID") or f"req-{uuid.uuid4().hex[:12]}"
        request.state.request_id = request_id
        start_time = time.perf_counter()

        response = await call_next(request)

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{latency_ms:.2f}"

        # Offload DB audit write so API latency is unaffected
        if request.url.path.startswith("/api/"):
            route = request.scope.get("route")
            route_template = getattr(route, "path_format", "/api/{unmatched}")
            asyncio.create_task(
                asyncio.to_thread(
                    log_agent_execution,
                    request_id=request_id,
                    user_id=getattr(request.state, "user_id", None),
                    agent="HttpGateway",
                    tool=f"{request.method} {route_template}",
                    latency_ms=latency_ms,
                    status=f"HTTP_{response.status_code}",
                    details={"status_code": response.status_code},
                    tenant=getattr(request.state, "tenant_context", None),
                )
            )

        return response
