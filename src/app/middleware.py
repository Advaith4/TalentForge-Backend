from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from src.app.admission import DatabaseAdmissionMiddleware
from src.config import settings
from src.core.logging_middleware import RequestTracingMiddleware
from src.core.security_headers import SecurityHeadersMiddleware


def configure_middleware(app: FastAPI) -> None:
    app.add_middleware(RequestTracingMiddleware)
    # GZip compression for all responses ≥ 512 bytes (JS, JSON, HTML)
    app.add_middleware(GZipMiddleware, minimum_size=512)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-CSRF-Token", "X-Request-ID",
                       "X-TalentForge-Browser", "X-TalentForge-Tenant"],
        expose_headers=["Retry-After", "X-RateLimit-Limit", "X-RateLimit-Remaining", "X-Request-ID"],
    )
    app.add_middleware(SecurityHeadersMiddleware)
    # Outermost: queue requests on the event loop before they can hold a thread or a connection.
    app.add_middleware(DatabaseAdmissionMiddleware)
