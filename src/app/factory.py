import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.api.routes import (
    admin,
    applications,
    auth,
    candidates,
    dashboard,
    departments,
    designations,
    employees,
    interview,
    jobs,
    lifecycle,
    mock_interview,
    notifications,
    onboarding,
    organizations,
    pipeline,
    profile,
    promotions,
    rag,
    resume,
    salary,
    system,
    tafo,
    tickets,
    training,
)
from src.app.middleware import configure_middleware
from src.config import settings
from src.core.exceptions import http_exception_handler, validation_exception_handler
from src.database.connection import create_db_and_tables, engine
from src.database.migration_state import verify_migrations
from src.database.tenant_rls import assert_runtime_role

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting TalentForge AI...")
    if settings.TENANT_ISOLATION_MODE == "enforced" and settings.DATABASE_SCHEMA_MODE != "migrated":
        raise RuntimeError("Enforced tenant isolation requires Alembic-managed schema mode")
    if settings.DATABASE_SCHEMA_MODE == "migrated":
        verify_migrations(engine)
        if settings.TENANT_ISOLATION_MODE == "enforced":
            with engine.connect() as connection:
                assert_runtime_role(connection)
    else:
        create_db_and_tables()
    yield
    logger.info("Shutting down.")


def create_app() -> FastAPI:
    application = FastAPI(
        title=settings.APP_NAME,
        version="2.0.0",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        lifespan=lifespan,
    )
    configure_middleware(application)
    application.add_exception_handler(StarletteHTTPException, http_exception_handler)
    application.add_exception_handler(RequestValidationError, validation_exception_handler)

    for module in (
        system,
        auth,
        resume,
        jobs,
        applications,
        pipeline,
        candidates,
        employees,
        dashboard,
        interview,
        mock_interview,
        departments,
        designations,
        lifecycle,
        tickets,
        salary,
        promotions,
        notifications,
        onboarding,
        organizations,
        training,
        profile,
        rag,
        tafo,
        admin,
    ):
        application.include_router(module.router)
    return application
