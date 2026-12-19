"""Resolve deployment-provisioned provider credentials for the active tenant."""

from src.config import settings
from src.core.tenancy import current_tenant


def configured_tenant_credentials() -> tuple[str, dict] | None:
    context = current_tenant.get()
    if context is None:
        return None
    credentials = settings.TENANT_AI_CREDENTIALS.get(context.tenant_public_id)
    if credentials is None:
        return None
    return context.tenant_public_id, credentials
