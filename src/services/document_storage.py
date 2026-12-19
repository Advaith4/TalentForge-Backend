"""Resolve filesystem-backed records after database authorization."""

from pathlib import Path

from src.config import settings
from src.core.tenancy import current_tenant
from src.models import CandidateDocument, EmployeeDocument
from src.shared.file_validation import MAX_DOCUMENT_BYTES


def legacy_document_path(document: CandidateDocument | EmployeeDocument) -> Path | None:
    if not document.stored_path:
        return None
    try:
        root = Path(settings.DOCUMENT_STORAGE_ROOT).resolve()
        if settings.TENANT_ISOLATION_MODE == "enforced":
            if isinstance(document, CandidateDocument):
                root = root / "users" / str(document.user_id)
            else:
                context = current_tenant.get()
                if context is None or document.tenant_id != context.tenant_id:
                    return None
                root = root / "tenants" / context.tenant_public_id
                if root.name != context.tenant_public_id or root.name in {".", ".."}:
                    return None
        target = Path(document.stored_path).resolve(strict=True)
        if target.is_relative_to(root) and target.is_file():
            return target
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def document_bytes(document: CandidateDocument) -> bytes:
    if document.file_data:
        return document.file_data
    path = legacy_document_path(document)
    if path is None:
        return b""
    try:
        with path.open("rb") as file:
            data = file.read(MAX_DOCUMENT_BYTES + 1)
        return data if len(data) <= MAX_DOCUMENT_BYTES else b""
    except OSError:
        return b""
