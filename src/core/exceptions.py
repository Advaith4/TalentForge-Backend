"""
src/core/exceptions.py
Global HTTP exception handlers for structured JSON error responses.
"""
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "error": exc.detail},
        headers=exc.headers,
    )


# Plain-language messages for Pydantic's built-in checks. Our own rules (src/shared/validation.py) already raise
# readable messages; those arrive as "Value error, <message>".
def _readable(error: dict) -> str:
    kind = error.get("type", "")
    ctx = error.get("ctx") or {}
    msg = str(error.get("msg", ""))
    if kind == "value_error":
        return msg.removeprefix("Value error, ")
    if kind == "missing":
        return "This field is required."
    if kind in ("string_too_long", "too_long"):
        return f"Use at most {ctx.get('max_length')} characters."
    if kind in ("string_too_short", "too_short"):
        return "This field is required." if ctx.get("min_length") == 1 else f"Use at least {ctx.get('min_length')} characters."
    if kind == "literal_error":
        return "Choose one of the options."
    if kind.startswith("date") or kind.startswith("datetime"):
        return "Enter a valid date."
    if kind in ("float_parsing", "int_parsing", "float_type", "int_type", "int_from_float"):
        return "Enter a number."
    if kind in ("greater_than_equal", "greater_than"):
        limit = ctx.get("ge", ctx.get("gt"))
        return f"Enter a number {'of at least' if kind == 'greater_than_equal' else 'above'} {limit}."
    if kind in ("less_than_equal", "less_than"):
        limit = ctx.get("le", ctx.get("lt"))
        return f"Enter a number {'no more than' if kind == 'less_than_equal' else 'below'} {limit}."
    if kind == "string_pattern_mismatch":
        return "This value isn't in the expected format."
    return msg


def _field_name(loc: tuple) -> str | None:
    """`("body", "phone")` -> "phone"; `("body", "items", 0, "title")` -> "items.0.title". Query and path errors
    keep their location name, so a form can still show them."""
    parts = [str(part) for part in loc]
    if parts and parts[0] in ("body", "query", "path", "form"):
        parts = parts[1:]
    return ".".join(parts) or None


async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    details = [f"{'.'.join(str(l) for l in e['loc'])}: {e['msg']}" for e in errors]
    fields: dict[str, str] = {}
    for error in errors:
        name = _field_name(tuple(error.get("loc", ())))
        if name and name not in fields:
            fields[name] = _readable(error)
    count = len(fields)
    message = (
        "Check the highlighted field." if count == 1
        else f"Check the {count} highlighted fields." if count
        else "Validation failed"
    )
    return JSONResponse(
        status_code=422,
        content={"success": False, "error": message, "fields": fields, "details": details},
    )
