"""Atomic monthly token reservations for tenant-routed completions."""

from dataclasses import dataclass
from datetime import date, datetime, timezone
import json

import litellm
from fastapi import HTTPException
from sqlalchemy import text

from src.config import settings
from src.core.tenancy import current_tenant


@dataclass(frozen=True)
class TokenReservation:
    tenant_id: int
    month: date
    tokens: int


def reserve_completion(call: dict, positional_args: tuple) -> TokenReservation | None:
    context = current_tenant.get()
    if context is None:
        if settings.TENANT_ISOLATION_MODE == "enforced":
            raise PermissionError("Tenant context is required for AI completions")
        return None
    limit = context.monthly_token_limit
    if limit is None:
        limit = settings.TENANT_AI_MONTHLY_TOKEN_LIMIT
    if type(limit) is not int or limit < 0:
        raise RuntimeError("Invalid tenant monthly AI token limit")
    if limit == 0:
        return None
    if call.get("stream"):
        raise HTTPException(status_code=409, detail="Streaming AI is unavailable with a monthly token budget")

    token_field = "max_completion_tokens" if "max_completion_tokens" in call else "max_tokens"
    requested = max(1, int(call.get(token_field) or 2048))
    choices = max(1, int(call.get("n") or 1))
    messages = call.get("messages") or (positional_args[0] if positional_args else [])
    try:
        prompt = litellm.token_counter(model=call["model"], messages=messages, tools=call.get("tools"))
    except (ValueError, TypeError, NotImplementedError):
        prompt = len(json.dumps([messages, call.get("tools")]).encode("utf-8"))
    output = min(requested, (limit - prompt) // choices)
    if output < 1:
        raise HTTPException(status_code=429, detail="Tenant monthly AI token budget exceeded")
    call[token_field] = output
    tokens = prompt + output * choices

    from src.database.connection import tenant_session

    with tenant_session(context) as session:
        connection = session.connection()
        month = datetime.now(timezone.utc).date().replace(day=1)
        accepted = connection.execute(text("""
            INSERT INTO public.tenant_ai_usage (tenant_id, month, used_tokens)
            VALUES (:tenant, :month, :tokens)
            ON CONFLICT (tenant_id, month) DO UPDATE
            SET used_tokens = tenant_ai_usage.used_tokens + EXCLUDED.used_tokens
            WHERE tenant_ai_usage.used_tokens <= :limit - EXCLUDED.used_tokens
            RETURNING used_tokens
        """), {"tenant": context.tenant_id, "month": month, "tokens": tokens, "limit": limit}).scalar_one_or_none()
        if accepted is None:
            raise HTTPException(status_code=429, detail="Tenant monthly AI token budget exceeded")
        session.commit()
        return TokenReservation(context.tenant_id, month, tokens)


def settle_completion(reservation: TokenReservation | None, response) -> None:
    if reservation is None:
        return
    actual = getattr(getattr(response, "usage", None), "total_tokens", None)
    if type(actual) is not int or actual < 1 or actual == reservation.tokens:
        return
    _adjust_reservation(reservation, actual - reservation.tokens)


def refund_completion(reservation: TokenReservation | None) -> None:
    """Release the reservation for an attempt rejected before completion."""
    if reservation is not None:
        _adjust_reservation(reservation, -reservation.tokens)


def _adjust_reservation(reservation: TokenReservation, delta: int) -> None:
    from src.database.connection import tenant_session

    with tenant_session() as session:
        session.connection().execute(text("""
            UPDATE public.tenant_ai_usage
            SET used_tokens = used_tokens + :delta
            WHERE tenant_id = :tenant AND month = :month
        """), {"delta": delta, "tenant": reservation.tenant_id, "month": reservation.month})
        session.commit()
