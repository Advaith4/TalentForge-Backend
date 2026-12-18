"""Tafo, the in-app assistant, for every role."""
import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from src.api.dependencies import ai_rate_limit, get_current_user
from src.models import User
from src.services.tafo.service import TafoChatService, TafoUnavailable

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/tafo", tags=["tafo"])


class TafoChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


_service: TafoChatService | None = None


def get_tafo_service() -> TafoChatService:
    """One shared service, so the model list and which models recently failed are remembered between messages."""
    global _service
    if _service is None:
        _service = TafoChatService()
    return _service


@router.post("/chat", dependencies=[Depends(ai_rate_limit("chat"))])
def tafo_chat(
    body: TafoChatRequest,
    current_user: User = Depends(get_current_user),
    service: TafoChatService = Depends(get_tafo_service),
):
    """Answers one message. Records come only from what the user's role may see."""
    try:
        return service.reply(current_user, body.message)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except TafoUnavailable as exc:
        raise HTTPException(status_code=503,
                            detail="Tafo can't reach its AI service right now. Try again in a minute.") from exc
    except Exception as exc:
        logger.exception("Tafo chat failed user_id=%s", current_user.id)
        raise HTTPException(status_code=500, detail="Tafo ran into a problem. Try again in a moment.") from exc
