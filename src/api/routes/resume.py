from typing import Any

from fastapi import APIRouter, Depends, File, UploadFile
from sqlmodel import Session, select

from src.api.dependencies import require_roles
from src.database.connection import get_session
from src.models import Resume, User
from src.resume_lab import dumps_json, parse_resume
from src.services.resume_upload import extract_resume_text
from src.shared.time import utc_now_naive
from utils.resume_parser import extract_text_from_pdf

router = APIRouter(prefix="/api/resume", tags=["resume"])

@router.post("/upload")
async def upload_resume(
    file: UploadFile = File(...),
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("candidate")),
):
    resume_text = await extract_resume_text(file, extract_text_from_pdf)
    parsed = parse_resume(resume_text)
    resume = session.exec(select(Resume).where(Resume.user_id == current_user.id)).first()
    now = utc_now_naive()

    if resume:
        resume.raw_text = resume_text
        resume.original_text = resume_text
        resume.current_text = resume_text
        resume.parsed_resume = dumps_json(parsed)
        resume.last_analysis = None
        resume.applied_fixes = "[]"
        resume.updated_at = now
    else:
        resume = Resume(
            user_id=current_user.id,
            raw_text=resume_text,
            original_text=resume_text,
            current_text=resume_text,
            parsed_resume=dumps_json(parsed),
            applied_fixes="[]",
            created_at=now,
            updated_at=now,
        )
        session.add(resume)

    session.commit()
    session.refresh(resume)
    return {"success": True, "message": "Resume uploaded.", "resume": _resume_payload(resume, parsed)}


@router.get("/me")
def get_my_resume(
    session: Session = Depends(get_session),
    current_user: User = Depends(require_roles("candidate")),
):
    resume = session.exec(select(Resume).where(Resume.user_id == current_user.id)).first()
    if not resume:
        return {"success": True, "has_resume": False}
    parsed = parse_resume(resume.current_text or resume.raw_text)
    return {"success": True, "has_resume": True, "resume": _resume_payload(resume, parsed)}


def _resume_payload(resume: Resume, parsed: dict[str, Any]) -> dict[str, Any]:
    text = resume.current_text or resume.raw_text
    return {
        "id": resume.id,
        "word_count": len(text.split()),
        "parsed_resume": parsed,
        "updated_at": resume.updated_at.isoformat() if resume.updated_at else None,
    }
