import os
import uuid
from collections.abc import Callable

from fastapi import HTTPException, UploadFile

from src.shared.file_validation import (
    MAX_DOCUMENT_BYTES,
    safe_filename,
    validate_document,
)


async def extract_resume_text(file: UploadFile, extract_text: Callable[[str], str | None]) -> str:
    os.makedirs("data", exist_ok=True)
    temp_path = f"data/resume_{uuid.uuid4().hex}.pdf"

    try:
        content = await file.read(MAX_DOCUMENT_BYTES + 1)
        validate_document(content, safe_filename(file.filename), pdf_only=True)
        with open(temp_path, "wb") as buffer:
            buffer.write(content)

        resume_text = extract_text(temp_path)
        if not resume_text or len(resume_text.strip()) < 50:
            raise HTTPException(status_code=400, detail="Could not extract text from PDF. Is it a scanned image?")
        return resume_text
    finally:
        await file.close()
        if os.path.exists(temp_path):
            os.remove(temp_path)
