from io import BytesIO
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

from fastapi import HTTPException

DOCUMENT_FORMATS = {
    ".pdf": ("application/pdf", b"%PDF-"),
    ".png": ("image/png", b"\x89PNG\r\n\x1a\n"),
    ".jpg": ("image/jpeg", b"\xff\xd8\xff"),
    ".jpeg": ("image/jpeg", b"\xff\xd8\xff"),
    ".doc": ("application/msword", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"),
    ".docx": (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        b"PK\x03\x04",
    ),
}
MAX_DOCUMENT_BYTES = 5 * 1024 * 1024


def safe_filename(filename: str | None) -> str:
    basename = PurePosixPath((filename or "").replace("\\", "/")).name
    return "".join(char for char in basename if char.isprintable())[:255] or "document"


def validate_document(content: bytes, filename: str, *, pdf_only: bool = False) -> str:
    if len(content) > MAX_DOCUMENT_BYTES:
        raise HTTPException(status_code=413, detail="This file is larger than 5 MB. Upload a smaller file.")

    suffix = PurePosixPath(filename).suffix.lower()
    if (pdf_only and suffix != ".pdf") or suffix not in DOCUMENT_FORMATS:
        raise HTTPException(status_code=415, detail="Upload a PDF, Word document (DOC or DOCX), JPG or PNG." if not pdf_only else "Upload a PDF file.")

    mime_type, signature = DOCUMENT_FORMATS[suffix]
    if not content.startswith(signature) or (suffix == ".docx" and not is_word_archive(content)):
        raise HTTPException(status_code=415, detail="This file is damaged or isn't really the type its name says. Save it again and upload the new copy.")
    return mime_type


def is_word_archive(content: bytes) -> bool:
    try:
        with ZipFile(BytesIO(content)) as archive:
            return {"[Content_Types].xml", "word/document.xml"}.issubset(archive.namelist())
    except BadZipFile:
        return False
