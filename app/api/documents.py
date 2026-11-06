"""Document upload metadata API route."""

import codecs
import unicodedata

from fastapi import APIRouter, HTTPException, UploadFile

from app.schemas import DocumentUploadResponse, ErrorResponse

router = APIRouter()

MAX_FILE_SIZE = 10 * 1024 * 1024
CHUNK_SIZE = 64 * 1024
PDF_SIGNATURE = b"%PDF-"


def _safe_basename(filename: str | None) -> str:
    if not filename:
        raise HTTPException(status_code=400, detail="A usable filename is required")

    basename = filename.replace("\\", "/").rsplit("/", maxsplit=1)[-1]
    sanitized = "".join(
        character
        for character in basename
        if unicodedata.category(character) != "Cc"
    ).strip()
    if not sanitized or sanitized in {".", ".."}:
        raise HTTPException(status_code=400, detail="A usable filename is required")
    return sanitized


@router.post(
    "/documents",
    response_model=DocumentUploadResponse,
    responses={
        400: {
            "model": ErrorResponse,
            "description": "Invalid or empty upload",
        },
        413: {
            "model": ErrorResponse,
            "description": "File exceeds 10 MiB",
        },
        415: {
            "model": ErrorResponse,
            "description": "Unsupported file type or invalid file content",
        },
    },
)
async def upload_document(file: UploadFile) -> DocumentUploadResponse:
    """Validate one PDF or UTF-8 text upload and return metadata only."""
    try:
        filename = _safe_basename(file.filename)
        extension = filename.rsplit(".", maxsplit=1)[-1].casefold()
        if "." not in filename or extension not in {"pdf", "txt"}:
            raise HTTPException(
                status_code=415,
                detail="Only PDF and TXT files are supported",
            )

        is_pdf = extension == "pdf"
        decoder = (
            codecs.getincrementaldecoder("utf-8")("strict")
            if not is_pdf
            else None
        )
        size = 0
        first_chunk = True

        while chunk := await file.read(CHUNK_SIZE):
            size += len(chunk)
            if size > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail="File exceeds the 10 MiB limit",
                )

            if first_chunk:
                first_chunk = False
                if is_pdf and not chunk.startswith(PDF_SIGNATURE):
                    raise HTTPException(
                        status_code=415,
                        detail="File content does not match its extension",
                    )

            if decoder is not None:
                if b"\x00" in chunk:
                    raise HTTPException(
                        status_code=415,
                        detail="TXT files must not contain NUL bytes",
                    )
                try:
                    decoder.decode(chunk, final=False)
                except UnicodeDecodeError as exc:
                    raise HTTPException(
                        status_code=415,
                        detail="TXT files must be valid UTF-8",
                    ) from exc

        if size == 0:
            raise HTTPException(status_code=400, detail="Empty files are not accepted")

        if decoder is not None:
            try:
                decoder.decode(b"", final=True)
            except UnicodeDecodeError as exc:
                raise HTTPException(
                    status_code=415,
                    detail="TXT files must be valid UTF-8",
                ) from exc

        content_type = "application/pdf" if is_pdf else "text/plain"
        return DocumentUploadResponse(filename=filename, type=content_type, size=size)
    finally:
        await file.close()
