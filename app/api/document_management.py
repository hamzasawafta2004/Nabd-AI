"""Session-scoped document ingestion and deletion."""

import re
from io import BytesIO
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, Security
from starlette.requests import ClientDisconnect

from app.api.dependencies import get_resources
from app.api.sessions import session_header
from app.core.async_dispatch import dispatch
from app.core.bounded_worker import WorkerBusyError, WorkerClosedError
from app.core.resources import AppResources, EmbeddingConfigurationError
from app.schemas import DocumentCreateResponse, ErrorResponse
from app.services.document_registry import (
    RegistryCapacityError,
    RegistryClosedError,
    RegistryDocumentLimitError,
    RegistryEmbeddingUnavailableError,
    RegistryInvalidDocumentError,
    RegistryNotFoundError,
    RegistryPreparationError,
)

router = APIRouter(prefix="/v1/documents", tags=["documents"])
MAX_INPUT_BYTES = 10 * 1024 * 1024
MAX_EXTRACTED_CHARS = 200_000
MAX_CHUNKS = 256
MAX_PDF_PAGES = 50


def _fail(status: int, detail: str) -> HTTPException:
    return HTTPException(status_code=status, detail=detail,
                         headers={"Cache-Control": "no-store"})


def _prepare_txt(resources: AppResources, token: str, content: bytes) -> str:
    return _prepare_document(resources, token, content, document_type="txt")


def _prepare_pdf(resources: AppResources, token: str, content: bytes) -> str:
    return _prepare_document(resources, token, content, document_type="pdf")


def _prepare_document(
    resources: AppResources, token: str, content: bytes, *, document_type: str
) -> str:
    # Inference modules are imported only inside an admitted worker operation.
    from app.services.document_extraction import (
        DocumentExtractionError,
        DocumentLimitError,
    )
    from app.services.embeddings import EmbeddingTokenLimitError
    from app.services.retrieval_pipeline import RetrievalPipeline

    def prepare():
        try:
            service = resources.get_embedding_service()
        except EmbeddingConfigurationError:
            raise RegistryEmbeddingUnavailableError() from None
        pipeline = RetrievalPipeline(service)
        try:
            if document_type == "pdf":
                with BytesIO(content) as source:
                    pipeline.prepare(
                        source, document_type="pdf", max_input_bytes=MAX_INPUT_BYTES,
                        max_pdf_pages=MAX_PDF_PAGES,
                        max_extracted_chars=MAX_EXTRACTED_CHARS, max_chunks=MAX_CHUNKS,
                    )
            else:
                pipeline.prepare(
                    content, document_type="txt", max_input_bytes=MAX_INPUT_BYTES,
                    max_extracted_chars=MAX_EXTRACTED_CHARS, max_chunks=MAX_CHUNKS,
                )
        except (DocumentLimitError, EmbeddingTokenLimitError):
            raise RegistryDocumentLimitError() from None
        except DocumentExtractionError:
            raise RegistryInvalidDocumentError() from None
        return pipeline

    return resources.registry.prepare_document(token, prepare)


@router.post(
    "", status_code=201, response_model=DocumentCreateResponse,
    responses={code: {"model": ErrorResponse, "description": description} for code,
               description in [(400, "Invalid document"), (404, "Session not found"),
                               (413, "Document limit exceeded"),
                               (415, "Unsupported media type"),
                               (503, "Service unavailable"),
                               (500, "Document preparation failed")]},
    openapi_extra={"requestBody": {"required": True, "content": {
        "text/plain": {"schema": {"type": "string"}}
    }}},
)
async def create_document(
    request: Request,
    response: Response,
    resources: Annotated[AppResources, Depends(get_resources)],
    token: Annotated[str | None, Security(session_header)],
) -> DocumentCreateResponse:
    """Prepare bounded raw UTF-8 TXT without retaining request-owned objects."""
    if (len(request.headers.getlist("X-Nabd-Session")) != 1 or token is None
            or re.fullmatch(r"[A-Za-z0-9_-]{43}", token) is None):
        raise _fail(404, "Session not found.")
    try:
        resources.registry.validate_session(token)
        resources.get_embedding_service()
    except RegistryNotFoundError:
        raise _fail(404, "Session not found.") from None
    except (RegistryClosedError, EmbeddingConfigurationError):
        raise _fail(503, "Document service unavailable.") from None
    content_types = request.headers.getlist("content-type")
    if (len(content_types) != 1 or re.fullmatch(
        r'\s*text/plain\s*(?:;\s*charset\s*=\s*(?:utf-8|"utf-8")\s*)?',
        content_types[0], re.IGNORECASE,
    ) is None):
        raise _fail(415, "Unsupported media type.")
    data = bytearray()
    try:
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_INPUT_BYTES:
                raise _fail(413, "Document limit exceeded.")
            data.extend(chunk)
    except ClientDisconnect:
        raise _fail(400, "Invalid document.") from None
    content = bytes(data)
    del data
    try:
        text = content.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise _fail(400, "Invalid document.") from None
    if "\x00" in text or not text.strip():
        raise _fail(400, "Invalid document.")
    if len(text) > MAX_EXTRACTED_CHARS:
        raise _fail(413, "Document limit exceeded.")
    del text
    try:
        document_id = await dispatch(
            resources.worker, _prepare_txt, resources, token, content
        )
    except RegistryNotFoundError:
        raise _fail(404, "Session not found.") from None
    except RegistryInvalidDocumentError:
        raise _fail(400, "Invalid document.") from None
    except RegistryDocumentLimitError:
        raise _fail(413, "Document limit exceeded.") from None
    except (
        RegistryCapacityError, RegistryClosedError, RegistryEmbeddingUnavailableError,
        WorkerBusyError, WorkerClosedError,
    ):
        raise _fail(503, "Document service unavailable.") from None
    except RegistryPreparationError:
        raise _fail(500, "Document preparation failed.") from None
    response.headers["Cache-Control"] = "no-store"
    return DocumentCreateResponse(document_id=document_id)


@router.post(
    "/pdf", status_code=201, response_model=DocumentCreateResponse,
    responses={code: {"model": ErrorResponse, "description": description} for code,
               description in [(400, "Invalid document"), (404, "Session not found"),
                               (413, "Document limit exceeded"),
                               (415, "Unsupported media type"),
                               (503, "Service unavailable"),
                               (500, "Document preparation failed")]},
    openapi_extra={"requestBody": {"required": True, "content": {
        "application/pdf": {"schema": {"type": "string", "format": "binary"}}
    }}},
)
async def create_pdf_document(
    request: Request,
    response: Response,
    resources: Annotated[AppResources, Depends(get_resources)],
    token: Annotated[str | None, Security(session_header)],
) -> DocumentCreateResponse:
    """Prepare a bounded, text-based PDF in the app-owned worker."""
    if (len(request.headers.getlist("X-Nabd-Session")) != 1 or token is None
            or re.fullmatch(r"[A-Za-z0-9_-]{43}", token) is None):
        raise _fail(404, "Session not found.")
    try:
        resources.registry.validate_session(token)
        resources.get_embedding_service()
    except RegistryNotFoundError:
        raise _fail(404, "Session not found.") from None
    except (RegistryClosedError, EmbeddingConfigurationError):
        raise _fail(503, "Document service unavailable.") from None
    content_types = request.headers.getlist("content-type")
    if (len(content_types) != 1
            or content_types[0].strip().lower() != "application/pdf"):
        raise _fail(415, "Unsupported media type.")
    data = bytearray()
    try:
        async for chunk in request.stream():
            if len(data) + len(chunk) > MAX_INPUT_BYTES:
                raise _fail(413, "Document limit exceeded.")
            data.extend(chunk)
    except ClientDisconnect:
        raise _fail(400, "Invalid document.") from None
    content = bytes(data)
    del data
    if not content.startswith(b"%PDF-"):
        raise _fail(400, "Invalid document.")
    try:
        document_id = await dispatch(
            resources.worker, _prepare_pdf, resources, token, content
        )
    except RegistryNotFoundError:
        raise _fail(404, "Session not found.") from None
    except RegistryInvalidDocumentError:
        raise _fail(400, "Invalid document.") from None
    except RegistryDocumentLimitError:
        raise _fail(413, "Document limit exceeded.") from None
    except (
        RegistryCapacityError, RegistryClosedError, RegistryEmbeddingUnavailableError,
        WorkerBusyError, WorkerClosedError,
    ):
        raise _fail(503, "Document service unavailable.") from None
    except RegistryPreparationError:
        raise _fail(500, "Document preparation failed.") from None
    response.headers["Cache-Control"] = "no-store"
    return DocumentCreateResponse(document_id=document_id)


@router.delete(
    "/{document_id}", status_code=204,
    responses={
        404: {"model": ErrorResponse, "description": "Document not found"},
        503: {"model": ErrorResponse, "description": "Document service unavailable"},
    },
)
def delete_document(
    document_id: str,
    request: Request,
    resources: Annotated[AppResources, Depends(get_resources)],
    token: Annotated[str | None, Security(session_header)],
) -> Response:
    """Delete a document only within its owning session."""
    if (len(request.headers.getlist("X-Nabd-Session")) != 1
            or token is None or re.fullmatch(r"[A-Za-z0-9_-]{43}", token) is None
            or re.fullmatch(r"[A-Za-z0-9_-]{43}", document_id) is None):
        raise HTTPException(status_code=404, detail="Document not found.")
    try:
        resources.registry.delete_document(token, document_id)
    except RegistryNotFoundError:
        raise HTTPException(status_code=404, detail="Document not found.") from None
    except RegistryClosedError:
        raise HTTPException(
            status_code=503, detail="Document service unavailable."
        ) from None
    return Response(status_code=204, headers={"Cache-Control": "no-store"})
