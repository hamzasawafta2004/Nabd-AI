"""Session-scoped document deletion; ingestion is not enabled."""

import re
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, Security

from app.api.dependencies import get_resources
from app.api.sessions import session_header
from app.core.resources import AppResources
from app.schemas import ErrorResponse
from app.services.document_registry import RegistryClosedError, RegistryNotFoundError

router = APIRouter(prefix="/v1/documents", tags=["documents"])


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
