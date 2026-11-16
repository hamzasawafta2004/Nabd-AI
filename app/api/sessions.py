"""Versioned session capabilities, without account authentication."""

import re
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, Security
from fastapi.security import APIKeyHeader

from app.api.dependencies import get_resources
from app.core.resources import AppResources
from app.schemas import ErrorResponse, SessionCreateResponse
from app.services.document_registry import (
    RegistryCapacityError,
    RegistryClosedError,
    RegistryNotFoundError,
)

router = APIRouter(prefix="/v1/sessions", tags=["sessions"])
session_header = APIKeyHeader(
    name="X-Nabd-Session",
    scheme_name="NabdSessionCapability",
    description="Bearer session capability; this is not account authentication.",
    auto_error=False,
)


@router.post(
    "", status_code=201, response_model=SessionCreateResponse,
    responses={503: {"model": ErrorResponse, "description": "Session unavailable"}},
)
def create_session(
    response: Response, resources: Annotated[AppResources, Depends(get_resources)]
) -> SessionCreateResponse:
    """Create an in-memory session and return its bearer capability once."""
    response.headers["Cache-Control"] = "no-store"
    try:
        token = resources.registry.create_session()
    except (RegistryCapacityError, RegistryClosedError):
        raise HTTPException(status_code=503, detail="Session unavailable.") from None
    return SessionCreateResponse(session_token=token)


@router.delete(
    "/current", status_code=204,
    responses={
        404: {"model": ErrorResponse, "description": "Session not found"},
        503: {"model": ErrorResponse, "description": "Session unavailable"},
    },
)
def delete_session(
    request: Request,
    resources: Annotated[AppResources, Depends(get_resources)],
    token: Annotated[str | None, Security(session_header)],
) -> Response:
    """Revoke a session capability; no authenticated identity is implied."""
    if (len(request.headers.getlist("X-Nabd-Session")) != 1
            or token is None or re.fullmatch(r"[A-Za-z0-9_-]{43}", token) is None):
        raise HTTPException(status_code=404, detail="Session not found.")
    try:
        resources.registry.delete_session(token)
    except RegistryNotFoundError:
        raise HTTPException(status_code=404, detail="Session not found.") from None
    except (RegistryCapacityError, RegistryClosedError):
        raise HTTPException(status_code=503, detail="Session unavailable.") from None
    return Response(status_code=204)
