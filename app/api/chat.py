"""Chat API placeholder route."""

from fastapi import APIRouter, HTTPException

from app.schemas import ChatRequest, ErrorResponse

router = APIRouter()


@router.post(
    "/chat",
    status_code=503,
    responses={
        422: {
            "model": ErrorResponse,
            "description": "Invalid chat request",
        },
        503: {
            "model": ErrorResponse,
            "description": "Chat service is not available yet",
        },
    },
)
def chat(request: ChatRequest) -> None:
    """Report that chat generation is not available yet."""
    raise HTTPException(
        status_code=503,
        detail="Chat service is not available yet.",
    )
