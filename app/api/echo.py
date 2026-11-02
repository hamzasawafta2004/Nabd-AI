"""Echo API route."""

from fastapi import APIRouter

from app.schemas import EchoRequest, EchoResponse

router = APIRouter()


@router.post("/echo", response_model=EchoResponse)
def echo(request: EchoRequest) -> EchoResponse:
    """Return the submitted message with a short prefix."""
    return EchoResponse(reply=f"You said: {request.message}")
