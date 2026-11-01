"""Minimal Nabd AI application entry point."""

from fastapi import FastAPI
from pydantic import BaseModel, Field


def get_app_name() -> str:
    """Return the application name."""
    return "Nabd AI"


class EchoRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)


class EchoResponse(BaseModel):
    reply: str


app = FastAPI(title=get_app_name())


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return the service health status."""
    return {"status": "ok"}


@app.post("/echo", response_model=EchoResponse)
def echo(request: EchoRequest) -> EchoResponse:
    """Return the submitted message with a short prefix."""
    return EchoResponse(reply=f"You said: {request.message}")
