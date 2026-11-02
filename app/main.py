"""Minimal Nabd AI application entry point."""

from fastapi import FastAPI

from app.api.echo import router as echo_router
from app.api.health import router as health_router


def get_app_name() -> str:
    """Return the application name."""
    return "Nabd AI"


app = FastAPI(title=get_app_name())
app.include_router(health_router)
app.include_router(echo_router)
