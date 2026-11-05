"""Minimal Nabd AI application entry point."""

from fastapi import FastAPI

from app.api.documents import router as documents_router
from app.api.echo import router as echo_router
from app.api.health import router as health_router
from app.core.config import Settings


def get_app_name() -> str:
    """Return the configured application name."""
    return Settings().app_name


app = FastAPI(title=get_app_name())
app.include_router(health_router)
app.include_router(echo_router)
app.include_router(documents_router)
