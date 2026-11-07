"""Minimal Nabd AI application entry point."""

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.chat import router as chat_router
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
app.include_router(chat_router)


@app.exception_handler(RequestValidationError)
async def handle_request_validation_error(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    if request.url.path == "/chat":
        return JSONResponse(
            status_code=422,
            content={"detail": "Invalid chat request."},
        )
    return await request_validation_exception_handler(request, exc)
