"""Minimal Nabd AI application entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.chat import router as chat_router
from app.api.document_management import router as document_management_router
from app.api.documents import router as documents_router
from app.api.echo import router as echo_router
from app.api.grounded_chat import router as grounded_chat_router
from app.api.health import router as health_router
from app.api.sessions import router as sessions_router
from app.core.config import Settings
from app.core.resources import AppResources
from app.core.upload_ingress import BoundedUploadIngress
from app.web.routes import router as web_router


def get_app_name() -> str:
    """Return the configured application name."""
    return Settings().app_name


def create_app() -> FastAPI:
    """Create an independent app; a completed lifespan never reopens resources."""
    resources = AppResources()

    @asynccontextmanager
    async def lifespan(_application: FastAPI):
        try:
            yield
        finally:
            resources.close()

    application = FastAPI(title=get_app_name(), lifespan=lifespan)
    application.add_middleware(BoundedUploadIngress)
    application.state.resources = resources
    application.include_router(health_router)
    application.include_router(echo_router)
    application.include_router(documents_router)
    application.include_router(chat_router)
    application.include_router(sessions_router)
    application.include_router(document_management_router)
    application.include_router(grounded_chat_router)
    application.include_router(web_router)

    @application.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        if request.url.path in ("/chat", "/v1/chat"):
            return JSONResponse(
                status_code=422,
                content={"detail": "Invalid chat request."},
                headers=(
                    {"Cache-Control": "no-store"}
                    if request.url.path == "/v1/chat" else None
                ),
            )
        return await request_validation_exception_handler(request, exc)

    return application


app = create_app()
