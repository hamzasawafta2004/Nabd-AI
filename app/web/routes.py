"""Serve the local interface without adding API schema operations."""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

router = APIRouter(include_in_schema=False)
WEB_DIRECTORY = Path(__file__).resolve().parent


@router.get("/")
def index() -> FileResponse:
    return FileResponse(
    WEB_DIRECTORY / "index.html",
    headers={"Cache-Control": "no-store"},
)


@router.get("/assets/styles.css")
def styles() -> FileResponse:
    
    return FileResponse(WEB_DIRECTORY / "styles.css", media_type="text/css")


@router.get("/assets/app.js")
def javascript() -> FileResponse:
    return FileResponse(WEB_DIRECTORY / "app.js", media_type="text/javascript")
