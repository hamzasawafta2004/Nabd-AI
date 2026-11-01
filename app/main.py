"""Minimal Nabd AI application entry point."""

from fastapi import FastAPI


def get_app_name() -> str:
    """Return the application name."""
    return "Nabd AI"


app = FastAPI(title=get_app_name())


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return the service health status."""
    return {"status": "ok"}
