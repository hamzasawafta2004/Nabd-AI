"""Application resource lookup without service construction or I/O."""

from fastapi import HTTPException, Request

from app.core.resources import AppResources


def get_resources(request: Request) -> AppResources:
    """Return only the current application's container, even when disabled."""
    resources = getattr(request.app.state, "resources", None)
    if not isinstance(resources, AppResources):
        raise HTTPException(
            status_code=503,
            detail="Application resources are unavailable.",
        )
    return resources
