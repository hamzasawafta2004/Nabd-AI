"""Explicit configuration of a local E5 service; no startup model loading."""

from pathlib import Path

from app.core.resources import AppResources, EmbeddingConfigurationError


def configure_local_e5(resources: AppResources, model_directory: str | Path) -> None:
    """Validate a local workspace directory and publish one lazy service.

    E5Backend validates the path without reading weights. Its model stays lazy,
    CPU-only and local-only. Configuration does not verify model readiness.
    """
    from app.services.e5_backend import E5Backend
    from app.services.embeddings import EmbeddingService

    try:
        backend = E5Backend(model_directory)
    except (OSError, RuntimeError, ValueError):
        raise EmbeddingConfigurationError(
            "Invalid local embedding configuration."
        ) from None
    service = EmbeddingService(lambda: backend)
    resources.configure_embedding_service(service)
