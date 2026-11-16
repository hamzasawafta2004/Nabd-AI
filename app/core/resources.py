"""Lightweight resources owned by a single FastAPI application instance."""

from dataclasses import dataclass, field

from app.services.document_registry import DocumentRegistry


@dataclass
class AppResources:
    """Own an initially disabled app's independent document registry.

    This flag is not a readiness guarantee and does not initialize anything.
    Closing revokes registry access without canceling in-flight work. The
    registry stays closed for the remainder of this container's lifetime.
    """

    enabled: bool = False
    registry: DocumentRegistry[object] = field(default_factory=DocumentRegistry)

    def close(self) -> None:
        """Idempotently close owned resources without waiting for active work."""
        self.registry.close()
