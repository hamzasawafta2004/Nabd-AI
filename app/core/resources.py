"""Lightweight resources owned by a single FastAPI application instance."""

from dataclasses import dataclass, field

from app.core.bounded_worker import BoundedWorker
from app.services.document_registry import DocumentRegistry


@dataclass
class AppResources:
    """Own an initially disabled app's independent registry and worker.

    This flag is not a readiness guarantee and does not initialize anything.
    Closing revokes registry access without canceling in-flight work. The
    registry stays closed for the remainder of this container's lifetime.
    """

    enabled: bool = False
    registry: DocumentRegistry[object] = field(default_factory=DocumentRegistry)
    worker: BoundedWorker = field(default_factory=BoundedWorker)

    def close(self) -> None:
        """Idempotently close owned resources without waiting for active work."""
        try:
            self.worker.close()
        except BaseException as worker_error:
            try:
                self.registry.close()
            except BaseException as registry_error:
                raise worker_error from registry_error
            raise
        else:
            self.registry.close()
