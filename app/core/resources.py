"""Lightweight resources owned by a single FastAPI application instance."""

from dataclasses import dataclass, field
from threading import Lock

from app.core.bounded_worker import BoundedWorker
from app.services.document_registry import DocumentRegistry


class EmbeddingConfigurationError(Exception):
    """Embedding service configuration or access is unavailable."""


class LLMConfigurationError(Exception):
    """The app's LLM service is unavailable or already configured."""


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
    _embedding_service: object | None = field(default=None, init=False, repr=False)
    _llm_service: object | None = field(default=None, init=False, repr=False)
    _embedding_lock: Lock = field(default_factory=Lock, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    def configure_embedding_service(self, service: object) -> None:
        """Inject once; callers must run inference through the owning worker."""
        with self._embedding_lock:
            if self._closed:
                raise EmbeddingConfigurationError("Embedding resources are closed.")
            if service is None:
                raise EmbeddingConfigurationError("Embedding service is required.")
            if self._embedding_service is not None:
                raise EmbeddingConfigurationError(
                  "Embedding service already configured."
                  )
            self._embedding_service = service

    def get_embedding_service(self) -> object:
        """Return the configured service; access alone does not enforce admission."""
        with self._embedding_lock:
            if self._closed:
                raise EmbeddingConfigurationError("Embedding resources are closed.")
            if self._embedding_service is None:
                raise EmbeddingConfigurationError(
                   "Embedding service is not configured."
                       )
            return self._embedding_service

    def configure_llm_service(self, service: object) -> None:
        """Inject once; all inference must use the owning worker."""
        with self._embedding_lock:
            if self._closed:
                raise LLMConfigurationError("LLM resources are closed.")
            if service is None:
                raise LLMConfigurationError("LLM service is required.")
            if self._llm_service is not None:
                raise LLMConfigurationError("LLM service already configured.")
            self._llm_service = service

    def get_llm_service(self) -> object:
        """Return a configured service without implying backend readiness."""
        with self._embedding_lock:
            if self._closed or self._llm_service is None:
                raise LLMConfigurationError("LLM service is unavailable.")
            return self._llm_service

    def close(self) -> None:
        """Idempotently close owned resources without waiting for active work."""
        with self._embedding_lock:
            self._closed = True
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
