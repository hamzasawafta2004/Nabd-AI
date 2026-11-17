"""Offline embedding contracts for multilingual-e5-small."""

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Protocol

from app.services.text_chunking import TextChunk


@dataclass(frozen=True)
class EmbeddedChunk:
    """An original chunk paired with its validated embedding."""

    chunk: TextChunk
    embedding: tuple[float, ...]


class EmbeddingError(Exception):
    """A safe embedding operation or backend output error."""


class EmbeddingTokenLimitError(ValueError):
    """An embedding input exceeds the supported token limit."""


class EmbeddingBackend(Protocol):
    """CPU-oriented E5 adapter contract; no real adapter is provided here.

    Token counts include special tokens and must not truncate input.
    Encoding preserves batch order and returns L2-normalized vectors.
    Adapters signal expected operational failures with EmbeddingError,
    OSError, or RuntimeError; the service replaces their messages.
    """

    def count_tokens(self, text: str) -> int:
        """Count the complete prefixed input, including special tokens."""
        ...

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Encode complete inputs without truncation, in input order."""
        ...


class EmbeddingService:
    """Embed chunks and queries using an injected, lazily created backend.

    A factory is called once on first use and reused per instance. This
    synchronous service does not promise concurrent initialization safety.
    """

    def __init__(
        self,
        backend_factory: Callable[[], EmbeddingBackend],
        *,
        batch_size: int = 8,
    ) -> None:
        if not callable(backend_factory):
            raise ValueError("backend_factory must be callable.")
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer.")
        self._backend_factory = backend_factory
        self._backend: EmbeddingBackend | None = None
        self._batch_size = batch_size

    def _get_backend(self) -> EmbeddingBackend:
        if self._backend is None:
            try:
                self._backend = self._backend_factory()
            except (EmbeddingError, OSError, RuntimeError):
                raise EmbeddingError(
                    "Embedding backend initialization failed."
                ) from None
        return self._backend

    def _encode(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        backend = self._get_backend()
        for text in texts:
            try:
                count = backend.count_tokens(text)
            except (EmbeddingError, OSError, RuntimeError):
                raise EmbeddingError("Embedding token counting failed.") from None
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise EmbeddingError("Backend returned an invalid token count.")
            if count > 512:
                raise EmbeddingTokenLimitError(
                    "Embedding input exceeds the 512-token limit."
                )
        try:
            vectors = backend.encode(texts)
        except (EmbeddingError, OSError, RuntimeError):
            raise EmbeddingError("Embedding encoding failed.") from None
        if not isinstance(vectors, Sequence) or len(vectors) != len(texts):
            raise EmbeddingError("Backend returned an invalid vector count.")
        return [self._validate_vector(vector) for vector in vectors]

    @staticmethod
    def _validate_vector(vector: Sequence[float]) -> tuple[float, ...]:
        if not isinstance(vector, Sequence) or len(vector) != 384:
            raise EmbeddingError("Backend returned an invalid vector dimension.")
        values = []
        for component in vector:
            if isinstance(component, bool) or not isinstance(component, Real):
                raise EmbeddingError("Backend returned an invalid vector component.")
            try:
                value = float(component)
            except (OverflowError, ValueError):
                raise EmbeddingError(
                    "Backend returned an invalid vector component."
                ) from None
            if not math.isfinite(value):
                raise EmbeddingError("Backend returned an invalid vector component.")
            values.append(value)
        norm = math.hypot(*values)
        if not math.isclose(norm, 1.0, rel_tol=1e-5, abs_tol=1e-6):
            raise EmbeddingError("Backend returned a vector without unit L2 norm.")
        return tuple(values)

    def embed_chunks(self, chunks: Iterable[TextChunk]) -> list[EmbeddedChunk]:
        """Embed nonblank chunks in bounded batches, retaining their provenance.

        Token limits are checked for the entire batch before its encoding.
        An invalid later batch may follow completed earlier backend calls,
        but this method never returns a partial result on failure.
        """
        results: list[EmbeddedChunk] = []
        batch: list[TextChunk] = []
        for chunk in chunks:
            if not isinstance(chunk, TextChunk) or not isinstance(chunk.text, str):
                raise ValueError("Chunks must be TextChunk instances with string text.")
            if not chunk.text.strip():
                continue
            batch.append(chunk)
            if len(batch) == self._batch_size:
                results.extend(self._embed_batch(batch))
                batch = []
        if batch:
            results.extend(self._embed_batch(batch))
        return results

    def _embed_batch(self, chunks: Sequence[TextChunk]) -> list[EmbeddedChunk]:
        vectors = self._encode(["passage: " + chunk.text for chunk in chunks])
        return [
            EmbeddedChunk(chunk, vector)
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

    def embed_query(self, text: str) -> tuple[float, ...]:
        """Embed a nonblank query without rewriting its Unicode or whitespace."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Query must be a nonblank string.")
        return self._encode(["query: " + text])[0]
