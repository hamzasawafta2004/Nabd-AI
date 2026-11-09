"""Exact in-memory cosine retrieval for existing 384-dimensional embeddings.

All vectors must come from the same embedding model and revision; dimensions
alone cannot establish compatibility. No document identifiers are invented.
Storage is O(n * 384); each search scores every chunk and sorts O(n log n).
This small index has no persistence, updates, thresholds, or deduplication.
"""

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from numbers import Real

from app.services.embeddings import EmbeddedChunk
from app.services.text_chunking import TextChunk


@dataclass(frozen=True)
class RetrievalResult:
    """An original source chunk and its cosine similarity, not a probability."""

    chunk: TextChunk
    score: float


def _unit_vector(vector: Sequence[float]) -> tuple[float, ...]:
    """Validate and snapshot a vector without overflowing its norm."""
    if (
        isinstance(vector, (str, bytes, bytearray))
        or not isinstance(vector, Sequence)
        or len(vector) != 384
    ):
        raise ValueError("Embedding must be a sequence of exactly 384 components.")
    values = []
    for component in vector:
        if isinstance(component, bool) or not isinstance(component, Real):
            raise ValueError("Embedding components must be finite real numbers.")
        try:
            value = float(component)
        except (OverflowError, ValueError):
            raise ValueError(
                "Embedding components must be finite real numbers."
            ) from None
        if not math.isfinite(value):
            raise ValueError("Embedding components must be finite real numbers.")
        values.append(value)
    scale = max(abs(value) for value in values)
    if scale == 0:
        raise ValueError("Embedding must have a nonzero norm.")
    scaled = tuple(value / scale for value in values)
    norm = math.hypot(*scaled)
    return tuple(value / norm for value in scaled)


def _validate_k(k: int) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be an integer greater than or equal to 1.")


class SemanticRetriever:
    """Snapshot an iterable of EmbeddedChunk objects in insertion order.

    Each vector is a sequence of 384 finite, float-representable real numbers
    with nonzero norm. Input normalization is not required. Invalid entries
    fail construction rather than being skipped. Original frozen TextChunk
    objects are retained; caller vectors and collections are never mutated.
    """

    def __init__(self, chunks: Iterable[EmbeddedChunk]) -> None:
        if not isinstance(chunks, Iterable):
            raise ValueError("Chunks must be an iterable of EmbeddedChunk objects.")
        entries = []
        for item in chunks:
            if not isinstance(item, EmbeddedChunk) or not isinstance(
                item.chunk, TextChunk
            ):
                raise ValueError(
                    "Each entry must contain an EmbeddedChunk and TextChunk."
                )
            entries.append((item.chunk, _unit_vector(item.embedding)))
        self._entries: tuple[tuple[TextChunk, tuple[float, ...]], ...] = tuple(entries)

    def retrieve(
        self, query_embedding: Sequence[float], *, k: int = 5
    ) -> list[RetrievalResult]:
        """Return at most k results; validate inputs even for an empty index."""
        _validate_k(k)
        query = _unit_vector(query_embedding)
        results = []
        for chunk, vector in self._entries:
            score = math.fsum(a * b for a, b in zip(query, vector, strict=True))
            # Clamp floating-point roundoff only, not semantic relevance.
            score = max(-1.0, min(1.0, score))
            results.append(RetrievalResult(chunk, score))
        # Python's stable sort retains insertion order for equal scores.
        results.sort(key=lambda result: result.score, reverse=True)
        return results[:k]

    def retrieve_text(
        self,
        query: str,
        *,
        encode_query: Callable[[str], Sequence[float]],
        k: int = 5,
    ) -> list[RetrievalResult]:
        """Accept EmbeddingService.embed_query or a fake; add no prefixes here.

        Empty indexes avoid calling the encoder. Encoder exceptions propagate
        under its existing contract; no input or exception is logged here.
        """
        _validate_k(k)
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a nonblank string.")
        if not callable(encode_query):
            raise ValueError("Query encoder must be callable.")
        if not self._entries:
            return []
        return self.retrieve(encode_query(query), k=k)
