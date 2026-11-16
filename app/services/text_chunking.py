"""Deterministic character-based chunking of extracted document pages."""

from collections.abc import Iterable
from dataclasses import dataclass

from app.services.document_extraction import (
    DocumentLimitError,
    ExtractedPage,
    _validate_limit,
)


@dataclass(frozen=True)
class TextChunk:
    """An exact page slice with inclusive start and exclusive end offsets."""

    page_number: int | None
    start_char: int
    end_char: int
    text: str


def chunk_pages(
    pages: Iterable[ExtractedPage],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    max_chunks: int | None = None,
) -> list[TextChunk]:
    """Chunk pages using Unicode code-point offsets, preserving original text."""
    _validate_limit("max_chunks", max_chunks)
    if (
        not isinstance(chunk_size, int)
        or isinstance(chunk_size, bool)
        or chunk_size <= 0
    ):
        raise ValueError("chunk_size must be a positive integer, excluding bool.")
    if not isinstance(chunk_overlap, int) or isinstance(chunk_overlap, bool):
        raise ValueError("chunk_overlap must be an integer, excluding bool.")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")

    chunks: list[TextChunk] = []
    step = chunk_size - chunk_overlap

    for page in pages:
        text = page.text
        if not text.strip():
            continue

        start = 0
        while True:
            if max_chunks is not None and len(chunks) >= max_chunks:
                raise DocumentLimitError("Document chunk limit exceeded.")
            end = min(start + chunk_size, len(text))
            chunks.append(
                TextChunk(
                    page_number=page.page_number,
                    start_char=start,
                    end_char=end,
                    text=text[start:end],
                )
            )
            if end == len(text):
                break
            start += step

    return chunks
