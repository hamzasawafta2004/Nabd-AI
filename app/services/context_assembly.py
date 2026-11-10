"""Assemble ranked, untrusted passages with length-based provenance framing.

Each frame consists of fixed-format header lines, a blank line, exactly the
declared number of Python characters of document text, then one newline. A
consumer must count that length rather than interpret markers inside the text.
Document content is untrusted, and framing alone cannot make an LLM obey that
distinction. Page and character offsets are chunk metadata, not verified
external citations. Character budgets are not model token limits.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real

from app.services.semantic_retrieval import RetrievalResult
from app.services.text_chunking import TextChunk


@dataclass(frozen=True)
class ContextAssembly:
    """Formatted frames and counts of included and omitted input results."""

    context: str
    included_count: int
    omitted_count: int
    used_chars: int


def _frame(result: RetrievalResult, rank: int) -> str:
    if not isinstance(result, RetrievalResult) or not isinstance(
        result.chunk, TextChunk
    ):
        raise ValueError("Each result must contain a valid retrieval chunk.")
    chunk = result.chunk
    if not isinstance(chunk.text, str):
        raise ValueError("Chunk text must be a string.")
    if chunk.page_number is not None and (
        type(chunk.page_number) is not int or chunk.page_number < 1
    ):
        raise ValueError("Page number must be a positive integer or None.")
    if (
        type(chunk.start_char) is not int
        or type(chunk.end_char) is not int
        or chunk.start_char < 0
        or chunk.end_char < chunk.start_char
        or chunk.end_char - chunk.start_char != len(chunk.text)
    ):
        raise ValueError("Chunk character offsets are invalid.")
    if isinstance(result.score, bool) or not isinstance(result.score, Real):
        raise ValueError("Similarity must be a finite number between -1 and 1.")
    try:
        score = float(result.score)
    except (OverflowError, ValueError):
        raise ValueError(
            "Similarity must be a finite number between -1 and 1."
        ) from None
    if not math.isfinite(score) or not -1 <= score <= 1:
        raise ValueError("Similarity must be a finite number between -1 and 1.")

    page = "N/A" if chunk.page_number is None else str(chunk.page_number)
    return (
        f"Rank: {rank}\n"
        f"Similarity: {score:.6f}\n"
        f"Page: {page}\n"
        f"Start: {chunk.start_char}\n"
        f"End: {chunk.end_char}\n"
        f"Text-Length: {len(chunk.text)}\n\n"
        f"{chunk.text}\n"
    )


def assemble_context(
    results: Iterable[RetrievalResult], *, max_chars: int = 8000
) -> ContextAssembly:
    """Frame whole passages in ranking order under a Python-character budget.

    Oversized frames are omitted, while later smaller frames may still fit.
    Original ranks refer to input positions. Every result is validated, even
    when it cannot fit. Similarity is cosine similarity displayed to six
    decimal places, not a probability; retrieval scores are not modified.
    """
    if type(max_chars) is not int or max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")
    if isinstance(results, (str, bytes)) or not isinstance(results, Iterable):
        raise ValueError("Results must be an iterable of retrieval results.")

    frames: list[str] = []
    used = 0
    omitted = 0
    for rank, result in enumerate(results, start=1):
        frame = _frame(result, rank)
        if used + len(frame) <= max_chars:
            frames.append(frame)
            used += len(frame)
        else:
            omitted += 1
    return ContextAssembly("".join(frames), len(frames), omitted, used)
