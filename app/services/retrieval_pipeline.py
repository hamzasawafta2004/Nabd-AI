"""Prepare one validated document for repeated in-memory semantic queries.

This service does not validate uploads, enforce the API's 10 MiB limit, or
check PDF/TXT content as the upload route does. Callers must do that first.
It does not retain source bytes or persist an index. PDF extraction consumes a
caller-owned seekable binary stream positioned at the start and does not close
or restore it. Document text and embeddings remain in the in-memory index.
"""

from typing import BinaryIO, Literal

from app.services.document_extraction import (
    _validate_limit,
    extract_pdf_pages,
    extract_txt_text,
)
from app.services.embeddings import EmbeddingService
from app.services.semantic_retrieval import RetrievalResult, SemanticRetriever
from app.services.text_chunking import chunk_pages


class RetrievalPipeline:
    """Prepare one document atomically and reuse its index for queries.

    The same injected embedding service embeds documents and queries. The
    caller is responsible for using the same model and revision throughout.
    No model is loaded until the embedding service needs its backend.
    """

    def __init__(self, embedding_service: EmbeddingService) -> None:
        if not isinstance(embedding_service, EmbeddingService):
            raise ValueError("An EmbeddingService instance is required.")
        self._embedding_service = embedding_service
        self._index: SemanticRetriever | None = None

    def prepare(
        self,
        source: bytes | BinaryIO,
        *,
        document_type: Literal["txt", "pdf"],
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        max_input_bytes: int | None = None,
        max_pdf_pages: int | None = None,
        max_extracted_chars: int | None = None,
        max_chunks: int | None = None,
    ) -> None:
        """Extract and index validated TXT bytes or a seekable PDF stream.

        Extraction, chunking, and embedding errors propagate under their
        existing contracts. In particular, an input exceeding the embedding
        backend's 512-token limit fails; it is not truncated or omitted.
        A failed rebuild leaves any previously prepared index unchanged.
        """
        for name, limit in (
            ("max_input_bytes", max_input_bytes),
            ("max_pdf_pages", max_pdf_pages),
            ("max_extracted_chars", max_extracted_chars),
            ("max_chunks", max_chunks),
        ):
            _validate_limit(name, limit)
        if document_type == "txt":
            if not isinstance(source, bytes):
                raise ValueError("TXT source must be bytes.")
            options = {key: value for key, value in (
                ("max_input_bytes", max_input_bytes),
                ("max_extracted_chars", max_extracted_chars),
            ) if value is not None}
            pages = [extract_txt_text(source, **options)]
        elif document_type == "pdf":
            if not callable(getattr(source, "read", None)) or not callable(
                getattr(source, "seek", None)
            ):
                raise ValueError("PDF source must be a seekable binary stream.")
            options = {key: value for key, value in (
                ("max_input_bytes", max_input_bytes),
                ("max_pdf_pages", max_pdf_pages),
                ("max_extracted_chars", max_extracted_chars),
            ) if value is not None}
            pages = extract_pdf_pages(source, **options)
        else:
            raise ValueError("Document type must be 'txt' or 'pdf'.")

        chunks = chunk_pages(
            pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            max_chunks=max_chunks,
        )
        embedded_chunks = self._embedding_service.embed_chunks(chunks)
        index = SemanticRetriever(embedded_chunks)
        self._index = index

    def query(self, text: str, *, k: int = 5) -> list[RetrievalResult]:
        """Query the prepared index without extracting or embedding it again."""
        if self._index is None:
            raise RuntimeError("No document has been prepared.")
        return self._index.retrieve_text(
            text, encode_query=self._embedding_service.embed_query, k=k
        )
