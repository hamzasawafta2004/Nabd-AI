"""Extract text from already-validated TXT and PDF document content."""

from dataclasses import dataclass
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError


@dataclass(frozen=True)
class ExtractedPage:
    """Text extracted from one document page or a TXT document."""

    page_number: int | None
    text: str


class DocumentExtractionError(Exception):
    """Raised when document text cannot be extracted."""


class NoExtractableTextError(DocumentExtractionError):
    """Raised when a document contains no usable extracted text."""


class DocumentLimitError(DocumentExtractionError):
    """A document exceeds a configured preparation limit."""


def _validate_limit(name: str, value: int | None) -> None:
    if value is not None and (type(value) is not int or value <= 0):
        raise ValueError(f"{name} must be a positive integer or None.")


def extract_txt_text(
    content: bytes, *, max_input_bytes: int | None = None,
    max_extracted_chars: int | None = None,
) -> ExtractedPage:
    """Decode UTF-8 TXT bytes and return their text without normalization."""
    _validate_limit("max_input_bytes", max_input_bytes)
    _validate_limit("max_extracted_chars", max_extracted_chars)
    if max_input_bytes is not None and len(content) > max_input_bytes:
        raise DocumentLimitError("Document input byte limit exceeded.")
    try:
        text = content.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise DocumentExtractionError("TXT content is not valid UTF-8.") from None

    if max_extracted_chars is not None and len(text) > max_extracted_chars:
        raise DocumentLimitError("Document character limit exceeded.")
    if not text.strip():
        raise NoExtractableTextError("No extractable text was found.")

    return ExtractedPage(page_number=None, text=text)


def extract_pdf_pages(
    source: BinaryIO, *, max_input_bytes: int | None = None,
    max_pdf_pages: int | None = None, max_extracted_chars: int | None = None,
) -> list[ExtractedPage]:
    """Extract pages; pypdf may allocate excessively before limits are checked."""
    _validate_limit("max_input_bytes", max_input_bytes)
    _validate_limit("max_pdf_pages", max_pdf_pages)
    _validate_limit("max_extracted_chars", max_extracted_chars)
    if max_input_bytes is not None:
        try:
            position = source.tell()
            try:
                source.seek(0, 2)
                size = source.tell()
                if type(size) is not int or size < 0:
                    raise ValueError("Invalid stream size.")
            finally:
                source.seek(position)
        except (OSError, ValueError, AttributeError, TypeError, OverflowError):
            raise DocumentExtractionError("PDF input size unavailable.") from None
        if size > max_input_bytes:
            raise DocumentLimitError("Document input byte limit exceeded.")
    try:
        reader = PdfReader(source, strict=True)
        if reader.is_encrypted:
            raise DocumentExtractionError("Encrypted PDFs are not supported.")

        if max_pdf_pages is not None and len(reader.pages) > max_pdf_pages:
            raise DocumentLimitError("PDF page limit exceeded.")
        pages = []
        characters = 0
        for index, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            characters += len(text)
            if max_extracted_chars is not None and characters > max_extracted_chars:
                raise DocumentLimitError("Document character limit exceeded.")
            pages.append(ExtractedPage(page_number=index, text=text))
    except DocumentExtractionError:
        raise
    except (PdfReadError, EOFError, OSError, ValueError, NotImplementedError):
        raise DocumentExtractionError("PDF text extraction failed.") from None

    if not any(page.text.strip() for page in pages):
        raise NoExtractableTextError("No extractable text was found.")

    return pages
