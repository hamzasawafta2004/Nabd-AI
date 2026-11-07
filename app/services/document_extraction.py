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


def extract_txt_text(content: bytes) -> ExtractedPage:
    """Decode UTF-8 TXT bytes and return their text without normalization."""
    try:
        text = content.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise DocumentExtractionError("TXT content is not valid UTF-8.") from None

    if not text.strip():
        raise NoExtractableTextError("No extractable text was found.")

    return ExtractedPage(page_number=None, text=text)


def extract_pdf_pages(source: BinaryIO) -> list[ExtractedPage]:
    """Extract page text from a seekable PDF stream positioned at its start."""
    try:
        reader = PdfReader(source, strict=True)
        if reader.is_encrypted:
            raise DocumentExtractionError("Encrypted PDFs are not supported.")

        pages = [
            ExtractedPage(page_number=index, text=page.extract_text() or "")
            for index, page in enumerate(reader.pages, start=1)
        ]
    except DocumentExtractionError:
        raise
    except (PdfReadError, EOFError, OSError, ValueError, NotImplementedError):
        raise DocumentExtractionError("PDF text extraction failed.") from None

    if not any(page.text.strip() for page in pages):
        raise NoExtractableTextError("No extractable text was found.")

    return pages
