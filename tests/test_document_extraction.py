from io import BytesIO

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.services.document_extraction import (
    DocumentExtractionError,
    ExtractedPage,
    NoExtractableTextError,
    extract_pdf_pages,
    extract_txt_text,
)


def _make_pdf(page_texts: list[str | None], *, password: str | None = None) -> bytes:
    writer = PdfWriter()
    for page_text in page_texts:
        page = writer.add_blank_page(width=300, height=144)
        if page_text is None:
            continue

        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_reference = writer._add_object(font)
        font_resources = DictionaryObject(
            {NameObject("/F1"): font_reference}
        )
        resources = DictionaryObject(
            {NameObject("/Font"): font_resources}
        )
        page[NameObject("/Resources")] = resources

        text_stream = DecodedStreamObject()
        text_stream.set_data(
            f"BT /F1 12 Tf 40 80 Td ({page_text}) Tj ET".encode("ascii")
        )
        page[NameObject("/Contents")] = writer._add_object(text_stream)

    if password is not None:
        writer.encrypt(password)

    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_extract_english_utf8_txt() -> None:
    result = extract_txt_text("Nabd AI text".encode("utf-8"))

    assert result == ExtractedPage(page_number=None, text="Nabd AI text")


def test_extract_arabic_utf8_txt_without_rewriting_text() -> None:
    text = "\u0645\u0631\u062d\u0628\u0627 \u0628\u0646\u0628\u0636 AI"

    result = extract_txt_text(text.encode("utf-8"))

    assert result == ExtractedPage(page_number=None, text=text)


def test_invalid_utf8_txt_raises_generic_extraction_error() -> None:
    private_content = b"PRIVATE_TEXT_\xff"

    with pytest.raises(DocumentExtractionError) as error:
        extract_txt_text(private_content)

    assert str(error.value) == "TXT content is not valid UTF-8."
    assert "PRIVATE_TEXT" not in str(error.value)


@pytest.mark.parametrize("content", [b"", b" \t\r\n"])
def test_empty_or_whitespace_txt_raises_no_text_error(content: bytes) -> None:
    with pytest.raises(NoExtractableTextError):
        extract_txt_text(content)


def test_extract_text_pdf_with_one_based_page_number() -> None:
    pdf_content = _make_pdf(["Nabd PDF text"])

    result = extract_pdf_pages(BytesIO(pdf_content))

    assert len(result) == 1
    assert result[0].page_number == 1
    assert "Nabd PDF text" in result[0].text


def test_extract_pdf_preserves_page_order_and_empty_pages() -> None:
    pdf_content = _make_pdf(["First page", None, "Third page"])

    result = extract_pdf_pages(BytesIO(pdf_content))

    assert [page.page_number for page in result] == [1, 2, 3]
    assert "First page" in result[0].text
    assert result[1].text == ""
    assert "Third page" in result[2].text


def test_blank_pdf_raises_no_extractable_text_error() -> None:
    pdf_content = _make_pdf([None])

    with pytest.raises(NoExtractableTextError) as error:
        extract_pdf_pages(BytesIO(pdf_content))

    assert str(error.value) == "No extractable text was found."


def test_malformed_pdf_raises_generic_extraction_error() -> None:
    private_content = b"PRIVATE_DOCUMENT_CONTENT is not a PDF"

    with pytest.raises(DocumentExtractionError) as error:
        extract_pdf_pages(BytesIO(private_content))

    assert str(error.value) == "PDF text extraction failed."
    assert "PRIVATE_DOCUMENT_CONTENT" not in str(error.value)


def test_encrypted_pdf_is_rejected_without_password_attempt() -> None:
    pdf_content = _make_pdf(["Private PDF text"], password="secret")

    with pytest.raises(DocumentExtractionError) as error:
        extract_pdf_pages(BytesIO(pdf_content))

    assert str(error.value) == "Encrypted PDFs are not supported."
    assert "Private PDF text" not in str(error.value)
