from dataclasses import FrozenInstanceError

import pytest

from app.services.document_extraction import DocumentLimitError, ExtractedPage
from app.services.text_chunking import TextChunk, chunk_pages


@pytest.mark.parametrize("text", ["abc", "abcde"])
def test_short_and_exact_size_text_yield_one_unchanged_chunk(text: str) -> None:
    chunks = chunk_pages(
        [ExtractedPage(page_number=None, text=text)],
        chunk_size=5,
        chunk_overlap=2,
    )

    assert chunks == [TextChunk(None, 0, len(text), text)]


def test_long_text_has_expected_windows_overlap_and_final_segment() -> None:
    text = "abcdefghijkl"
    chunks = chunk_pages(
        [ExtractedPage(page_number=3, text=text)],
        chunk_size=5,
        chunk_overlap=2,
    )

    assert chunks == [
        TextChunk(3, 0, 5, "abcde"),
        TextChunk(3, 3, 8, "defgh"),
        TextChunk(3, 6, 11, "ghijk"),
        TextChunk(3, 9, 12, "jkl"),
    ]
    for previous, current in zip(chunks, chunks[1:]):
        assert previous.end_char - current.start_char == 2
        assert previous.text[-2:] == current.text[:2]
    for chunk in chunks:
        assert chunk.text == text[chunk.start_char:chunk.end_char]


def test_zero_overlap_provides_continuous_coverage() -> None:
    chunks = chunk_pages(
        [ExtractedPage(page_number=1, text="abcdefghij")],
        chunk_size=4,
        chunk_overlap=0,
    )

    assert chunks == [
        TextChunk(1, 0, 4, "abcd"),
        TextChunk(1, 4, 8, "efgh"),
        TextChunk(1, 8, 10, "ij"),
    ]
    assert "".join(chunk.text for chunk in chunks) == "abcdefghij"


def test_exact_final_window_does_not_emit_redundant_overlap() -> None:
    chunks = chunk_pages(
        [ExtractedPage(page_number=1, text="abcdefgh")],
        chunk_size=5,
        chunk_overlap=2,
    )

    assert chunks == [
        TextChunk(1, 0, 5, "abcde"),
        TextChunk(1, 3, 8, "defgh"),
    ]


def test_arabic_unicode_uses_character_offsets_and_preserves_text() -> None:
    text = "\u0645\u0631\u062d\u0628\u0627 \u0628\u0646\u0628\u0636 AI"
    chunks = chunk_pages(
        [ExtractedPage(page_number=None, text=text)],
        chunk_size=5,
        chunk_overlap=1,
    )

    assert chunks[0] == TextChunk(
        None, 0, 5, "\u0645\u0631\u062d\u0628\u0627"
    )
    assert chunks[-1].end_char == len(text)
    for chunk in chunks:
        assert chunk.text == text[chunk.start_char:chunk.end_char]
        assert chunk.page_number is None
    assert chunks[0].text + "".join(chunk.text[1:] for chunk in chunks[1:]) == text


def test_multiple_pages_keep_order_page_numbers_and_local_offsets() -> None:
    pages = [
        ExtractedPage(page_number=7, text="abcdef"),
        ExtractedPage(page_number=2, text="XYZ"),
    ]
    chunks = chunk_pages(iter(pages), chunk_size=4, chunk_overlap=1)

    assert chunks == [
        TextChunk(7, 0, 4, "abcd"),
        TextChunk(7, 3, 6, "def"),
        TextChunk(2, 0, 3, "XYZ"),
    ]


def test_blank_pages_are_skipped_without_renumbering() -> None:
    pages = [
        ExtractedPage(page_number=1, text=""),
        ExtractedPage(page_number=2, text=" \t\r\n"),
        ExtractedPage(page_number=3, text="text"),
    ]

    assert chunk_pages(pages) == [TextChunk(3, 0, 4, "text")]


def test_nonblank_page_whitespace_and_whitespace_windows_are_preserved() -> None:
    text = "a    b\n "
    chunks = chunk_pages(
        [ExtractedPage(page_number=None, text=text)],
        chunk_size=2,
        chunk_overlap=0,
    )

    assert chunks == [
        TextChunk(None, 0, 2, "a "),
        TextChunk(None, 2, 4, "  "),
        TextChunk(None, 4, 6, " b"),
        TextChunk(None, 6, 8, "\n "),
    ]
    assert "".join(chunk.text for chunk in chunks) == text


@pytest.mark.parametrize("size", [0, -1, 1.5, "5", None, True, False])
def test_invalid_chunk_sizes_are_rejected_with_no_pages(size) -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_pages([], chunk_size=size, chunk_overlap=0)


@pytest.mark.parametrize("overlap", [-1, 5, 6, 1.5, "1", None, True, False])
def test_invalid_overlaps_are_rejected_with_no_pages(overlap) -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_pages([], chunk_size=5, chunk_overlap=overlap)


def test_configuration_is_validated_before_iteration() -> None:
    def pages():
        raise AssertionError("Pages must not be consumed for invalid configuration")
        yield ExtractedPage(page_number=None, text="unused")

    with pytest.raises(ValueError, match="chunk_size"):
        chunk_pages(pages(), chunk_size=0)


@pytest.mark.parametrize("size, overlap", [(1, 0), (5, 0), (5, 2), (5, 4)])
def test_reconstruction_preserves_complete_page_text(size: int, overlap: int) -> None:
    text = " ab cd ef gh ij "
    chunks = chunk_pages(
        [ExtractedPage(page_number=4, text=text)],
        chunk_size=size,
        chunk_overlap=overlap,
    )

    reconstructed = chunks[0].text
    for chunk in chunks[1:]:
        reconstructed += chunk.text[overlap:]
    assert reconstructed == text
    assert chunks[-1].end_char == len(text)
    for chunk in chunks:
        assert chunk.text == text[chunk.start_char:chunk.end_char]
        assert chunk.page_number == 4


def test_empty_page_collection_returns_no_chunks() -> None:
    assert chunk_pages([]) == []


def test_text_chunk_is_frozen() -> None:
    chunk = TextChunk(None, 0, 4, "text")

    with pytest.raises(FrozenInstanceError):
        chunk.text = "changed"


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, "1"])
def test_invalid_max_chunks_before_page_iteration(value):
    def pages():
        pytest.fail("Pages must not be consumed.")
        yield

    with pytest.raises(ValueError, match="max_chunks"):
        chunk_pages(pages(), max_chunks=value)


def test_chunk_limit_exact_boundary_and_provenance():
    text = "\u0645\u0631\u062d\u0628\u0627abc"
    pages = [ExtractedPage(4, text)]
    expected = chunk_pages(pages, chunk_size=4, chunk_overlap=0)
    assert chunk_pages(pages, chunk_size=4, chunk_overlap=0, max_chunks=2) == expected
    assert expected == [TextChunk(4, 0, 4, text[:4]), TextChunk(4, 4, 8, text[4:])]
    with pytest.raises(DocumentLimitError, match="chunk limit") as error:
        chunk_pages(pages, chunk_size=4, chunk_overlap=0, max_chunks=1)
    assert text not in str(error.value)
