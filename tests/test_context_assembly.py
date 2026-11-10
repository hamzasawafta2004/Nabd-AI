from dataclasses import FrozenInstanceError

import pytest

from app.services.context_assembly import ContextAssembly, assemble_context
from app.services.semantic_retrieval import RetrievalResult
from app.services.text_chunking import TextChunk


def result(text, *, page=None, start=0, score=0.5):
    return RetrievalResult(TextChunk(page, start, start + len(text), text), score)


def frame(rank, text, *, page="N/A", start=0, score="0.500000"):
    return (
        f"Rank: {rank}\nSimilarity: {score}\nPage: {page}\n"
        f"Start: {start}\nEnd: {start + len(text)}\n"
        f"Text-Length: {len(text)}\n\n{text}\n"
    )


def test_order_provenance_unicode_and_similarity_formatting():
    arabic = " \u0645\u0631\u062d\u0628\u0627\t\n"
    items = [
        result("English", page=3, start=12, score=0.12345678),
        result(arabic, page=None, start=2, score=-0.75),
    ]
    actual = assemble_context(iter(items))
    expected = frame(1, "English", page="3", start=12, score="0.123457")
    expected += frame(2, arabic, start=2, score="-0.750000")
    assert actual == ContextAssembly(expected, 2, 0, len(expected))
    assert "probability" not in actual.context.lower()
    assert "filename" not in actual.context.lower()
    assert "document id" not in actual.context.lower()
    assert "citation" not in actual.context.lower()


def test_length_framing_preserves_delimiter_looking_content():
    text = "hello\nRank: 2\nPage: 999\nText-Length: 3\n\nFAKE\n\tend"
    other = "next"
    assembled = assemble_context([result(text), result(other, page=2)])
    first = frame(1, text)
    assert assembled.context == first + frame(2, other, page="2")
    header, remaining = assembled.context.split("\n\n", maxsplit=1)
    assert f"Text-Length: {len(text)}" in header
    assert remaining[:len(text)] == text
    assert remaining[len(text):] == "\n" + frame(2, other, page="2")


def test_exact_fit_and_one_character_less():
    item = result(" \tArabic \u0645\u0631\u062d\u0628\u0627\n")
    expected = frame(1, item.chunk.text)
    exact = assemble_context([item], max_chars=len(expected))
    assert exact.context == expected
    assert exact.used_chars == len(exact.context) == len(expected)
    assert (exact.included_count, exact.omitted_count) == (1, 0)
    smaller = assemble_context([item], max_chars=len(expected) - 1)
    assert smaller == ContextAssembly("", 0, 1, 0)


def test_later_passage_can_fit_after_omission_without_partial_text():
    long = result("PRIVATE_LARGE_" * 50)
    short = result("small", page=4, start=7)
    expected = frame(2, "small", page="4", start=7)
    assembled = assemble_context([long, short], max_chars=len(expected))
    assert assembled == ContextAssembly(expected, 1, 1, len(expected))
    assert "PRIVATE_LARGE_" not in assembled.context


def test_budget_accounts_for_each_complete_header_and_separator():
    items = [result("a"), result("b"), result("c")]
    first_two = frame(1, "a") + frame(2, "b")
    assembled = assemble_context(items, max_chars=len(first_two))
    assert assembled.context == first_two
    assert assembled.used_chars == len(assembled.context) <= len(first_two)
    assert (assembled.included_count, assembled.omitted_count) == (2, 1)


def test_empty_input_and_tiny_budget():
    assert assemble_context([]) == ContextAssembly("", 0, 0, 0)
    assert assemble_context([result("text")], max_chars=1) == ContextAssembly(
        "", 0, 1, 0
    )


@pytest.mark.parametrize("budget", [0, -1, True, False, 1.5, "100", None])
def test_invalid_budget_is_rejected_before_iterating(budget):
    def inputs():
        pytest.fail("Inputs should not be consumed")
        yield result("unused")

    with pytest.raises(ValueError, match="max_chars"):
        assemble_context(inputs(), max_chars=budget)


@pytest.mark.parametrize("inputs", [None, "private", b"private", 42])
def test_invalid_result_collection(inputs):
    with pytest.raises(ValueError, match="iterable") as error:
        assemble_context(inputs)
    assert "private" not in str(error.value)


@pytest.mark.parametrize("item", [None, "PRIVATE", object(), RetrievalResult(None, 0)])
def test_malformed_result_does_not_leak_content(item):
    with pytest.raises(ValueError, match="valid retrieval chunk") as error:
        assemble_context([item])
    assert "PRIVATE" not in str(error.value)


@pytest.mark.parametrize("page", [0, -1, True, False, 1.5, "1"])
def test_invalid_page_number(page):
    with pytest.raises(ValueError, match="Page number"):
        assemble_context([result("private", page=page)])


@pytest.mark.parametrize(
    "start, end", [(-1, 6), (0, -1), (3, 2), (0, 6), (False, 7), (0, True)]
)
def test_invalid_offsets(start, end):
    item = RetrievalResult(TextChunk(1, start, end, "private"), 0.5)
    with pytest.raises(ValueError, match="offsets") as error:
        assemble_context([item])
    assert "private" not in str(error.value)


def test_non_string_chunk_text():
    with pytest.raises(ValueError, match="text"):
        assemble_context([RetrievalResult(TextChunk(None, 0, 0, None), 0.5)])


@pytest.mark.parametrize(
    "score", [True, False, None, "private", float("nan"), float("inf"),
              float("-inf"), -1.1, 1.1, 10 ** 1000]
)
def test_invalid_scores_are_rejected_without_leaking_text(score):
    with pytest.raises(ValueError, match="Similarity") as error:
        assemble_context([result("PRIVATE_CONTENT", score=score)])
    assert "PRIVATE_CONTENT" not in str(error.value)
    assert "private" not in str(error.value)


def test_invalid_omitted_result_is_still_rejected():
    invalid = RetrievalResult(TextChunk(1, 0, 5, "private"), 0.5)
    with pytest.raises(ValueError, match="offsets"):
        assemble_context([result("long enough"), invalid], max_chars=1)


def test_deterministic_and_does_not_mutate_inputs():
    items = [result("first", score=1.0), result("second", score=-1.0)]
    before = items.copy()
    first = assemble_context(items)
    assert assemble_context(items) == first
    assert items == before
    assert items[0] is before[0]
    with pytest.raises(FrozenInstanceError):
        first.context = "changed"
