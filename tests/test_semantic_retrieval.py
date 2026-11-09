from dataclasses import FrozenInstanceError
from fractions import Fraction

import pytest

from app.services.embeddings import EmbeddedChunk, EmbeddingError, EmbeddingService
from app.services.semantic_retrieval import SemanticRetriever
from app.services.text_chunking import TextChunk


def vector(x=1.0, y=0.0):
    return [x, y] + [0.0] * 382


def embedded(label, values):
    return EmbeddedChunk(TextChunk(None, 0, len(label), label), tuple(values))


def test_ranking_positive_negative_orthogonal_and_non_normalized():
    items = [
        embedded("negative", vector(-8)),
        embedded("orthogonal", vector(0, 12)),
        embedded("diagonal", vector(3, 4)),
        embedded("positive", vector(2)),
    ]
    results = SemanticRetriever(items).retrieve(vector(20), k=10)
    assert [result.chunk.text for result in results] == [
        "positive", "diagonal", "orthogonal", "negative"
    ]
    assert [result.score for result in results] == pytest.approx([1, 0.6, 0, -1])


@pytest.mark.parametrize("scale", [1e308, 1e-308, 5e-324])
def test_extreme_finite_magnitudes_do_not_overflow_or_underflow(scale):
    index = SemanticRetriever([embedded("same", vector(scale, scale))])
    assert index.retrieve(vector(scale, scale))[0].score == pytest.approx(1)


def test_finite_real_integer_and_fraction_components():
    index = SemanticRetriever([embedded("match", vector(Fraction(1, 2)))])
    assert index.retrieve(vector(3))[0].score == pytest.approx(1)


@pytest.mark.parametrize("k, expected", [(1, 1), (2, 2), (20, 3)])
def test_top_k_and_stable_ties(k, expected):
    items = [embedded(str(i), vector(i + 1)) for i in range(3)]
    results = SemanticRetriever(iter(items)).retrieve(vector(), k=k)
    assert [result.chunk for result in results] == [
        item.chunk for item in items[:expected]
    ]


@pytest.mark.parametrize("k", [0, -1, True, False, 1.5, "2", None])
def test_invalid_k_rejected_before_encoder_even_when_empty(k):
    index = SemanticRetriever([])

    def encoder(query):
        pytest.fail("Encoder must not be called")

    with pytest.raises(ValueError, match="k must"):
        index.retrieve(vector(), k=k)
    with pytest.raises(ValueError, match="k must"):
        index.retrieve_text("text", encode_query=encoder, k=k)


def test_empty_index_does_not_call_encoder():
    index = SemanticRetriever([])

    def encoder(query):
        pytest.fail("Encoder must not be called")

    assert index.retrieve(vector()) == []
    assert index.retrieve_text("text", encode_query=encoder) == []


@pytest.mark.parametrize(
    "values",
    [
        [], [1.0] * 383, [1.0] * 385, None, "x" * 384,
        bytes(384), vector(0), vector(True), vector(float("nan")),
        vector(float("inf")), vector(float("-inf")), vector("private"),
        vector(None), vector(1 + 2j), vector(10 ** 1000),
    ],
)
def test_invalid_stored_and_query_vectors_raise_safe_errors(values):
    chunk = TextChunk(1, 0, 7, "private")
    with pytest.raises(ValueError) as error:
        SemanticRetriever([EmbeddedChunk(chunk, values)])
    assert "private" not in str(error.value)
    # Validation is consistent even if no scores will be calculated.
    with pytest.raises(ValueError) as error:
        SemanticRetriever([]).retrieve(values)
    assert "private" not in str(error.value)


@pytest.mark.parametrize("item", [None, "private", object(), EmbeddedChunk(None, ())])
def test_malformed_stored_entries_are_not_skipped(item):
    with pytest.raises(ValueError, match="entry"):
        SemanticRetriever([embedded("valid", vector()), item])


def test_invalid_collection():
    with pytest.raises(ValueError, match="iterable"):
        SemanticRetriever(None)


def test_snapshot_mutation_safety_and_original_provenance():
    text = " \u0645\u0631\u062d\u0628\u0627\n"
    chunk = TextChunk(8, 17, 17 + len(text), text)
    values = vector(2)
    original_values = values.copy()
    items = [EmbeddedChunk(chunk, values)]
    index = SemanticRetriever(items)
    assert values == original_values
    values[:] = vector(-2)
    items.clear()
    query = vector(3)
    result = index.retrieve(query)[0]
    assert query == vector(3)
    assert result.chunk is chunk
    assert result.chunk.text == text
    assert result.chunk.page_number == 8
    assert (result.chunk.start_char, result.chunk.end_char) == (17, 17 + len(text))
    assert result.score == pytest.approx(1)
    with pytest.raises(FrozenInstanceError):
        result.score = 0


def test_independent_instances_and_result_lists():
    first = SemanticRetriever([embedded("first", vector())])
    second = SemanticRetriever([embedded("second", vector(-1))])
    results = first.retrieve(vector())
    results.clear()
    assert first.retrieve(vector())[0].chunk.text == "first"
    assert second.retrieve(vector())[0].score == pytest.approx(-1)


def test_real_service_contract_with_fake_backend_only():
    calls = []

    class FakeBackend:
        def count_tokens(self, text):
            return 5

        def encode(self, texts):
            calls.extend(texts)
            return [vector(0, 1) for _ in texts]

    service = EmbeddingService(FakeBackend)
    index = SemanticRetriever([
        embedded("wrong", vector()), embedded("right", vector(0, 4))
    ])
    results = index.retrieve_text("  Question\n", encode_query=service.embed_query, k=1)
    assert calls == ["query:   Question\n"]
    assert results[0].chunk.text == "right"
    assert results[0].score == pytest.approx(1)


@pytest.mark.parametrize("query", ["", " \t\n", None, 4])
def test_invalid_text_query(query):
    with pytest.raises(ValueError, match="nonblank"):
        SemanticRetriever([]).retrieve_text(query, encode_query=lambda text: vector())


def test_invalid_encoder_and_encoder_output():
    index = SemanticRetriever([embedded("chunk", vector())])
    with pytest.raises(ValueError, match="callable"):
        index.retrieve_text("query", encode_query=None)
    with pytest.raises(ValueError, match="384"):
        index.retrieve_text("query", encode_query=lambda text: [1.0])


def test_embedding_error_propagates_without_logging(caplog):
    def encoder(text):
        raise EmbeddingError("Embedding encoding failed.")

    with pytest.raises(EmbeddingError, match="Embedding encoding failed"):
        SemanticRetriever([embedded("chunk", vector())]).retrieve_text(
            "private", encode_query=encoder
        )
    assert "private" not in caplog.text
