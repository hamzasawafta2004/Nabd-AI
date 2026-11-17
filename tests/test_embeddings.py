import math
from dataclasses import FrozenInstanceError

import pytest

from app.services.embeddings import (
    EmbeddedChunk,
    EmbeddingError,
    EmbeddingService,
    EmbeddingTokenLimitError,
)
from app.services.text_chunking import TextChunk


def test_token_overflow_has_specific_value_error_subtype():
    class Backend:
        def count_tokens(self, text):
            return 513

        def encode(self, texts):
            pytest.fail("Oversized input must not be encoded.")

    with pytest.raises(EmbeddingTokenLimitError) as error:
        EmbeddingService(Backend).embed_query("PRIVATE input")
    assert isinstance(error.value, ValueError)
    assert str(error.value) == "Embedding input exceeds the 512-token limit."
    assert "PRIVATE" not in str(error.value)


def unit_vector(index=0):
    vector = [0.0] * 384
    vector[index] = 1.0
    return vector


class FakeBackend:
    def __init__(self, *, token_count=10, output=None):
        self.token_count = token_count
        self.output = output
        self.counted = []
        self.batches = []

    def count_tokens(self, text):
        self.counted.append(text)
        return self.token_count

    def encode(self, texts):
        self.batches.append(list(texts))
        if self.output is not None:
            return self.output
        return [unit_vector() for _ in texts]


def test_prefixes_unicode_whitespace_and_original_provenance():
    backend = FakeBackend()
    service = EmbeddingService(lambda: backend)
    text = " \u0645\u0631\u062d\u0628\u0627 \u0628\u0646\u0628\u0636 AI\n"
    chunk = TextChunk(7, 12, 12 + len(text), text)

    result = service.embed_chunks([chunk])[0]
    query = service.embed_query(text)

    assert backend.counted == ["passage: " + text, "query: " + text]
    assert backend.batches == [["passage: " + text], ["query: " + text]]
    assert result.chunk is chunk
    assert result.embedding == tuple(unit_vector())
    assert query == tuple(unit_vector())
    with pytest.raises(FrozenInstanceError):
        result.chunk = TextChunk(None, 0, 1, "x")


def test_empty_and_blank_chunks_do_not_initialize_backend():
    calls = []

    def factory():
        calls.append(True)
        return FakeBackend()

    service = EmbeddingService(factory)
    assert service.embed_chunks(iter([])) == []
    assert service.embed_chunks([TextChunk(None, 0, 3, " \t\n")]) == []
    assert calls == []


def test_lazy_initialization_and_reuse():
    backend = FakeBackend()
    calls = []

    def factory():
        calls.append(True)
        return backend

    service = EmbeddingService(factory)
    assert calls == []
    service.embed_query("first")
    service.embed_chunks([TextChunk(None, 0, 6, "second")])
    service.embed_query("third")
    assert calls == [True]


@pytest.mark.parametrize("query", ["", " \n\t", None, 42, True])
def test_invalid_queries_are_rejected_before_initialization(query):
    def factory():
        raise AssertionError("Backend must not load")

    with pytest.raises(ValueError, match="nonblank string"):
        EmbeddingService(factory).embed_query(query)


def test_default_batches_and_retained_chunk_order():
    class OrderedBackend(FakeBackend):
        def encode(self, texts):
            self.batches.append(list(texts))
            return [
                unit_vector(int(text.removeprefix("passage: ")))
                for text in texts
            ]

    backend = OrderedBackend()
    chunks = [TextChunk(i, 0, len(str(i)), str(i)) for i in range(17)]
    inputs = chunks[:4] + [TextChunk(None, 0, 1, " ")] + chunks[4:]
    results = EmbeddingService(lambda: backend).embed_chunks(iter(inputs))

    assert [len(batch) for batch in backend.batches] == [8, 8, 1]
    assert [item.chunk for item in results] == chunks
    for index, item in enumerate(results):
        assert item.chunk is chunks[index]
        assert item.embedding == tuple(unit_vector(index))


def test_custom_batch_size():
    backend = FakeBackend()
    chunks = [TextChunk(None, 0, 1, "x")] * 3
    EmbeddingService(lambda: backend, batch_size=2).embed_chunks(chunks)
    assert [len(batch) for batch in backend.batches] == [2, 1]


@pytest.mark.parametrize("mode", ["query", "chunks"])
@pytest.mark.parametrize("count", [512, 513])
def test_token_limit_and_no_truncation(mode, count):
    backend = FakeBackend(token_count=count)
    service = EmbeddingService(lambda: backend)
    private_text = "private content " * 100

    def embed():
        if mode == "query":
            return service.embed_query(private_text)
        return service.embed_chunks(
            [TextChunk(None, 0, len(private_text), private_text)]
        )

    prefix = "query: " if mode == "query" else "passage: "
    if count == 512:
        embed()
        assert backend.batches == [[prefix + private_text]]
    else:
        with pytest.raises(ValueError, match="512-token") as error:
            embed()
        assert private_text not in str(error.value)
        assert backend.batches == []
    assert backend.counted == [prefix + private_text]


def test_all_batch_token_counts_are_checked_before_encoding():
    class OverflowBackend(FakeBackend):
        def count_tokens(self, text):
            self.counted.append(text)
            return 513 if len(self.counted) == 2 else 512

    backend = OverflowBackend()
    chunks = [TextChunk(None, 0, 1, "x"), TextChunk(None, 0, 1, "y")]
    with pytest.raises(ValueError):
        EmbeddingService(lambda: backend).embed_chunks(chunks)
    assert backend.batches == []


@pytest.mark.parametrize("count", [-1, True, 1.5, "512", None])
def test_invalid_backend_token_counts(count):
    backend = FakeBackend(token_count=count)
    with pytest.raises(EmbeddingError, match="token count"):
        EmbeddingService(lambda: backend).embed_query("private")
    assert backend.batches == []


@pytest.mark.parametrize(
    "output",
    [
        [],
        [unit_vector(), unit_vector()],
        [[1.0] * 383],
        [[1.0] * 385],
        [[0.0] * 384],
        [[2.0] + [0.0] * 383],
        [[float("nan")] + [0.0] * 383],
        [[float("inf")] + [0.0] * 383],
        [[float("-inf")] + [0.0] * 383],
        [[True] + [0.0] * 383],
        [["private"] + [0.0] * 383],
        [[None] + [0.0] * 383],
    ],
)
def test_invalid_vectors_are_rejected_safely(output):
    backend = FakeBackend(output=output)
    with pytest.raises(EmbeddingError) as error:
        EmbeddingService(lambda: backend).embed_query("private")
    assert "private" not in str(error.value)


def test_normalized_vectors_and_rounding_tolerance():
    vector = [1 / math.sqrt(384)] * 384
    backend = FakeBackend(output=[vector])
    result = EmbeddingService(lambda: backend).embed_query("text")
    assert isinstance(result, tuple)
    assert math.isclose(math.hypot(*result), 1.0, abs_tol=1e-6)
    vector[0] = 0.0
    assert result[0] != 0.0

    backend.output = [[1.000001] + [0.0] * 383]
    assert EmbeddingService(lambda: backend).embed_query("text")[0] == 1.000001


@pytest.mark.parametrize("batch_size", [0, -1, True, False, 1.5, "8", None])
def test_invalid_batch_sizes(batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        EmbeddingService(FakeBackend, batch_size=batch_size)


def test_invalid_factory():
    with pytest.raises(ValueError, match="callable"):
        EmbeddingService(None)


def test_invalid_chunk_input():
    with pytest.raises(ValueError, match="TextChunk"):
        EmbeddingService(FakeBackend).embed_chunks(["private"])


@pytest.mark.parametrize("stage", ["factory", "count", "encode"])
@pytest.mark.parametrize("failure", [OSError, RuntimeError, EmbeddingError])
def test_operational_failures_have_generic_messages(stage, failure, caplog):
    private = "private submitted message"

    class FailingBackend(FakeBackend):
        def count_tokens(self, text):
            if stage == "count":
                raise failure(private)
            return super().count_tokens(text)

        def encode(self, texts):
            if stage == "encode":
                raise failure(private)
            return super().encode(texts)

    def factory():
        if stage == "factory":
            raise failure(private)
        return FailingBackend()

    messages = {
        "factory": "Embedding backend initialization failed.",
        "count": "Embedding token counting failed.",
        "encode": "Embedding encoding failed.",
    }
    with pytest.raises(EmbeddingError) as error:
        EmbeddingService(factory).embed_query(private)
    assert str(error.value) == messages[stage]
    assert error.value.__suppress_context__ is True
    assert private not in caplog.text


def test_programming_errors_are_not_hidden():
    def factory():
        raise TypeError("backend programming error")

    with pytest.raises(TypeError, match="programming error"):
        EmbeddingService(factory).embed_query("text")


def test_embedded_chunk_contract():
    chunk = TextChunk(None, 0, 4, "text")
    result = EmbeddedChunk(chunk, tuple(unit_vector()))
    assert result.chunk.page_number is None
    assert result.chunk.start_char == 0
    assert result.chunk.end_char == 4
