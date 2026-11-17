from pathlib import Path

import pytest

from app.services import e5_backend
from app.services.e5_backend import E5Backend
from app.services.embeddings import (
    EmbeddingError,
    EmbeddingService,
    EmbeddingTokenLimitError,
)
from app.services.text_chunking import TextChunk


def test_direct_e5_token_overflow_has_specific_type(setup_backend):
    backend, model, _, _ = setup_backend
    model.tokenizer.count = 513
    with pytest.raises(EmbeddingTokenLimitError) as error:
        backend.count_tokens("query: PRIVATE input")
    assert isinstance(error.value, ValueError)
    assert "PRIVATE" not in str(error.value)


class FakeArray:
    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), 384)

    def tolist(self):
        return self.rows


class FakeTokenizer:
    model_max_length = 512

    def __init__(self):
        self.count = 5
        self.calls = []
        self.output = None

    def __call__(self, text, **kwargs):
        self.calls.append((text, kwargs))
        if self.output is not None:
            return self.output
        return {"input_ids": [1] * self.count}


class FakeModel:
    max_seq_length = 512
    default_prompt_name = "saved_prompt"
    do_lower_case = False

    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.calls = []
        self.output = None

    def get_sentence_embedding_dimension(self):
        return 384

    def __getitem__(self, index):
        assert index == 0
        return self

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        if self.output is not None:
            return self.output
        rows = []
        for index, _ in enumerate(texts):
            row = [0.0] * 384
            row[index] = 1.0
            rows.append(row)
        return FakeArray(rows)


@pytest.fixture
def setup_backend(monkeypatch):
    # Use an existing workspace directory; the fake loader never reads it.
    directory = Path(__file__).resolve().parents[1]
    model = FakeModel()
    loads = []

    def loader(path, **kwargs):
        loads.append((path, kwargs))
        return model

    monkeypatch.setattr(e5_backend, "_load_model", loader)
    return E5Backend(directory), model, loads, directory


def test_lazy_cpu_local_only_loading_and_reuse(setup_backend):
    backend, model, loads, directory = setup_backend
    assert loads == []
    assert backend.encode([]) == []
    assert loads == []
    assert backend.count_tokens("query: English") == 5
    backend.encode(["passage: English"])
    assert loads == [
        (
            str(directory),
            {
                "device": "cpu",
                "local_files_only": True,
                "trust_remote_code": False,
            },
        )
    ]
    assert model.default_prompt_name is None


@pytest.mark.parametrize("kind", ["relative", "missing", "file", "outside"])
def test_invalid_paths_rejected_before_loading(setup_backend, monkeypatch, kind):
    _, _, loads, directory = setup_backend
    paths = {
        "relative": "intfloat/multilingual-e5-small",
        "missing": directory / "missing-model",
        "file": Path(__file__).resolve(),
        "outside": directory.parent,
    }
    if kind == "missing":
        monkeypatch.setattr(Path, "is_dir", lambda self: False)
    with pytest.raises(ValueError) as error:
        E5Backend(paths[kind])
    assert str(error.value) == (
        "Model directory must be an existing local workspace directory."
    )
    assert loads == []


def test_special_tokens_unicode_prompts_order_and_conversion(setup_backend):
    backend, model, _, _ = setup_backend
    texts = ["query: English  ", "passage: \u0645\u0631\u062d\u0628\u0627\n"]
    vectors = backend.encode(texts)
    assert model.tokenizer.calls == [
        (
            text.strip(),
            {"add_special_tokens": True, "truncation": False, "padding": False},
        )
        for text in texts
    ]
    assert model.calls == [
        (
            texts,
            {
                "device": "cpu",
                "batch_size": 8,
                "normalize_embeddings": True,
                "convert_to_numpy": True,
                "convert_to_tensor": False,
                "show_progress_bar": False,
                "prompt": "",
                "prompt_name": None,
            },
        )
    ]
    assert type(vectors) is list
    assert all(type(row) is list and len(row) == 384 for row in vectors)
    assert all(type(value) is float for row in vectors for value in row)
    assert vectors[0][0] == 1.0
    assert vectors[1][1] == 1.0


@pytest.mark.parametrize("method", ["count_tokens", "encode"])
@pytest.mark.parametrize("count", [512, 513])
def test_token_boundary_including_direct_encode(setup_backend, method, count):
    backend, model, _, _ = setup_backend
    model.tokenizer.count = count
    text = "query: private text"
    argument = text if method == "count_tokens" else [text]
    if count == 512:
        result = getattr(backend, method)(argument)
        if method == "count_tokens":
            assert result == 512
        else:
            assert len(result[0]) == 384
    else:
        with pytest.raises(ValueError, match="512-token") as error:
            getattr(backend, method)(argument)
        assert text not in str(error.value)
        assert model.calls == []


@pytest.mark.parametrize("field", ["model", "tokenizer"])
@pytest.mark.parametrize("limit", [256, None, True])
def test_incompatible_limits_are_not_overridden(setup_backend, field, limit):
    backend, model, _, _ = setup_backend
    if field == "model":
        model.max_seq_length = limit
    else:
        model.tokenizer.model_max_length = limit
    with pytest.raises(EmbeddingError, match="configuration"):
        backend.encode(["query: private"])
    assert model.calls == []
    actual = (
        model.max_seq_length if field == "model" else model.tokenizer.model_max_length
    )
    assert actual == limit


@pytest.mark.parametrize(
    "output", [{}, {"input_ids": []}, {"input_ids": [True]}, {"input_ids": [[1]]}]
)
def test_invalid_tokenizer_output(setup_backend, output):
    backend, model, _, _ = setup_backend
    model.tokenizer.output = output
    with pytest.raises(EmbeddingError, match="token IDs"):
        backend.encode(["query: private"])
    assert model.calls == []


@pytest.mark.parametrize("kind", ["count", "dimension", "nested", "component"])
def test_malformed_encoding_output(setup_backend, kind):
    backend, model, _, _ = setup_backend
    output = FakeArray([[1.0] + [0.0] * 383])
    if kind == "count":
        output.shape = (2, 384)
    elif kind == "dimension":
        output.shape = (1, 383)
    elif kind == "nested":
        output.rows = [1.0] * 384
    else:
        output.rows[0][0] = True
    model.output = output
    with pytest.raises(EmbeddingError, match="invalid output"):
        backend.encode(["query: private"])


@pytest.mark.parametrize("stage", ["load", "tokenize", "encode"])
@pytest.mark.parametrize("failure", [OSError, RuntimeError, ValueError])
def test_safe_operational_errors(setup_backend, monkeypatch, caplog, stage, failure):
    backend, model, _, _ = setup_backend
    private = "private text and local path"

    def fail(*args, **kwargs):
        raise failure(private)

    if stage == "load":
        monkeypatch.setattr(e5_backend, "_load_model", fail)
    elif stage == "tokenize":
        monkeypatch.setattr(FakeTokenizer, "__call__", fail)
    else:
        model.encode = fail
    with pytest.raises(EmbeddingError) as error:
        backend.encode([private])
    expected = {
        "load": "Local E5 model loading failed.",
        "tokenize": "E5 token counting failed.",
        "encode": "E5 encoding failed.",
    }
    assert str(error.value) == expected[stage]
    assert error.value.__suppress_context__ is True
    assert private not in caplog.text


def test_missing_optional_dependency_is_safe(setup_backend, monkeypatch):
    backend, _, _, _ = setup_backend

    def loader(*args, **kwargs):
        raise ImportError("private dependency path")

    monkeypatch.setattr(e5_backend, "_load_model", loader)
    with pytest.raises(EmbeddingError, match="Local E5 model loading failed"):
        backend.count_tokens("query: text")


def test_existing_service_contract(setup_backend):
    backend, model, loads, _ = setup_backend
    service = EmbeddingService(lambda: backend)
    chunk = TextChunk(3, 4, 9, "hello")
    embedded = service.embed_chunks([chunk])[0]
    query = service.embed_query("\u0645\u0631\u062d\u0628\u0627")
    assert embedded.chunk is chunk
    assert type(embedded.embedding) is tuple
    assert len(query) == 384
    assert len(loads) == 1
    assert [call[0] for call in model.calls] == [
        ["passage: hello"],
        ["query: \u0645\u0631\u062d\u0628\u0627"],
    ]


@pytest.mark.parametrize("prefix", ["query: ", "passage: "])
@pytest.mark.parametrize(
    "content",
    ["  English", "English  ", "\tEnglish\n", "\u0645\u0631\u062d\u0628\u0627\n"],
)
@pytest.mark.parametrize("lowercase", [False, True])
def test_preflight_matches_model_preprocessing(
    setup_backend, prefix, content, lowercase
):
    backend, model, _, _ = setup_backend
    model.do_lower_case = lowercase
    original = " \t" + prefix + content + "\n "
    expected = original.strip()
    if lowercase:
        expected = expected.lower()

    class MeasuredTokenizer(FakeTokenizer):
        def __call__(self, text, **kwargs):
            self.calls.append((text, kwargs))
            # A deterministic fake whose count detects unprocessed whitespace.
            return {"input_ids": [0, *map(ord, text), 1]}

    model.tokenizer = MeasuredTokenizer()
    assert backend.count_tokens(original) == len(expected) + 2
    backend.encode([original])
    assert all(text == expected for text, _ in model.tokenizer.calls)
    assert model.calls[0][0] == [original]


@pytest.mark.parametrize("prefix", ["query: ", "passage: "])
@pytest.mark.parametrize("count", [512, 513])
def test_preprocessed_boundary_preserves_limit(setup_backend, prefix, count):
    backend, model, _, _ = setup_backend
    model.tokenizer.count = count
    text = "\n " + prefix + "Boundary content\t "
    if count == 512:
        assert backend.count_tokens(text) == 512
        backend.encode([text])
        assert model.calls[0][0] == [text]
    else:
        with pytest.raises(ValueError, match="512-token"):
            backend.count_tokens(text)
        with pytest.raises(ValueError, match="512-token"):
            backend.encode([text])
        assert model.calls == []
    assert all(value == text.strip() for value, _ in model.tokenizer.calls)


def test_preprocessing_does_not_change_original_chunk(setup_backend):
    backend, model, _, _ = setup_backend
    text = " \tMixed CASE \u0645\u0631\u062d\u0628\u0627\n "
    chunk = TextChunk(4, 12, 12 + len(text), text)
    result = EmbeddingService(lambda: backend).embed_chunks([chunk])[0]
    assert result.chunk is chunk
    assert result.chunk.text == text
    assert (result.chunk.start_char, result.chunk.end_char) == (12, 12 + len(text))
    assert model.calls[0][0] == ["passage: " + text]
