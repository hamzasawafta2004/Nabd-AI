"""Opt-in offline checks for the approved multilingual-e5-small snapshot.

Set NABD_RUN_E5_INTEGRATION=1 and NABD_E5_MODEL_DIR to an absolute local
directory containing revision fd1525a9fd15316a2d503bf26ab031a61d056e98.
File presence is checked here; revision integrity is a download-time check.
"""

import importlib
import math
import os
import socket
from pathlib import Path
from time import perf_counter

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("NABD_RUN_E5_INTEGRATION") != "1",
    reason="Set NABD_RUN_E5_INTEGRATION=1 to enable local E5 verification.",
)


def _token_ids(model, text):
    # Independently mirror the installed Transformer.tokenize preprocessing.
    # Do not use adapter preprocessing or the truncating model.tokenize here.
    prepared = text.strip()
    if model[0].do_lower_case:
        prepared = prepared.lower()
    return model.tokenizer(
        prepared, add_special_tokens=True, truncation=False, padding=False
    )["input_ids"]


def _boundary_texts(model, prefix):
    # A repeated word may add multiple subword tokens and skip a boundary.
    # Try a fixed set of English words, measuring their increment in context.
    # At most four tokenizations per candidate; verify full texts independently.
    for word in ("the", "a", "cat", "dog", "test", "book"):
        first = len(_token_ids(model, prefix + word))
        second = len(_token_ids(model, prefix + word + " " + word))
        if second - first != 1 or not 1 <= first <= 512:
            continue
        accepted = prefix + " ".join([word] * (1 + 512 - first))
        rejected = accepted + " " + word
        if (
            len(_token_ids(model, accepted)) == 512
            and len(_token_ids(model, rejected)) == 513
        ):
            return accepted, rejected
    pytest.fail("Could not construct measured 512/513-token E5 fixtures.")


def _assert_vector(vector):
    assert type(vector) is tuple
    assert len(vector) == 384
    assert all(type(value) is float and math.isfinite(value) for value in vector)
    assert math.isclose(math.hypot(*vector), 1.0, rel_tol=1e-5, abs_tol=1e-6)


def test_local_cpu_e5_integration(monkeypatch, record_property):
    workspace = Path(__file__).resolve().parents[1]
    supplied = os.environ.get("NABD_E5_MODEL_DIR")
    if not supplied or not Path(supplied).is_absolute():
        pytest.fail("NABD_E5_MODEL_DIR must be an absolute local directory.")
    directory = Path(supplied).resolve()
    if not directory.is_relative_to(workspace) or not directory.is_dir():
        pytest.fail("E5 model directory must exist inside the workspace.")
    required = (
        "model.safetensors",
        "config.json",
        "modules.json",
        "sentence_bert_config.json",
        "1_Pooling/config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "sentencepiece.bpe.model",
    )
    for name in required:
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or not path.is_file():
            pytest.fail("Required local E5 model files are missing or invalid.")

    # All environment and socket patches are restored by pytest after the test.
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("HF_HOME", str(workspace / "models" / ".hf-home"))

    def deny_network(*args, **kwargs):
        pytest.fail("Network access attempted during offline E5 verification.")

    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)

    # No optional ML imports occur during ordinary test collection.
    try:
        torch = importlib.import_module("torch")
        importlib.import_module("sentence_transformers")
    except (ImportError, OSError, RuntimeError):
        pytest.fail("Approved E5 dependencies are missing or cannot be imported.")
    assert torch.version.cuda is None, "A CPU-only PyTorch build is required."

    from app.services import e5_backend
    from app.services.embeddings import EmbeddingService
    from app.services.text_chunking import TextChunk

    original_loader = e5_backend._load_model
    loaded = []

    def checked_loader(path, **kwargs):
        assert Path(path) == directory
        assert kwargs == {
            "device": "cpu",
            "local_files_only": True,
            "trust_remote_code": False,
        }
        model = original_loader(path, **kwargs)
        loaded.append(model)
        return model

    monkeypatch.setattr(e5_backend, "_load_model", checked_loader)
    backend = e5_backend.E5Backend(directory)
    service = EmbeddingService(lambda: backend)
    start = perf_counter()
    backend.count_tokens("query: initial local check")
    record_property("e5_load_seconds", perf_counter() - start)
    assert len(loaded) == 1
    model = loaded[0]
    assert model.device.type == "cpu"
    assert all(parameter.device.type == "cpu" for parameter in model.parameters())
    assert model.max_seq_length == 512
    assert model.tokenizer.model_max_length == 512

    original_tokenize = model.tokenize
    observed = []

    def checked_tokenize(texts, **kwargs):
        features = original_tokenize(texts, **kwargs)
        for index, text in enumerate(texts):
            expected = _token_ids(model, text)
            actual = features["input_ids"][index][
                features["attention_mask"][index].bool()
            ].tolist()
            assert actual == expected, "Encoding tokenization differs from preflight."
            # Compare every token against an independent, untruncated sequence,
            # so dropping content-bearing tokens cannot satisfy this assertion.
            assert backend.count_tokens(text) == len(expected)
            assert len(expected) <= 512
            observed.append(text)
        return features

    monkeypatch.setattr(model, "tokenize", checked_tokenize)
    arabic = "\u0645\u0631\u062d\u0628\u0627 \u0628\u0646\u0628\u0636"
    samples = ["  Local English document. \n", " \t" + arabic + " \n"]
    chunks = [
        TextChunk(index + 1, 7, 7 + len(text), text)
        for index, text in enumerate(samples)
    ]
    start = perf_counter()
    results = service.embed_chunks(chunks)
    for chunk, result in zip(chunks, results, strict=True):
        assert result.chunk is chunk
        _assert_vector(result.embedding)
    for text in samples:
        _assert_vector(service.embed_query(text))
    record_property("e5_sample_inference_seconds", perf_counter() - start)
    assert sorted(observed) == sorted(
        [prefix + text for prefix in ("passage: ", "query: ") for text in samples]
    )

    for prefix in ("query: ", "passage: "):
        accepted, rejected = _boundary_texts(model, prefix)
        assert backend.count_tokens(accepted) == 512
        assert len(backend.encode([accepted])[0]) == 384
        # Also exercise whitespace at the model's exact encoding boundary.
        surrounded = " \t" + accepted + "\n "
        if len(_token_ids(model, surrounded)) != 512:
            pytest.fail("Whitespace changed the measured E5 boundary fixture.")
        backend.encode([surrounded])
        before = len(observed)
        for oversized in (rejected, " \t" + rejected + "\n "):
            assert len(_token_ids(model, oversized)) == 513
            with pytest.raises(ValueError, match="512-token"):
                backend.count_tokens(oversized)
            with pytest.raises(ValueError, match="512-token"):
                backend.encode([oversized])
        assert len(observed) == before
    assert len(loaded) == 1
    assert model.max_seq_length == 512
