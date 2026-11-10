"""Opt-in, offline real-E5 retrieval and context assembly verification.

Set NABD_RUN_E5_INTEGRATION=1 and NABD_E5_MODEL_DIR to the absolute local
directory for model revision fd1525a9fd15316a2d503bf26ab031a61d056e98.
File presence is checked here; revision integrity is verified separately.
"""

import importlib
import math
import os
import socket
from io import BytesIO
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("NABD_RUN_E5_INTEGRATION") != "1",
    reason="Set NABD_RUN_E5_INTEGRATION=1 to enable local E5 verification.",
)


def _text_pdf():
    """Build two small synthetic text pages without another dependency."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    for text in ("A telescope observes distant stars.", "A recipe uses ripe pears."):
        page = writer.add_blank_page(width=300, height=144)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): writer._add_object(font)}
                )
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 40 80 Td ({text}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def _assert_vector(vector):
    assert len(vector) == 384
    assert all(math.isfinite(value) for value in vector)
    assert math.isclose(math.hypot(*vector), 1.0, rel_tol=1e-5, abs_tol=1e-6)


def _assert_context(results, assembly):
    """Read length-framed passages and compare each complete source chunk."""
    assert assembly.used_chars == len(assembly.context) <= 4000
    assert assembly.included_count == len(results)
    assert assembly.omitted_count == 0
    remaining = assembly.context
    for rank, result in enumerate(results, start=1):
        header, remaining = remaining.split("\n\n", maxsplit=1)
        chunk = result.chunk
        page = "N/A" if chunk.page_number is None else str(chunk.page_number)
        assert header.splitlines() == [
            f"Rank: {rank}",
            f"Similarity: {result.score:.6f}",
            f"Page: {page}",
            f"Start: {chunk.start_char}",
            f"End: {chunk.end_char}",
            f"Text-Length: {len(chunk.text)}",
        ]
        assert remaining[:len(chunk.text)] == chunk.text
        remaining = remaining[len(chunk.text):]
        assert remaining.startswith("\n")
        remaining = remaining[1:]
    assert remaining == ""


def test_real_local_rag_retrieval_and_context(monkeypatch):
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

    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("HF_HOME", str(workspace / "models" / ".hf-home"))

    def deny_network(*args, **kwargs):
        pytest.fail("Network access attempted during offline verification.")

    monkeypatch.setattr(socket, "create_connection", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)

    try:
        torch = importlib.import_module("torch")
        importlib.import_module("sentence_transformers")
    except (ImportError, OSError, RuntimeError):
        pytest.fail("Approved E5 dependencies are missing or cannot be imported.")
    assert torch.version.cuda is None, "A CPU-only PyTorch build is required."

    from app.services import e5_backend
    from app.services.context_assembly import assemble_context
    from app.services.document_extraction import NoExtractableTextError
    from app.services.embeddings import EmbeddingService
    from app.services.retrieval_pipeline import RetrievalPipeline
    from app.services.semantic_retrieval import RetrievalResult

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
    original_encode = backend.encode
    encoded_batches = []

    def checked_encode(texts):
        # Delegate every vector to the real backend and inspect its output.
        vectors = original_encode(texts)
        assert len(vectors) == len(texts)
        for vector in vectors:
            _assert_vector(vector)
        encoded_batches.append(tuple(texts))
        return vectors

    monkeypatch.setattr(backend, "encode", checked_encode)
    pipeline = RetrievalPipeline(EmbeddingService(lambda: backend))

    documents = [
        (
            "Telescopes observe distant stars and planets.",
            "Cooking recipes combine fruit, flour, and spices.",
            "How are stars observed?",
        ),
        (
            "\u062a\u0631\u0635\u062f \u0627\u0644\u0645\u0631\u0627\u0635\u062f "
            "\u0627\u0644\u0646\u062c\u0648\u0645 \u0641\u064a "
            "\u0627\u0644\u0633\u0645\u0627\u0621.",
            "\u062a\u062d\u062a\u0648\u064a \u0648\u0635\u0641\u0629 "
            "\u0627\u0644\u0637\u0639\u0627\u0645 \u0639\u0644\u0649 "
            "\u0627\u0644\u0641\u0648\u0627\u0643\u0647 "
            "\u0648\u0627\u0644\u062f\u0642\u064a\u0642.",
            "\u0643\u064a\u0641 \u0646\u0631\u0635\u062f "
            "\u0627\u0644\u0646\u062c\u0648\u0645\u061f",
        ),
    ]
    for first, second, query in documents:
        width = max(len(first), len(second)) + 4
        text = first.ljust(width) + second.ljust(width)
        prior = len(encoded_batches)
        pipeline.prepare(
            text.encode("utf-8"), document_type="txt", chunk_size=width, chunk_overlap=0
        )
        document_batches = encoded_batches[prior:]
        assert len(document_batches) == 1
        assert document_batches[0] == (
            "passage: " + text[:width], "passage: " + text[width:]
        )
        before_queries = len(encoded_batches)
        results = pipeline.query(query, k=2)
        repeated = pipeline.query(query, k=2)
        assert repeated == results
        assert len(encoded_batches) == before_queries + 2
        assert encoded_batches[before_queries:] == [("query: " + query,)] * 2
        assert len(results) == 2
        assert all(isinstance(item, RetrievalResult) for item in results)
        assert all(
            math.isfinite(item.score) and -1 <= item.score <= 1 for item in results
        )
        assert results[0].score >= results[1].score
        assert {item.chunk.text for item in results} == {text[:width], text[width:]}
        for item in results:
            chunk = item.chunk
            assert chunk.page_number is None
            assert chunk.text == text[chunk.start_char:chunk.end_char]
        _assert_context(results, assemble_context(results, max_chars=4000))

    assert len(loaded) == 1
    assert loaded[0].device.type == "cpu"
    assert all(parameter.device.type == "cpu" for parameter in loaded[0].parameters())
    assert loaded[0].get_sentence_embedding_dimension() == 384

    pdf = BytesIO(_text_pdf())
    pipeline.prepare(pdf, document_type="pdf")
    assert not pdf.closed
    pdf_results = pipeline.query("stars and telescopes", k=2)
    assert len(pdf_results) == 2
    assert {item.chunk.page_number for item in pdf_results} == {1, 2}
    for item in pdf_results:
        expected = "telescope" if item.chunk.page_number == 1 else "recipe"
        assert expected in item.chunk.text
        assert item.chunk.start_char == 0
        assert item.chunk.end_char == len(item.chunk.text)
        assert math.isfinite(item.score) and -1 <= item.score <= 1
    _assert_context(pdf_results, assemble_context(pdf_results, max_chars=4000))

    with pytest.raises(NoExtractableTextError):
        pipeline.prepare(b" \t\n", document_type="txt")
    with pytest.raises(ValueError, match="nonblank"):
        pipeline.query(" \t")

    # Independently measure an oversized synthetic input before attempting it.
    oversized = "hello " * 1200
    model = loaded[0]
    prefixed = ("passage: " + oversized).strip()
    if model[0].do_lower_case:
        prefixed = prefixed.lower()
    token_ids = model.tokenizer(
        prefixed, add_special_tokens=True, truncation=False, padding=False
    )["input_ids"]
    assert len(token_ids) > 512
    before = len(encoded_batches)
    with pytest.raises(ValueError, match="512-token"):
        pipeline.prepare(
            oversized.encode("utf-8"),
            document_type="txt",
            chunk_size=len(oversized),
            chunk_overlap=0,
        )
    assert len(encoded_batches) == before
