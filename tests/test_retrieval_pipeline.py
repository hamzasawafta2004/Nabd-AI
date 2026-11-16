from io import BytesIO

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.services import retrieval_pipeline
from app.services.document_extraction import (
    DocumentExtractionError,
    DocumentLimitError,
    NoExtractableTextError,
)
from app.services.embeddings import EmbeddingError, EmbeddingService
from app.services.retrieval_pipeline import RetrievalPipeline


def _vector(index):
    result = [0.0] * 384
    result[index] = 1.0
    return result


class FakeBackend:
    def __init__(self):
        self.counted = []
        self.batches = []
        self.overflow = False
        self.fail = False

    def count_tokens(self, text):
        self.counted.append(text)
        return 513 if self.overflow else 5

    def encode(self, texts):
        self.batches.append(list(texts))
        if self.fail:
            raise RuntimeError("private backend detail")
        return [_vector(1 if "pear" in text.lower() else 0) for text in texts]


@pytest.fixture
def setup_pipeline():
    backend = FakeBackend()
    service = EmbeddingService(lambda: backend)
    return RetrievalPipeline(service), backend


def _make_pdf(page_texts):
    """Create tiny text pages with the same pypdf approach as extraction tests."""
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=300, height=144)
        if text is None:
            continue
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


def test_txt_end_to_end_top_k_and_source_offsets(setup_pipeline):
    pipeline, backend = setup_pipeline
    content = b"applepear"
    pipeline.prepare(content, document_type="txt", chunk_size=5, chunk_overlap=0)
    results = pipeline.query("pear", k=2)

    assert content == b"applepear"
    assert [result.chunk.text for result in results] == ["pear", "apple"]
    assert [result.score for result in results] == pytest.approx([1, 0])
    assert results[0].chunk.page_number is None
    assert (results[0].chunk.start_char, results[0].chunk.end_char) == (5, 9)
    assert backend.batches == [["passage: apple", "passage: pear"], ["query: pear"]]


def test_pdf_page_provenance_and_caller_owned_stream(setup_pipeline):
    pipeline, _ = setup_pipeline
    content = _make_pdf(["apple", None, "pear"])
    source = BytesIO(content)
    pipeline.prepare(source, document_type="pdf")
    results = pipeline.query("pear", k=2)

    assert not source.closed
    assert source.getvalue() == content
    assert [result.chunk.page_number for result in results] == [3, 1]
    assert results[0].chunk.text.startswith("pear")
    assert results[0].chunk.start_char == 0
    assert results[0].chunk.end_char == len(results[0].chunk.text)


def test_repeated_queries_reuse_prepared_index(setup_pipeline, monkeypatch):
    pipeline, backend = setup_pipeline
    calls = []
    original_extract = retrieval_pipeline.extract_txt_text
    original_chunk = retrieval_pipeline.chunk_pages

    def extract(content):
        calls.append("extract")
        return original_extract(content)

    def chunk(*args, **kwargs):
        calls.append("chunk")
        return original_chunk(*args, **kwargs)

    monkeypatch.setattr(retrieval_pipeline, "extract_txt_text", extract)
    monkeypatch.setattr(retrieval_pipeline, "chunk_pages", chunk)
    pipeline.prepare(b"applepear", document_type="txt", chunk_size=5, chunk_overlap=0)
    first = pipeline.query("pear", k=1)
    second = pipeline.query("apple", k=1)
    assert first[0].chunk.text == "pear"
    assert second[0].chunk.text == "apple"
    assert calls == ["extract", "chunk"]
    assert backend.batches == [
        ["passage: apple", "passage: pear"], ["query: pear"], ["query: apple"]
    ]


def test_query_before_prepare_and_independent_instances(setup_pipeline):
    pipeline, _ = setup_pipeline
    other = RetrievalPipeline(EmbeddingService(FakeBackend))
    pipeline.prepare(b"apple", document_type="txt")
    with pytest.raises(RuntimeError, match="No document"):
        other.query("apple")
    assert pipeline.query("apple")[0].chunk.text == "apple"


@pytest.mark.parametrize("content", [b"", b" \t\r\n"])
def test_empty_txt_fails_before_backend_loading(content):
    def factory():
        pytest.fail("Backend must not load")

    pipeline = RetrievalPipeline(EmbeddingService(factory))
    with pytest.raises(NoExtractableTextError):
        pipeline.prepare(content, document_type="txt")


@pytest.mark.parametrize(
    "source, kind",
    [("text", "txt"), (bytearray(b"text"), "txt"), (b"pdf", "pdf"), (b"x", "doc")],
)
def test_invalid_source_and_document_type(setup_pipeline, source, kind):
    pipeline, backend = setup_pipeline
    with pytest.raises(ValueError):
        pipeline.prepare(source, document_type=kind)
    assert backend.batches == []


def test_invalid_service_rejected():
    with pytest.raises(ValueError, match="EmbeddingService"):
        RetrievalPipeline(None)


@pytest.mark.parametrize("size, overlap", [(0, 0), (5, 5), (True, 0)])
def test_invalid_chunk_configuration_does_not_embed(setup_pipeline, size, overlap):
    pipeline, backend = setup_pipeline
    with pytest.raises(ValueError):
        pipeline.prepare(
            b"private", document_type="txt", chunk_size=size, chunk_overlap=overlap
        )
    assert backend.batches == []


@pytest.mark.parametrize("query", ["", " \t\n", None, 3])
def test_invalid_query_does_not_call_backend(setup_pipeline, query):
    pipeline, backend = setup_pipeline
    pipeline.prepare(b"private", document_type="txt")
    before = len(backend.batches)
    with pytest.raises(ValueError, match="nonblank"):
        pipeline.query(query)
    assert len(backend.batches) == before


@pytest.mark.parametrize("k", [0, -1, True, False, 1.5, None])
def test_invalid_k_does_not_call_backend(setup_pipeline, k):
    pipeline, backend = setup_pipeline
    pipeline.prepare(b"private", document_type="txt")
    before = len(backend.batches)
    with pytest.raises(ValueError, match="k must"):
        pipeline.query("query", k=k)
    assert len(backend.batches) == before


def test_extraction_errors_do_not_expose_document(setup_pipeline):
    pipeline, backend = setup_pipeline
    with pytest.raises(DocumentExtractionError) as error:
        pipeline.prepare(b"PRIVATE_DOCUMENT\xff", document_type="txt")
    assert "PRIVATE_DOCUMENT" not in str(error.value)
    with pytest.raises(DocumentExtractionError) as error:
        pipeline.prepare(BytesIO(b"PRIVATE_DOCUMENT invalid"), document_type="pdf")
    assert "PRIVATE_DOCUMENT" not in str(error.value)
    assert backend.batches == []


def test_blank_pdf_fails_safely(setup_pipeline):
    pipeline, backend = setup_pipeline
    with pytest.raises(NoExtractableTextError):
        pipeline.prepare(BytesIO(_make_pdf([None])), document_type="pdf")
    assert backend.batches == []


def test_overflow_fails_without_inference_or_replacing_index(setup_pipeline):
    pipeline, backend = setup_pipeline
    pipeline.prepare(b"apple", document_type="txt")
    before = len(backend.batches)
    backend.overflow = True
    with pytest.raises(ValueError, match="512-token") as error:
        pipeline.prepare(b"PRIVATE_DOCUMENT", document_type="txt")
    assert "PRIVATE_DOCUMENT" not in str(error.value)
    assert len(backend.batches) == before
    backend.overflow = False
    assert pipeline.query("apple")[0].chunk.text == "apple"


def test_query_overflow_does_not_encode_or_leak_input(setup_pipeline):
    pipeline, backend = setup_pipeline
    pipeline.prepare(b"apple", document_type="txt")
    before = len(backend.batches)
    backend.overflow = True
    with pytest.raises(ValueError, match="512-token") as error:
        pipeline.query("PRIVATE_QUERY")
    assert "PRIVATE_QUERY" not in str(error.value)
    assert len(backend.batches) == before


def test_embedding_failures_are_safe_and_failed_rebuild_is_atomic(setup_pipeline):
    pipeline, backend = setup_pipeline
    pipeline.prepare(b"apple", document_type="txt")
    backend.fail = True
    with pytest.raises(EmbeddingError) as error:
        pipeline.prepare(b"PRIVATE_DOCUMENT", document_type="txt")
    assert "PRIVATE_DOCUMENT" not in str(error.value)
    assert "private backend detail" not in str(error.value)
    with pytest.raises(EmbeddingError) as error:
        pipeline.query("PRIVATE_QUERY")
    assert "PRIVATE_QUERY" not in str(error.value)
    assert "private backend detail" not in str(error.value)
    backend.fail = False
    assert pipeline.query("apple")[0].chunk.text == "apple"


@pytest.mark.parametrize("name", [
    "max_input_bytes", "max_pdf_pages", "max_extracted_chars", "max_chunks",
])
@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, "1"])
def test_invalid_preparation_limits_before_extraction(name, value, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Extraction must not begin.")

    monkeypatch.setattr(retrieval_pipeline, "extract_txt_text", forbidden)
    pipeline = RetrievalPipeline(EmbeddingService(FakeBackend))
    with pytest.raises(ValueError, match=name):
        pipeline.prepare(b"private", document_type="txt", **{name: value})


@pytest.mark.parametrize("limits", [
    {"max_input_bytes": 2},
    {"max_extracted_chars": 2},
    {"max_chunks": 1, "chunk_size": 2, "chunk_overlap": 0},
])
def test_limits_preserve_previous_index_and_do_not_embed(setup_pipeline, limits):
    pipeline, backend = setup_pipeline
    pipeline.prepare(b"apple", document_type="txt")
    before = len(backend.batches)
    with pytest.raises(DocumentLimitError) as error:
        pipeline.prepare(b"PRIVATE", document_type="txt", **limits)
    assert "PRIVATE" not in str(error.value)
    assert len(backend.batches) == before
    assert pipeline.query("apple")[0].chunk.text == "apple"


def test_bounded_pdf_preserves_index_and_stream_on_page_limit(setup_pipeline):
    pipeline, backend = setup_pipeline
    pipeline.prepare(b"apple", document_type="txt")
    before = len(backend.batches)
    content = _make_pdf(["first", "second"])
    source = BytesIO(content)
    with pytest.raises(DocumentLimitError, match="page limit"):
        pipeline.prepare(source, document_type="pdf", max_input_bytes=len(content),
                         max_pdf_pages=1)
    assert len(backend.batches) == before
    assert not source.closed and source.getvalue() == content
    assert pipeline.query("apple")[0].chunk.text == "apple"


def test_bounded_txt_preparation_preserves_unicode_offsets(setup_pipeline):
    pipeline, _ = setup_pipeline
    text = "\u0645\u0631\u062d\u0628\u0627"
    content = text.encode("utf-8")
    pipeline.prepare(content, document_type="txt", max_input_bytes=len(content),
                     max_extracted_chars=len(text), max_chunks=1)
    chunk = pipeline.query("question")[0].chunk
    assert (chunk.text, chunk.page_number, chunk.start_char, chunk.end_char) == (
        text, None, 0, len(text)
    )
