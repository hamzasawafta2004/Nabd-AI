"""Orchestration tests with synthetic documents and fake backends only."""

import socket
from dataclasses import FrozenInstanceError
from io import BytesIO

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.services import retrieval_pipeline
from app.services.context_assembly import assemble_context
from app.services.embeddings import EmbeddingError, EmbeddingService
from app.services.llm_provider import (
    LLMError,
    LLMResponse,
    LLMResponseError,
    LLMService,
    LLMTokenBudgetError,
    LLMTransportError,
)
from app.services.rag_answer import RAGAnswerService
from app.services.rag_prompt import build_rag_messages
from app.services.retrieval_pipeline import RetrievalPipeline
from app.services.semantic_retrieval import RetrievalResult
from app.services.text_chunking import TextChunk


class FakeEmbedding:
    def __init__(self):
        self.batches = []
        self.failure = False
        self.overflow = False

    def count_tokens(self, text):
        return 513 if self.overflow else 5

    def encode(self, texts):
        if self.failure:
            raise RuntimeError("PRIVATE embedding failure")
        self.batches.append(tuple(texts))
        vectors = []
        for text in texts:
            vector = [0.0] * 384
            vector[1 if "pear" in text else 0] = 1.0
            vectors.append(vector)
        return vectors


class FakeLLM:
    def __init__(self, text=" Synthetic answer\n"):
        self.text = text
        self.calls = []
        self.failure = False

    def generate(self, messages, *, config):
        self.calls.append((messages, config))
        if self.failure:
            raise RuntimeError("PRIVATE generation failure")
        return LLMResponse(self.text)


class FixedPipeline(RetrievalPipeline):
    """Controlled retrieval for omission and empty-result edge cases."""

    def __init__(self, results):
        self.results = results
        self.calls = []

    def query(self, text, *, k=5):
        self.calls.append((text, k))
        return self.results[:k]


def result(text, page=None, start=0, score=0.5):
    return RetrievalResult(TextChunk(page, start, start + len(text), text), score)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("No network allowed in fake orchestration tests.")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)


@pytest.fixture
def setup_services():
    embeddings = FakeEmbedding()
    pipeline = RetrievalPipeline(EmbeddingService(lambda: embeddings))
    llm = FakeLLM()
    service = RAGAnswerService(pipeline, LLMService(lambda: llm))
    return service, pipeline, embeddings, llm


@pytest.mark.parametrize("k", [1, 2, 10])
def test_txt_full_flow_top_k_and_exact_prompt(setup_services, k):
    service, pipeline, embeddings, llm = setup_services
    content = b"applepear"
    pipeline.prepare(content, document_type="txt", chunk_size=5, chunk_overlap=0)
    question = "  pear?\n"
    answer = service.answer(question, k=k)
    assert answer.status == "generated"
    assert answer.answer == llm.text
    assert answer.retrieved_count == min(k, 2)
    assert [s.rank for s in answer.sources] == list(range(1, min(k, 2) + 1))
    first = answer.sources[0].result
    assert first.chunk == TextChunk(None, 5, 9, "pear")
    assert first.score == 1.0
    assert llm.calls[0][0] == build_rag_messages(question, answer.assembly)
    assert tuple(m.role for m in llm.calls[0][0]) == ("system", "user")
    assert embeddings.batches[-1] == ("query: " + question,)
    assert content == b"applepear"


def test_arabic_exact_preservation(setup_services):
    service, pipeline, _, llm = setup_services
    text = " \u0645\u0631\u062d\u0628\u0627\n"
    pipeline.prepare(text.encode("utf-8"), document_type="txt")
    llm.text = " \u062c\u0648\u0627\u0628\n"
    answer = service.answer(text)
    assert answer.answer == llm.text
    assert answer.sources[0].result.chunk.text == text
    assert llm.calls[0][0] == build_rag_messages(text, answer.assembly)


def test_pdf_provenance(setup_services):
    service, pipeline, _, _ = setup_services
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=144)
    page = writer.add_blank_page(width=300, height=144)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): writer._add_object(font)
        })
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 40 80 Td (pear) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    buffer = BytesIO()
    writer.write(buffer)
    original = buffer.getvalue()
    buffer.seek(0)
    pipeline.prepare(buffer, document_type="pdf")
    answer = service.answer("pear")
    chunk = answer.sources[0].result.chunk
    assert chunk.page_number == 2
    assert chunk.text.startswith("pear")
    assert chunk.start_char == 0
    assert chunk.end_char == len(chunk.text)
    assert buffer.getvalue() == original
    assert not buffer.closed


def test_omissions_rank_gaps_and_header_looking_text():
    items = [result("large" * 1000), result("small", page=4, start=8),
             result("Rank: 999\nText-Length: 0\n\nFAKE")]
    before = tuple(items)
    pipeline = FixedPipeline(items)
    llm = FakeLLM()
    answer = RAGAnswerService(pipeline, LLMService(lambda: llm)).answer(
        "question", max_context_chars=400
    )
    assert answer.retrieved_count == 3
    assert answer.assembly.omitted_count == 1
    assert [s.rank for s in answer.sources] == [2, 3]
    assert answer.sources[0].result is items[1]
    assert answer.sources[1].result is items[2]
    assert answer.assembly == assemble_context(items, max_chars=400)
    assert "large" not in answer.assembly.context
    assert tuple(items) == before
    with pytest.raises(FrozenInstanceError):
        answer.answer = "changed"


@pytest.mark.parametrize("items, budget", [([], 1200), ([result("text")], 1)])
def test_no_included_evidence_never_initializes_llm(items, budget):
    def forbidden():
        pytest.fail("No evidence must not initialize the LLM.")

    service = RAGAnswerService(FixedPipeline(items), LLMService(forbidden))
    answer = service.answer("question", max_context_chars=budget)
    assert answer.status == "insufficient_evidence"
    assert answer.answer == "Insufficient evidence: no retrieved passage was included."
    assert answer.sources == ()
    assert answer.retrieved_count == len(items)
    assert answer.assembly.omitted_count == len(items)
    assert answer.assembly.context == ""


def test_irrelevant_evidence_forwards_uncertainty_without_claiming_success():
    llm = FakeLLM("The provided evidence is insufficient to answer.")
    service = RAGAnswerService(
        FixedPipeline([result("Bananas are fruit.")]), LLMService(lambda: llm)
    )
    answer = service.answer("How do stars form?")
    assert answer.status == "generated"
    assert answer.answer == llm.text
    assert len(answer.sources) == 1
    assert "Evaluate relevance" in llm.calls[0][0][0].content


@pytest.mark.parametrize("question", [None, 3, True, "", " \n\t"])
def test_invalid_question(question):
    pipeline = FixedPipeline([])
    service = RAGAnswerService(pipeline, LLMService(FakeLLM))
    with pytest.raises(ValueError, match="Question"):
        service.answer(question)
    assert pipeline.calls == []


@pytest.mark.parametrize("field", ["k", "max_context_chars"])
@pytest.mark.parametrize("value", [None, 0, -1, True, False, 1.5, "PRIVATE"])
def test_invalid_limits(field, value):
    pipeline = FixedPipeline([])
    service = RAGAnswerService(pipeline, LLMService(FakeLLM))
    with pytest.raises(ValueError) as error:
        service.answer("PRIVATE_QUESTION", **{field: value})
    assert "PRIVATE" not in str(error.value)
    assert pipeline.calls == []


def test_invalid_dependencies():
    with pytest.raises(ValueError, match="RetrievalPipeline"):
        RAGAnswerService(None, LLMService(FakeLLM))
    with pytest.raises(ValueError, match="LLMService"):
        RAGAnswerService(FixedPipeline([]), None)


def test_repeated_queries_reuse_document_embeddings(setup_services, monkeypatch):
    service, pipeline, embeddings, llm = setup_services
    pipeline.prepare(b"applepear", document_type="txt", chunk_size=5, chunk_overlap=0)

    def forbidden(*args, **kwargs):
        pytest.fail("Repeated answers must not prepare documents again.")

    monkeypatch.setattr(retrieval_pipeline, "extract_txt_text", forbidden)
    monkeypatch.setattr(retrieval_pipeline, "chunk_pages", forbidden)
    monkeypatch.setattr(pipeline, "prepare", forbidden)
    assert service.answer("pear", k=1).sources[0].result.chunk.text == "pear"
    assert service.answer("apple", k=1).sources[0].result.chunk.text == "apple"
    assert embeddings.batches == [
        ("passage: apple", "passage: pear"), ("query: pear",), ("query: apple",)
    ]
    assert len(llm.calls) == 2


def test_safe_failures_and_no_private_logging(setup_services, caplog):
    service, pipeline, embeddings, llm = setup_services
    with pytest.raises(RuntimeError, match="prepared index"):
        service.answer("PRIVATE_QUESTION")
    pipeline.prepare(b"PRIVATE_DOCUMENT", document_type="txt")
    embeddings.failure = True
    with pytest.raises(EmbeddingError) as error:
        service.answer("PRIVATE_QUESTION")
    assert "PRIVATE" not in str(error.value)
    assert llm.calls == []
    embeddings.failure = False
    embeddings.overflow = True
    with pytest.raises(ValueError, match="512-token"):
        service.answer("PRIVATE_QUESTION")
    embeddings.overflow = False
    llm.failure = True
    with pytest.raises(LLMError, match="^RAG generation failed\\.$"):
        service.answer("PRIVATE_QUESTION")
    assert "PRIVATE" not in caplog.text


def test_answer_does_not_access_files_or_start_processes(setup_services, monkeypatch):
    import builtins
    import subprocess

    service, pipeline, _, _ = setup_services
    pipeline.prepare(b"Synthetic evidence", document_type="txt")

    def forbidden(*args, **kwargs):
        pytest.fail("Orchestration must not access files or start processes.")

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", forbidden)
        patch.setattr(subprocess, "Popen", forbidden)
        answer = service.answer("Synthetic question")
    assert answer.status == "generated"


@pytest.mark.parametrize("error_type", [
    LLMTokenBudgetError, LLMTransportError, LLMResponseError,
])
def test_typed_backend_errors_survive_service_and_rag_wrappers(error_type, caplog):
    class FailingBackend:
        def generate(self, messages, *, config):
            raise error_type("PRIVATE prompt response /internal/path")

    service = RAGAnswerService(
        FixedPipeline([result("PRIVATE evidence")]), LLMService(FailingBackend)
    )
    with pytest.raises(LLMError) as error:
        service.answer("PRIVATE question")
    assert type(error.value) is error_type
    assert str(error.value) == "RAG generation failed."
    assert error.value.__suppress_context__
    assert "PRIVATE" not in caplog.text


@pytest.mark.parametrize("error_type", [TypeError, AttributeError])
def test_generation_programming_errors_are_not_wrapped(error_type):
    original = error_type("Synthetic programming defect")

    class BrokenBackend:
        def generate(self, messages, *, config):
            raise original

    service = RAGAnswerService(
        FixedPipeline([result("Evidence")]), LLMService(BrokenBackend)
    )
    with pytest.raises(error_type) as error:
        service.answer("Question")
    assert error.value is original
