"""Grounded API tests with deterministic offline embedding and LLM fakes."""

import asyncio
import threading

import pytest
from fastapi.testclient import TestClient

from app.core.bounded_worker import WorkerBusyError
from app.core.resources import LLMConfigurationError
from app.main import create_app
from app.services.document_registry import DocumentRegistry
from app.services.embeddings import EmbeddingService
from app.services.llm_provider import (
    LLMResponse,
    LLMService,
    LLMTokenBudgetError,
    LLMTransportError,
)


class FakeEmbedding:
    def __init__(self):
        self.calls = []

    def count_tokens(self, text):
        return 4

    def encode(self, texts):
        self.calls.extend(texts)
        return [[1.0] + [0.0] * 383 for _ in texts]


class FakeLLM:
    def generate(self, messages, *, config):
        return LLMResponse("Synthetic answer")


def setup_app(*, configure_llm=True):
    app = create_app()
    backend = FakeEmbedding()
    app.state.resources.configure_embedding_service(EmbeddingService(lambda: backend))
    if configure_llm:
        app.state.resources.configure_llm_service(LLMService(FakeLLM))
    return app, backend


def make_document(client):
    token = client.post("/v1/sessions").json()["session_token"]
    result = client.post("/v1/documents", content=b"Synthetic evidence.", headers={
        "X-Nabd-Session": token, "Content-Type": "text/plain; charset=utf-8",
    })
    assert result.status_code == 201
    return token, result.json()["document_id"]


def chat(client, token, document_id, message="Question?"):
    return client.post("/v1/chat", headers={"X-Nabd-Session": token},
                       json={"document_id": document_id, "message": message})


def test_complete_fake_rag_api_workflow_and_session_isolation():
    app, backend = setup_app()
    document_text = "Synthetic evidence about the project."
    question = "What is the document about?"
    with TestClient(app) as client:
        session_response = client.post("/v1/sessions")
        assert session_response.status_code == 201
        token = session_response.json()["session_token"]
        assert len(token) == 43

        upload = client.post(
            "/v1/documents",
            content=document_text.encode("utf-8"),
            headers={
                "X-Nabd-Session": token,
                "Content-Type": "text/plain; charset=utf-8",
            },
        )
        assert upload.status_code == 201
        document_id = upload.json()["document_id"]
        assert len(document_id) == 43
        assert backend.calls == ["passage: " + document_text]

        answer = chat(client, token, document_id, question)
        assert answer.status_code == 200
        assert answer.json() == {
            "status": "generated",
            "answer": "Synthetic answer",
            "sources": [{
                "rank": 1,
                "page_number": None,
                "start_char": 0,
                "end_char": len(document_text),
            }],
        }
        assert backend.calls == ["passage: " + document_text, "query: " + question]

        other_response = client.post("/v1/sessions")
        assert other_response.status_code == 201
        other_token = other_response.json()["session_token"]
        foreign = chat(client, other_token, document_id, question)
        assert foreign.status_code == 404
        assert foreign.json() == {"detail": "Document not found."}

        deleted = client.delete(
            f"/v1/documents/{document_id}", headers={"X-Nabd-Session": token}
        )
        assert deleted.status_code == 204
        missing = chat(client, token, document_id, question)
        assert missing.status_code == 404
        assert missing.json() == foreign.json()
        for response in (foreign, missing):
            assert token not in response.text and other_token not in response.text
            assert document_id not in response.text
            assert "Traceback" not in response.text and "path" not in response.text
        assert backend.calls == ["passage: " + document_text, "query: " + question]


def test_session_upload_chat_and_provenance_without_reembedding():
    app, backend = setup_app()
    with TestClient(app) as client:
        token, document_id = make_document(client)
        response = chat(client, token, document_id)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        assert response.json() == {
            "status": "generated", "answer": "Synthetic answer",
            "sources": [{"rank": 1, "page_number": None,
                         "start_char": 0, "end_char": len("Synthetic evidence.")}],
        }
        assert sum(text.startswith("passage: ") for text in backend.calls) == 1
        assert len([text for text in backend.calls if text.startswith("query: ")]) == 1
        assert chat(client, token, document_id).status_code == 200
        assert sum(text.startswith("passage: ") for text in backend.calls) == 1
        assert client.post("/chat", json={"message": "hello"}).status_code == 503


def test_chat_context_budget_and_prompt_provenance(monkeypatch):
    from app.services import rag_answer

    captured = []
    original_assemble = rag_answer.assemble_context

    def capture_assembly(results, *, max_chars):
        assembly = original_assemble(results, max_chars=max_chars)
        captured.append((results, max_chars, assembly))
        return assembly

    class CapturingLLM:
        def __init__(self):
            self.messages = None

        def generate(self, messages, *, config):
            self.messages = messages
            return LLMResponse("Synthetic answer")

    monkeypatch.setattr(rag_answer, "assemble_context", capture_assembly)
    app, _ = setup_app(configure_llm=False)
    backend = CapturingLLM()
    llm = LLMService(lambda: backend)
    app.state.resources.configure_llm_service(llm)
    content = "a" * 800 + "b" * 800 + "c" * 600
    with TestClient(app) as client:
        token = client.post("/v1/sessions").json()["session_token"]
        upload = client.post(
            "/v1/documents", content=content.encode(),
            headers={"X-Nabd-Session": token, "Content-Type": "text/plain"},
        )
        assert upload.status_code == 201
        document_id = upload.json()["document_id"]
        response = chat(client, token, document_id)
        assert response.status_code == 200
        results, budget, assembly = captured[-1]
        assert budget == 3000
        assert assembly.included_count > 1
        assert backend.messages is not None
        assert backend.messages[1].content.endswith(assembly.context)

        offset = 0
        provenance = []
        while offset < len(assembly.context):
            header_end = assembly.context.index("\n\n", offset)
            header = assembly.context[offset:header_end].splitlines()
            rank = int(header[0].removeprefix("Rank: "))
            size = int(header[-1].removeprefix("Text-Length: "))
            chunk = results[rank - 1].chunk
            start = header_end + 2
            assert assembly.context[start:start + size] == chunk.text
            assert size == len(chunk.text)
            assert assembly.context[start + size] == "\n"
            provenance.append({
                "rank": rank, "page_number": chunk.page_number,
                "start_char": chunk.start_char, "end_char": chunk.end_char,
            })
            offset = start + size + 1
        assert response.json()["sources"] == provenance

        with app.state.resources.registry.lease(token, document_id) as pipeline:
            default = rag_answer.RAGAnswerService(pipeline, llm).answer("Question?")
        assert captured[-1][1] == 1200
        assert default.assembly.included_count < assembly.included_count


def test_chat_token_budget_failure_is_generic():
    class OverBudgetLLM:
        def generate(self, messages, *, config):
            raise LLMTokenBudgetError("PRIVATE internal details")

    app, _ = setup_app(configure_llm=False)
    app.state.resources.configure_llm_service(LLMService(OverBudgetLLM))
    with TestClient(app) as client:
        token, document_id = make_document(client)
        response = chat(client, token, document_id, "PRIVATE question")
        assert response.status_code == 413
        assert response.json() == {"detail": "Chat input limit exceeded."}
        assert response.headers["cache-control"] == "no-store"
        assert "PRIVATE" not in response.text
        assert token not in response.text and document_id not in response.text


def test_cross_session_deleted_and_invalid_handles_are_generic():
    app, _ = setup_app()
    with TestClient(app) as client:
        token, document = make_document(client)
        other = client.post("/v1/sessions").json()["session_token"]
        for response in (chat(client, other, document), chat(client, token, "invalid")):
            assert response.status_code == 404
            assert response.json() == {"detail": "Document not found."}
            assert token not in response.text and document not in response.text
        client.delete(f"/v1/documents/{document}", headers={"X-Nabd-Session": token})
        assert chat(client, token, document).status_code == 404


@pytest.mark.parametrize("message", ["", "  \n", "x" * 4001, None, 123])
def test_invalid_questions_are_sanitized(message):
    app, _ = setup_app()
    with TestClient(app) as client:
        token, document = make_document(client)
        result = chat(client, token, document, message)
        assert result.status_code == 422
        assert result.json() == {"detail": "Invalid chat request."}
        assert token not in result.text


def test_unconfigured_and_unavailable_llm_are_safe():
    app, _ = setup_app(configure_llm=False)
    with TestClient(app) as client:
        token, document = make_document(client)
        assert chat(client, token, document).status_code == 503

    class FailingLLM:
        def generate(self, messages, *, config):
            raise LLMTransportError("PRIVATE path and prompt")

    app, _ = setup_app(configure_llm=False)
    app.state.resources.configure_llm_service(LLMService(FailingLLM))
    with TestClient(app) as client:
        token, document = make_document(client)
        result = chat(client, token, document, "PRIVATE question")
        assert result.status_code == 503
        assert "PRIVATE" not in result.text and token not in result.text


def test_expiry_app_isolation_and_worker_saturation():
    now = [0.0]
    app, _ = setup_app()
    app.state.resources.registry = DocumentRegistry(
        clock=lambda: now[0], session_idle_ttl_seconds=5
    )
    other, _ = setup_app()
    entered, release = threading.Event(), threading.Event()

    def blocked():
        entered.set()
        return release.wait(5)

    with TestClient(app) as client, TestClient(other) as foreign:
        token, document = make_document(client)
        assert chat(foreign, token, document).status_code == 404
        future = app.state.resources.worker.submit(blocked)
        try:
            assert entered.wait(5)
            assert chat(client, token, document).status_code == 503
        finally:
            release.set()
            assert future.result(timeout=5)
        now[0] = 5
        assert chat(client, token, document).status_code == 404


def test_explicit_llm_configuration_is_once_per_app_and_closed_after_shutdown():
    app, _ = setup_app(configure_llm=False)
    service = LLMService(FakeLLM)
    app.state.resources.configure_llm_service(service)
    assert app.state.resources.get_llm_service() is service
    with pytest.raises(LLMConfigurationError):
        app.state.resources.configure_llm_service(LLMService(FakeLLM))
    with TestClient(app):
        pass
    with pytest.raises(LLMConfigurationError):
        app.state.resources.get_llm_service()


def test_no_evidence_returns_existing_abstention_without_generation():
    from app.services.retrieval_pipeline import RetrievalPipeline

    class EmptyPipeline(RetrievalPipeline):
        def query(self, text, *, k=5):
            return []

    def forbidden():
        pytest.fail("An empty result must not initialize the LLM backend.")

    app, _ = setup_app(configure_llm=False)
    app.state.resources.configure_llm_service(LLMService(forbidden))
    with TestClient(app) as client:
        token = app.state.resources.registry.create_session()
        pipeline = EmptyPipeline(app.state.resources.get_embedding_service())
        document = app.state.resources.registry.prepare_document(
            token, lambda: pipeline
        )
        result = chat(client, token, document)
        assert result.status_code == 200
        assert result.json() == {
            "status": "insufficient_evidence",
            "answer": "Insufficient evidence: no retrieved passage was included.",
            "sources": [],
        }


def test_http_cancellation_retains_lease_until_fake_generation_finishes():
    async def exercise():
        app, _ = setup_app(configure_llm=False)
        resources = app.state.resources
        entered, release = threading.Event(), threading.Event()
        finished = threading.Event()

        class BlockingLLM:
            def generate(self, messages, *, config):
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("Synthetic timeout")
                return LLMResponse("Synthetic answer")

        resources.configure_llm_service(LLMService(BlockingLLM))
        session = resources.registry.create_session()
        # Preparation itself uses only a fake embedding backend.
        from app.services.retrieval_pipeline import RetrievalPipeline

        def prepare():
            pipeline = RetrievalPipeline(resources.get_embedding_service())
            pipeline.prepare(b"Synthetic evidence.", document_type="txt")
            return pipeline

        document = resources.registry.prepare_document(session, prepare)
        original = resources.worker.submit

        def track(*args, **kwargs):
            future = original(*args, **kwargs)
            future.add_done_callback(lambda _: finished.set())
            return future

        resources.worker.submit = track
        body = ('{"document_id":"' + document + '","message":"question"}').encode()
        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
                 "http_version": "1.1", "method": "POST", "scheme": "http",
                 "path": "/v1/chat", "raw_path": b"/v1/chat", "root_path": "",
                 "query_string": b"", "headers": [
                 (b"content-type", b"application/json"),
                 (b"x-nabd-session", session.encode())], "client": ("test", 1),
                 "server": ("test", 80)}
        received = False

        async def receive():
            nonlocal received
            if not received:
                received = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        task = asyncio.create_task(app(scope, receive, send))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            resources.registry.delete_session(session)
            assert resources.registry._occupied == 1
            with pytest.raises(WorkerBusyError):
                resources.worker.submit(lambda: None)
            resources.close()
        finally:
            release.set()
            assert await asyncio.to_thread(finished.wait, 5)
            resources.close()
        assert resources.registry._occupied == 0

    asyncio.run(exercise())
