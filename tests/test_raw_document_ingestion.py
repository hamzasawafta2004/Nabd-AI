"""Raw TXT ingestion with deterministic, offline embedding backends."""

import asyncio
import threading

import pytest
from fastapi.testclient import TestClient

from app.api import document_management
from app.core.bounded_worker import WorkerBusyError
from app.main import create_app
from app.services.document_registry import DocumentRegistry
from app.services.embeddings import EmbeddingService


class FakeBackend:
    def __init__(self, *, tokens=10):
        self.tokens = tokens

    def count_tokens(self, text):
        return self.tokens

    def encode(self, texts):
        return [[1.0] + [0.0] * 383 for _ in texts]


def configured_app(tokens=10):
    app = create_app()
    app.state.resources.configure_embedding_service(
        EmbeddingService(lambda: FakeBackend(tokens=tokens))
    )
    return app


def headers(token, content_type="text/plain; charset=utf-8"):
    return {"X-Nabd-Session": token, "Content-Type": content_type}


def test_create_delete_and_cross_session_isolation():
    app = configured_app()
    with TestClient(app) as client:
        owner = client.post("/v1/sessions").json()["session_token"]
        other = client.post("/v1/sessions").json()["session_token"]
        result = client.post("/v1/documents", content="hello", headers=headers(owner))
        assert result.status_code == 201
        assert result.headers["cache-control"] == "no-store"
        document_id = result.json()["document_id"]
        assert len(document_id) == 43
        assert owner not in result.text and "hello" not in result.text
        with app.state.resources.registry.lease(owner, document_id) as pipeline:
            assert pipeline.query("hello")[0].chunk.text == "hello"
        path = f"/v1/documents/{document_id}"
        assert client.delete(path, headers=headers(other)).status_code == 404
        assert client.delete(path, headers=headers(owner)).status_code == 204
        assert client.delete(path, headers=headers(owner)).status_code == 404


@pytest.mark.parametrize("content", [b"", b"  \n", b"hello\x00", b"\xff"])
def test_invalid_txt_is_rejected_without_leaks(content):
    app = configured_app()
    with TestClient(app) as client:
        token = client.post("/v1/sessions").json()["session_token"]
        result = client.post("/v1/documents", content=content, headers=headers(token))
        assert result.status_code == 400
        assert result.json() == {"detail": "Invalid document."}
        assert token not in result.text
        assert app.state.resources.registry._occupied == 0


@pytest.mark.parametrize("kind", ["application/pdf", "multipart/form-data", "text/html",
                                   "text/plain; charset=latin-1"])
def test_unsupported_media_type(kind):
    app = configured_app()
    with TestClient(app) as client:
        token = client.post("/v1/sessions").json()["session_token"]
        assert client.post("/v1/documents", content=b"hello",
                           headers=headers(token, kind)).status_code == 415


def test_missing_expired_foreign_and_unconfigured_sessions():
    now = [0.0]
    first, other = configured_app(), configured_app()
    first.state.resources.registry = DocumentRegistry(
        clock=lambda: now[0], session_idle_ttl_seconds=5
    )
    with TestClient(first) as client, TestClient(other) as foreign:
        token = client.post("/v1/sessions").json()["session_token"]
        for result in (
            client.post("/v1/documents", content=b"x"),
            client.post("/v1/documents", content=b"x", headers=headers("invalid")),
            foreign.post("/v1/documents", content=b"x", headers=headers(token)),
        ):
            assert result.status_code == 404
        now[0] = 5
        result = client.post("/v1/documents", content=b"x", headers=headers(token))
        assert result.status_code == 404
    app = create_app()
    with TestClient(app) as client:
        token = client.post("/v1/sessions").json()["session_token"]
        result = client.post("/v1/documents", content=b"x", headers=headers(token))
        assert result.status_code == 503


def test_character_chunk_and_token_limits(monkeypatch):
    app = configured_app()
    monkeypatch.setattr(document_management, "MAX_EXTRACTED_CHARS", 3)
    with TestClient(app) as client:
        token = client.post("/v1/sessions").json()["session_token"]
        result = client.post("/v1/documents", content=b"four", headers=headers(token))
        assert result.status_code == 413
    app = configured_app()
    monkeypatch.setattr(document_management, "MAX_EXTRACTED_CHARS", 5000)
    monkeypatch.setattr(document_management, "MAX_CHUNKS", 1)
    with TestClient(app) as client:
        token = client.post("/v1/sessions").json()["session_token"]
        assert client.post("/v1/documents", content=b"x" * 1001,
                           headers=headers(token)).status_code == 413
        assert app.state.resources.registry._occupied == 0
    app = configured_app(tokens=513)
    with TestClient(app) as client:
        token = client.post("/v1/sessions").json()["session_token"]
        result = client.post("/v1/documents", content=b"x", headers=headers(token))
        assert result.status_code == 413
        assert app.state.resources.registry._occupied == 0


def test_ingress_and_individual_byte_limits(monkeypatch):
    app = configured_app()
    monkeypatch.setattr(document_management, "MAX_INPUT_BYTES", 3)
    with TestClient(app) as client:
        token = client.post("/v1/sessions").json()["session_token"]
        result = client.post("/v1/documents", content=b"four", headers=headers(token))
        assert result.status_code == 413
        huge = client.post("/v1/documents", content=b"x" * (10 * 1024 * 1024 + 65537),
                           headers=headers(token))
        assert huge.status_code == 413


def test_worker_busy_and_closed():
    app = configured_app()
    entered, release = threading.Event(), threading.Event()

    def blocked():
        entered.set()
        return release.wait(5)

    with TestClient(app) as client:
        token = client.post("/v1/sessions").json()["session_token"]
        future = app.state.resources.worker.submit(blocked)
        try:
            assert entered.wait(5)
            result = client.post("/v1/documents", content=b"x", headers=headers(token))
            assert result.status_code == 503
        finally:
            release.set()
            assert future.result(timeout=5)
        app.state.resources.close()
        result = client.post("/v1/documents", content=b"x", headers=headers(token))
        assert result.status_code == 503


def test_ingress_rejects_concurrent_stream_and_releases_after_cancellation():
    async def exercise():
        app = configured_app()
        token = app.state.resources.registry.create_session()
        entered, release = asyncio.Event(), asyncio.Event()
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": "/v1/documents", "raw_path": b"/v1/documents", "root_path": "",
            "query_string": b"", "headers": [
                (b"content-type", b"text/plain"),
                (b"x-nabd-session", token.encode()),
            ], "client": ("test", 1), "server": ("test", 80),
        }

        async def receive():
            entered.set()
            await release.wait()
            return {"type": "http.request", "body": b"text", "more_body": False}

        async def call(messages):
            async def send(message):
                messages.append(message)

            await app(scope, receive, send)

        first_messages, second_messages = [], []
        first = asyncio.create_task(call(first_messages))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            await asyncio.wait_for(call(second_messages), 5)
            assert second_messages[0]["status"] == 503
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            release.set()
            third = []
            await asyncio.wait_for(call(third), 5)
            assert third[0]["status"] == 201
        finally:
            release.set()
            if not first.done():
                first.cancel()
            app.state.resources.close()

    asyncio.run(exercise())


def test_cancelled_preparation_keeps_worker_until_deleted_session_finishes(monkeypatch):
    async def exercise():
        app = create_app()
        resources = app.state.resources
        entered, release = threading.Event(), threading.Event()
        finished = threading.Event()

        class BlockingBackend(FakeBackend):
            def count_tokens(self, text):
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("Synthetic timeout")
                return 10

        resources.configure_embedding_service(EmbeddingService(BlockingBackend))
        session = resources.registry.create_session()
        original_submit = resources.worker.submit

        def tracked_submit(*args, **kwargs):
            future = original_submit(*args, **kwargs)
            future.add_done_callback(lambda _: finished.set())
            return future

        monkeypatch.setattr(resources.worker, "submit", tracked_submit)
        task = asyncio.create_task(document_management.dispatch(
            resources.worker, document_management._prepare_txt,
            resources, session, b"text",
        ))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            resources.registry.delete_session(session)
            with pytest.raises(WorkerBusyError):
                resources.worker.submit(lambda: None)
            release.set()
            assert await asyncio.to_thread(finished.wait, 5)
            assert resources.registry._occupied == 0
        finally:
            release.set()
            resources.close()

    asyncio.run(exercise())
