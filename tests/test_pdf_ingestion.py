"""Offline tests for session-scoped PDF ingestion."""

import asyncio
import threading
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.api import document_management
from app.core.bounded_worker import WorkerBusyError
from app.main import create_app
from app.services.embeddings import EmbeddingService


class FakeBackend:
    def count_tokens(self, text):
        return 10

    def encode(self, texts):
        return [[1.0] + [0.0] * 383 for _ in texts]


def make_pdf(texts):
    writer = PdfWriter()
    for text in texts:
        page = writer.add_blank_page(width=300, height=144)
        if text is None:
            continue
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): writer._add_object(font),
            }),
        })
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 40 80 Td ({text}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


@pytest.fixture
def app():
    application = create_app()
    application.state.resources.configure_embedding_service(EmbeddingService(FakeBackend))
    return application


def pdf_headers(token):
    return {"X-Nabd-Session": token, "Content-Type": "application/pdf"}


def test_pdf_provenance_isolation_and_deletion(app):
    with TestClient(app) as client:
        owner = client.post("/v1/sessions").json()["session_token"]
        other = client.post("/v1/sessions").json()["session_token"]
        result = client.post(
            "/v1/documents/pdf", headers=pdf_headers(owner),
            content=make_pdf(["first", None, "third"]),
        )
        assert result.status_code == 201
        assert result.headers["cache-control"] == "no-store"
        document_id = result.json()["document_id"]
        with app.state.resources.registry.lease(owner, document_id) as pipeline:
            results = pipeline.query("question", k=5)
            assert [item.chunk.page_number for item in results] == [1, 3]
            assert [item.chunk.text.strip() for item in results] == ["first", "third"]
        path = f"/v1/documents/{document_id}"
        assert client.delete(path, headers=pdf_headers(other)).status_code == 404
        assert client.delete(path, headers=pdf_headers(owner)).status_code == 204
        assert client.delete(path, headers=pdf_headers(owner)).status_code == 404


@pytest.mark.parametrize("content", [b"", b"private", b"%PDF-1.7\ninvalid"])
def test_invalid_pdf_is_safe_and_releases_capacity(app, content):
    with TestClient(app) as client:
        token = client.post("/v1/sessions").json()["session_token"]
        result = client.post("/v1/documents/pdf", headers=pdf_headers(token),
                             content=content)
        assert result.status_code == 400
        assert result.json() == {"detail": "Invalid document."}
        assert token not in result.text and "private" not in result.text
        assert app.state.resources.registry._occupied == 0


def test_blank_encrypted_and_over_page_limit(app):
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.encrypt("password")
    encrypted = BytesIO()
    writer.write(encrypted)
    with TestClient(app) as client:
        token = client.post("/v1/sessions").json()["session_token"]
        for content in (make_pdf([None]), encrypted.getvalue()):
            assert client.post("/v1/documents/pdf", headers=pdf_headers(token),
                               content=content).status_code == 400
        result = client.post("/v1/documents/pdf", headers=pdf_headers(token),
                             content=make_pdf([None] * 51))
        assert result.status_code == 413
        assert app.state.resources.registry._occupied == 0


def test_media_session_and_size_limits(app, monkeypatch):
    with TestClient(app) as client:
        token = client.post("/v1/sessions").json()["session_token"]
        assert client.post("/v1/documents/pdf", content=b"x").status_code == 404
        assert client.post("/v1/documents/pdf", content=b"x", headers={
            "X-Nabd-Session": token, "Content-Type": "text/plain",
        }).status_code == 415
        monkeypatch.setattr(document_management, "MAX_INPUT_BYTES", 4)
        assert client.post("/v1/documents/pdf", headers=pdf_headers(token),
                           content=b"%PDF-123").status_code == 413
        huge = b"x" * (10 * 1024 * 1024 + 65537)
        result = client.post("/v1/documents/pdf", headers=pdf_headers(token),
                             content=huge)
        assert result.status_code == 413
        assert result.json() == {"detail": "Request body too large."}


@pytest.mark.parametrize("limit", ["MAX_EXTRACTED_CHARS", "MAX_CHUNKS"])
def test_extraction_and_chunk_limits_release_reservation(app, monkeypatch, limit):
    monkeypatch.setattr(document_management, limit, 1)
    text = "a" * (1001 if limit == "MAX_CHUNKS" else 10)
    with TestClient(app) as client:
        token = client.post("/v1/sessions").json()["session_token"]
        result = client.post("/v1/documents/pdf", headers=pdf_headers(token),
                             content=make_pdf([text]))
        assert result.status_code == 413
        assert app.state.resources.registry._occupied == 0


def test_busy_worker_returns_unavailable(app):
    entered, release = threading.Event(), threading.Event()

    def block():
        entered.set()
        return release.wait(5)

    with TestClient(app) as client:
        token = client.post("/v1/sessions").json()["session_token"]
        future = app.state.resources.worker.submit(block)
        try:
            assert entered.wait(5)
            result = client.post("/v1/documents/pdf", headers=pdf_headers(token),
                                 content=make_pdf(["hello"]))
            assert result.status_code == 503
            assert app.state.resources.registry._occupied == 0
        finally:
            release.set()
            assert future.result(timeout=5)


def test_cancelled_pdf_preparation_keeps_reservation_until_worker_finishes():
    async def exercise():
        application = create_app()
        resources = application.state.resources
        entered = threading.Event()
        release = threading.Event()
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

        resources.worker.submit = tracked_submit
        task = asyncio.create_task(document_management.dispatch(
            resources.worker, document_management._prepare_pdf,
            resources, session, make_pdf(["hello"]),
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
