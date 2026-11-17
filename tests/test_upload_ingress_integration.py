"""Exercise real FastAPI multipart parsing through the standalone guard.

An in-process ASGI harness controls streamed messages; it is not a test of
network servers, proxies, or upstream buffering. Rejection cleanup assertions
are intentional: a failure identifies a production integration blocker.
"""

import asyncio

import pytest
import starlette.formparsers as formparsers
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from app.core.upload_ingress import BoundedUploadIngress
from app.main import create_app

BOUNDARY = b"nabd-boundary"
CONTENT_TYPE = b"multipart/form-data; boundary=nabd-boundary"


def multipart(content=b"synthetic text", extra=b""):
    return (
        b"--" + BOUNDARY + b'\r\nContent-Disposition: form-data; name="file"; '
        b'filename="synthetic.txt"\r\nContent-Type: text/plain\r\n\r\n'
        + content + b"\r\n" + extra + b"--" + BOUNDARY + b"--\r\n"
    )


def temporary_app(*, entered=None, release=None):
    app = FastAPI()
    processed = []
    uploads = []

    @app.post("/v1/documents")
    async def upload(file: UploadFile = File(...)):
        uploads.append(file.file)
        processed.append(True)
        if entered is not None:
            entered.set()
            await release.wait()
        return {"accepted": True}

    return app, processed, uploads


async def asgi_request(app, chunks, *, headers=()):
    messages = iter(chunks)
    sent = []
    request_scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": "/v1/documents", "raw_path": b"/v1/documents",
        "root_path": "", "query_string": b"", "headers": list(headers),
        "client": ("testclient", 123), "server": ("testserver", 80),
    }

    async def receive():
        return next(messages, {"type": "http.disconnect"})

    async def send(message):
        sent.append(message)

    await app(request_scope, receive, send)
    return sent


def request_chunks(*parts):
    return [{"type": "http.request", "body": part, "more_body": i < len(parts) - 1}
            for i, part in enumerate(parts)]


def test_real_multipart_upload_and_normal_file_cleanup():
    app, processed, uploads = temporary_app()
    with TestClient(BoundedUploadIngress(app, max_body_bytes=2048)) as client:
        response = client.post(
            "/v1/documents", files={"file": ("sample.txt", b"Hello", "text/plain")}
        )
    assert response.status_code == 200
    assert response.json() == {"accepted": True}
    assert processed == [True]
    assert len(uploads) == 1 and uploads[0].closed


def test_actual_multipart_exact_boundary_and_one_byte_over():
    body = multipart()
    app, processed, _ = temporary_app()
    headers = {"content-type": CONTENT_TYPE.decode()}
    with TestClient(BoundedUploadIngress(app, max_body_bytes=len(body))) as client:
        response = client.post("/v1/documents", content=body, headers=headers)
        assert response.status_code == 200
    assert processed == [True]
    app, processed, _ = temporary_app()
    with TestClient(BoundedUploadIngress(app, max_body_bytes=len(body) - 1)) as client:
        rejected = client.post("/v1/documents", content=body, headers=headers)
    assert rejected.status_code == 413
    assert rejected.json() == {"detail": "Request body too large."}
    assert processed == []


@pytest.mark.parametrize("headers", [
    [(b"content-type", CONTENT_TYPE)],
    [(b"content-type", CONTENT_TYPE), (b"content-length", b"1")],
])
def test_streamed_body_without_reliable_content_length(headers):
    async def exercise():
        body = multipart(b"synthetic data")
        app, processed, _ = temporary_app()
        guarded = BoundedUploadIngress(app, max_body_bytes=len(body) - 1)
        sent = await asgi_request(
            guarded, request_chunks(body[:30], body[30:]), headers=headers
        )
        assert sent[0]["status"] == 413
        assert processed == []
        accepted = await asgi_request(
            guarded, request_chunks(multipart(b"x")), headers=headers
        )
        assert accepted[0]["status"] == 200

    asyncio.run(exercise())


@pytest.mark.parametrize("lengths", [
    [(b"content-length", b"bad")],
    [(b"content-length", b"1"), (b"content-length", b"1")],
])
def test_invalid_content_length_is_generic(lengths, caplog):
    async def exercise():
        app, processed, _ = temporary_app()
        sent = await asgi_request(
            BoundedUploadIngress(app), [],
            headers=[(b"content-type", CONTENT_TYPE),
                     (b"x-nabd-session", b"PRIVATE_TOKEN"), *lengths],
        )
        assert sent[0]["status"] == 400
        assert b"PRIVATE" not in repr(sent).encode()
        assert processed == []

    asyncio.run(exercise())
    assert "PRIVATE" not in caplog.text


def test_malformed_multipart_and_extra_fields_count_towards_limit():
    app, processed, _ = temporary_app()
    extra = (b"--" + BOUNDARY + b'\r\nContent-Disposition: form-data; '
             b'name="extra"\r\n\r\nmore data\r\n')
    simple, enlarged = multipart(b"x"), multipart(b"x", extra=extra)
    with TestClient(BoundedUploadIngress(app, max_body_bytes=len(simple))) as client:
        rejected = client.post("/v1/documents", content=enlarged,
                               headers={"content-type": CONTENT_TYPE.decode()})
        assert rejected.status_code == 413
        malformed = client.post(
            "/v1/documents", content=b"broken multipart",
            headers={"content-type": "multipart/form-data"},
        )
        assert malformed.status_code == 400
        accepted = client.post(
            "/v1/documents", content=simple,
            headers={"content-type": CONTENT_TYPE.decode()},
        )
        assert accepted.status_code == 200
    assert processed == [True]


def test_streamed_overflow_after_spool_creation_closes_parser_file(monkeypatch):
    created = []
    original = formparsers.SpooledTemporaryFile

    def tracked(*args, **kwargs):
        file = original(*args, **kwargs)
        created.append(file)
        return file

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", tracked)

    async def exercise():
        app, processed, _ = temporary_app()
        first = multipart(b"abc")[:-len(BOUNDARY) - 6]
        second = b"PRIVATE_CONTENT" * 10
        guard = BoundedUploadIngress(app, max_body_bytes=len(first) + 1)
        sent = await asgi_request(
            guard, request_chunks(first, second),
            headers=[(b"content-type", CONTENT_TYPE)],
        )
        assert sent[0]["status"] == 413
        assert processed == []
        assert created, "Expected parser to create a temporary upload before overflow."
        assert all(file.closed for file in created)
        assert b"PRIVATE" not in repr(sent).encode()

    try:
        asyncio.run(exercise())
    finally:
        for file in created:
            file.close()


def test_endpoint_failure_releases_admission():
    app = FastAPI()

    @app.post("/v1/documents")
    async def upload(file: UploadFile = File(...)):
        raise HTTPException(status_code=409, detail="Synthetic failure")

    with TestClient(BoundedUploadIngress(app)) as client:
        for _ in range(2):
            result = client.post("/v1/documents", files={"file": ("a.txt", b"x")})
            assert result.status_code == 409


def test_blocked_real_endpoint_rejects_concurrent_upload():
    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()
        app, processed, _ = temporary_app(entered=entered, release=release)
        guard = BoundedUploadIngress(app)
        headers = [(b"content-type", CONTENT_TYPE)]
        task = asyncio.create_task(asgi_request(guard, request_chunks(multipart()),
                                                headers=headers))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            busy = await asgi_request(
                guard, request_chunks(multipart()), headers=headers
            )
            assert busy[0]["status"] == 503
            assert len(processed) == 1
        finally:
            release.set()
            await asyncio.wait_for(task, 5)
        assert (await asgi_request(guard, request_chunks(multipart()),
                                   headers=headers))[0]["status"] == 200

    asyncio.run(exercise())


def test_response_started_before_stream_read_cannot_be_rewritten():
    app = FastAPI()

    @app.post("/v1/documents")
    async def stream(request: Request):
        async def body():
            yield b"started"
            async for _ in request.stream():
                pass

        return StreamingResponse(body())

    async def exercise():
        sent = []

        async def send(message):
            sent.append(message)

        async def receive():
            return {"type": "http.request", "body": b"PRIVATE overflow"}

        request = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": "/v1/documents", "raw_path": b"/v1/documents", "root_path": "",
            "query_string": b"", "headers": [], "client": ("test", 1),
            "server": ("test", 80),
        }
        with pytest.raises((RuntimeError, BaseExceptionGroup)):
            await BoundedUploadIngress(app, max_body_bytes=1)(request, receive, send)
        starts = [
            message for message in sent if message["type"] == "http.response.start"
        ]
        assert len(starts) == 1 and starts[0]["status"] == 200
        assert "PRIVATE" not in repr(sent)

    asyncio.run(exercise())


def test_production_app_uses_scoped_ingress_and_legacy_routes_exist():
    app = create_app()
    paths = app.openapi()["paths"]
    assert "post" in paths["/v1/documents"]
    assert "post" in paths["/documents"] and "post" in paths["/chat"]
    assert any(item.cls is BoundedUploadIngress for item in app.user_middleware)
