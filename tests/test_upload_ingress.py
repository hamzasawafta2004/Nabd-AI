"""Pure ASGI tests: no server, network, multipart parser or model required."""

import asyncio

import pytest

from app.core.upload_ingress import BoundedUploadIngress


def scope(path="/v1/documents", method="POST", kind="http", headers=()):
    return {"type": kind, "path": path, "method": method, "headers": list(headers)}


async def invoke(app, request_scope, messages):
    pending = iter(messages)
    sent = []

    async def receive():
        return next(pending)

    async def send(message):
        sent.append(message)

    await app(request_scope, receive, send)
    return sent


async def consume(_scope, receive, send):
    while True:
        message = await receive()
        if message["type"] == "http.disconnect" or not message.get("more_body", False):
            break
    await send({"type": "http.response.start", "status": 204, "headers": []})
    await send({"type": "http.response.body", "body": b""})


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, "3"])
@pytest.mark.parametrize("name", ["max_body_bytes", "max_concurrent_uploads"])
def test_invalid_limits(name, value):
    with pytest.raises(ValueError):
        BoundedUploadIngress(consume, **{name: value})


@pytest.mark.parametrize("request_scope", [
    scope("/documents"), scope(method="GET"), scope(kind="websocket"),
    {"type": "lifespan"},
])
def test_unrelated_scopes_pass_unchanged(request_scope):
    async def exercise():
        received = []

        async def app(given, receive, send):
            received.append(given)
            await send({"type": "custom.response"})

        guard = BoundedUploadIngress(app, max_body_bytes=1)
        result = await invoke(guard, request_scope, [])
        assert received[0] is request_scope
        assert result == [{"type": "custom.response"}]

    asyncio.run(exercise())


@pytest.mark.parametrize("messages,headers,status", [
    ([{"type": "http.request"}], [], 204),
    ([{"type": "http.request", "body": b"abcd"}], [], 204),
    ([{"type": "http.request", "body": b"abcde"}], [], 413),
    ([{"type": "http.request", "body": b"abc", "more_body": True},
      {"type": "http.request", "body": b"de"}], [], 413),
    ([{"type": "http.request", "body": b"abcde"}],
     [(b"content-length", b"1")], 413),
    ([], [(b"content-length", b"5")], 413),
    ([], [(b"content-length", b"broken")], 400),
    ([], [(b"content-length", b"4"), (b"content-length", b"4")], 400),
    ([{"type": "http.request", "body": b"x=1&y=2"}], [], 413),
])
def test_body_limits_and_content_length(messages, headers, status, caplog):
    async def exercise():
        guard = BoundedUploadIngress(consume, max_body_bytes=4)
        result = await invoke(guard, scope(headers=headers), messages)
        assert result[0]["status"] == status
        assert len([m for m in result if m["type"] == "http.response.start"]) == 1
        assert "PRIVATE" not in repr(result)

    asyncio.run(exercise())
    assert "PRIVATE" not in caplog.text


def test_over_limit_chunk_never_reaches_downstream():
    async def exercise():
        received = []

        async def app(_scope, receive, _send):
            received.append(await receive())
            received.append(await receive())

        guard = BoundedUploadIngress(app, max_body_bytes=3)
        first = {"type": "http.request", "body": b"ab", "more_body": True}
        result = await invoke(guard, scope(), [first, {
            "type": "http.request", "body": b"PRIVATE", "more_body": False,
        }])
        assert received == [first]
        assert result[0]["status"] == 413
        assert "PRIVATE" not in repr(result)

    asyncio.run(exercise())


def test_overflow_after_response_start_aborts_without_second_start():
    async def exercise():
        sent = []

        async def app(_scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await receive()

        async def receive():
            return {"type": "http.request", "body": b"PRIVATE"}

        async def send(message):
            sent.append(message)

        with pytest.raises(RuntimeError, match="request body limit") as error:
            await BoundedUploadIngress(app, max_body_bytes=1)(scope(), receive, send)
        assert "PRIVATE" not in str(error.value)
        assert sent == [{"type": "http.response.start", "status": 200, "headers": []}]

    asyncio.run(exercise())


def test_admission_saturation_cancellation_and_independent_instances():
    async def exercise():
        entered, release = asyncio.Event(), asyncio.Event()

        async def blocked(_scope, _receive, send):
            entered.set()
            await release.wait()
            await send({"type": "http.response.start", "status": 204, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        guard = BoundedUploadIngress(blocked)
        other = BoundedUploadIngress(consume)
        task = asyncio.create_task(invoke(guard, scope(), []))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            protected = scope(headers=[(b"x-nabd-session", b"PRIVATE")])
            busy = await invoke(guard, protected, [])
            assert busy[0]["status"] == 503 and "PRIVATE" not in repr(busy)
            assert (await invoke(other, scope(), [{"type": "http.request"}]))[0][
                "status"
            ] == 204
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()
            result = await asyncio.wait_for(invoke(guard, scope(), []), 5)
            assert result[0]["status"] == 204
        finally:
            release.set()
            if not task.done():
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

    asyncio.run(exercise())


def test_downstream_error_releases_admission():
    async def exercise():
        calls = []

        async def app(_scope, _receive, _send):
            calls.append(True)
            raise ValueError("synthetic error")

        guard = BoundedUploadIngress(app)
        for _ in range(2):
            with pytest.raises(ValueError, match="synthetic error"):
                await invoke(guard, scope(), [])
        assert len(calls) == 2

    asyncio.run(exercise())


def test_disconnect_is_terminal_for_underlying_receive():
    async def exercise():
        calls = []

        async def receive():
            calls.append(True)
            return {"type": "http.disconnect"}

        async def app(_scope, bounded_receive, _send):
            assert await bounded_receive() == {"type": "http.disconnect"}
            assert await bounded_receive() == {"type": "http.disconnect"}

        async def send(_message):
            pytest.fail("No response is expected.")

        await BoundedUploadIngress(app)(scope(), receive, send)
        assert len(calls) == 1

    asyncio.run(exercise())
