"""Per-instance ASGI admission and delivered-body limit for future uploads.

This does not limit file size, parse multipart, authenticate, control upstream
buffering or slow clients, or ensure cleanup of arbitrary downstream resources.
After a response starts, overflow aborts processing; the status cannot change.
No detached receive tasks or delegated file I/O are created here.
"""

from threading import BoundedSemaphore

DEFAULT_MAX_BODY_BYTES = 10 * 1024 * 1024 + 64 * 1024


class _BodyTooLarge(BaseException):
    """Unwind normal downstream exception handlers without leaking the body."""


async def _error(send, status: int, body: bytes) -> None:
    await send({
        "type": "http.response.start", "status": status,
        "headers": [(b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii"))],
    })
    await send({"type": "http.response.body", "body": body})


class BoundedUploadIngress:
    """Bound admissions and received body bytes for document ingestion."""

    def __init__(
        self, app, *, max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        max_concurrent_uploads: int = 1,
    ) -> None:
        for value in (max_body_bytes, max_concurrent_uploads):
            if type(value) is not int or value < 1:
                raise ValueError("Ingress limits must be positive integers.")
        self.app = app
        self.max_body_bytes = max_body_bytes
        self._admission = BoundedSemaphore(max_concurrent_uploads)

    async def __call__(self, scope, receive, send) -> None:
        if (scope.get("type") != "http" or scope.get("method") != "POST"
                or scope.get("path") not in ("/v1/documents", "/v1/documents/pdf")):
            await self.app(scope, receive, send)
            return
        if not self._admission.acquire(blocking=False):
            await _error(send, 503, b'{"detail":"Upload capacity unavailable."}')
            return
        try:
            lengths = [value for name, value in scope.get("headers", [])
                       if name.lower() == b"content-length"]
            if len(lengths) > 1 or (lengths and (
                not lengths[0] or any(c < 48 or c > 57 for c in lengths[0])
            )):
                await _error(send, 400, b'{"detail":"Invalid request."}')
                return
            # Avoid parsing arbitrary-length integer headers.
            if lengths:
                digits = lengths[0].lstrip(b"0") or b"0"
                maximum = str(self.max_body_bytes).encode("ascii")
                if (len(digits) > len(maximum)
                        or (len(digits) == len(maximum) and digits > maximum)):
                    await _error(send, 413, b'{"detail":"Request body too large."}')
                    return
            total = 0
            disconnected = False
            started = False

            async def bounded_receive():
                nonlocal total, disconnected
                if disconnected:
                    return {"type": "http.disconnect"}
                message = await receive()
                if message["type"] == "http.disconnect":
                    disconnected = True
                elif message["type"] == "http.request":
                    total += len(message.get("body", b""))
                    if total > self.max_body_bytes:
                        raise _BodyTooLarge()
                return message

            async def tracked_send(message):
                nonlocal started
                if message["type"] == "http.response.start":
                    started = True
                await send(message)

            try:
                await self.app(scope, bounded_receive, tracked_send)
            except _BodyTooLarge:
                if started:
                    raise RuntimeError(
                        "Upload exceeded the request body limit."
                    ) from None
                await _error(send, 413, b'{"detail":"Request body too large."}')
        finally:
            self._admission.release()
