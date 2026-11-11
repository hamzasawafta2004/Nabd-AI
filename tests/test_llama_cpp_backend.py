"""Offline HTTP tests: all connections are replaced with deterministic fakes."""

import importlib
import json
import socket
from http.client import HTTPException

import pytest

from app.services import llama_cpp_backend as adapter
from app.services.llm_provider import (
    LLMError,
    LLMGenerationConfig,
    LLMMessage,
    LLMResponse,
    LLMService,
)


class FakeConnection:
    def __init__(self, host, port, *, timeout):
        self.destination = (host, port, timeout)
        self.requests = []
        self.status = 200
        self.raw = b'{"choices":[{"message":{"content":"Synthetic reply"}}]}'
        self.error = None
        self.closed = False
        self.read_size = None

    def request(self, method, path, *, body, headers):
        self.requests.append((method, path, body, headers))
        if self.error is not None:
            raise self.error

    def getresponse(self):
        return self

    def read(self, size):
        self.read_size = size
        return self.raw[:size]

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def deny_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Real networking is forbidden in adapter unit tests.")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)


@pytest.fixture
def connections(monkeypatch):
    created = []

    def factory(host, port, *, timeout):
        connection = FakeConnection(host, port, timeout=timeout)
        created.append(connection)
        return connection

    monkeypatch.setattr(adapter, "HTTPConnection", factory)
    return created


def generate(backend):
    return backend.generate(
        [LLMMessage("user", "PRIVATE_PROMPT")], config=LLMGenerationConfig()
    )


def test_serialization_unicode_order_config_and_no_mutation(connections):
    messages = [
        LLMMessage("system", "Trusted instruction"),
        LLMMessage("user", "  \u0645\u0631\u062d\u0628\u0627\n\t"),
        LLMMessage("assistant", "Prior answer"),
        LLMMessage("user", "Question"),
    ]
    before = tuple(messages)
    backend = adapter.LlamaCppBackend(model="explicit-local-alias", timeout=30)
    assert connections == []
    config = LLMGenerationConfig(temperature=0.25, max_new_tokens=77)
    assert backend.generate(messages, config=config) == LLMResponse("Synthetic reply")
    connection = connections[0]
    assert connection.destination == ("127.0.0.1", 18080, 30)
    method, path, body, headers = connection.requests[0]
    assert (method, path) == ("POST", "/v1/chat/completions")
    assert headers["Content-Type"] == "application/json"
    assert json.loads(body) == {
        "model": "explicit-local-alias",
        "messages": [{"role": m.role, "content": m.content} for m in before],
        "temperature": 0.25, "max_tokens": 77, "stream": False,
    }
    assert tuple(messages) == before
    assert b"/no_think" not in body
    assert connection.closed


@pytest.mark.parametrize("url", [
    "http://localhost:18080", "http://example.com", "https://127.0.0.1",
    "file:///private", "http://127.1", "http://2130706433", "http://0x7f000001",
    "http://0177.0.0.1", "http://127.0.0.2", "http://127.0.0.1.example.com",
    "http://user@127.0.0.1", "http://user:secret@127.0.0.1",
    "http://127.0.0.1/v1", "http://127.0.0.1//", "http://127.0.0.1?",
    "http://127.0.0.1#", "http://127.0.0.1?x=1", "http://127.0.0.1/#fragment",
    " http://127.0.0.1", "http://127.0.0.1\n", "http://127.0.0.1\\@evil",
    "http://127.0.0.1:", "http://127.0.0.1:0", "http://127.0.0.1:65536",
    "http://127.0.0.1:018080", "http://%31%32%37.0.0.1",
    "http://[::ffff:127.0.0.1]", "http://[::1%25zone]", "http://[::1",
    "//127.0.0.1", None, 123,
])
def test_reject_ambiguous_or_nonlocal_urls(url, connections):
    with pytest.raises(ValueError, match="loopback origin"):
        adapter.LlamaCppBackend(model="alias", base_url=url)
    assert connections == []


@pytest.mark.parametrize("url, host, port", [
    ("http://127.0.0.1", "127.0.0.1", 80),
    ("http://127.0.0.1:18080/", "127.0.0.1", 18080),
    ("http://[::1]:18080", "::1", 18080),
])
def test_explicit_loopback_urls(url, host, port, connections):
    generate(adapter.LlamaCppBackend(model="alias", base_url=url))
    assert connections[0].destination[:2] == (host, port)


@pytest.mark.parametrize("timeout", [None, True, 0, -1, 3601, "30",
                                        float("nan"), float("inf")])
def test_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="Timeout"):
        adapter.LlamaCppBackend(model="alias", timeout=timeout)


@pytest.mark.parametrize("model", [None, 123, "", " \n"])
def test_explicit_nonblank_model_required(model):
    with pytest.raises(ValueError, match="Model"):
        adapter.LlamaCppBackend(model=model)


@pytest.mark.parametrize("raw", [
    b"PRIVATE_INVALID_JSON", b"\xff", b"null", b"[]", b"{}",
    b'{"choices":[]}', b'{"choices":{}}', b'{"choices":[null]}',
    b'{"choices":[{"message":null}]}',
    b'{"choices":[{"message":{"content":null}}]}',
    b'{"choices":[{"message":{"content":[]}}]}',
    b'{"choices":[{"message":{"content":""}}]}',
    b'{"choices":[{"message":{"content":"  "}}]}',
])
def test_invalid_responses(raw, monkeypatch, caplog):
    connection = FakeConnection("127.0.0.1", 18080, timeout=30)
    connection.raw = raw
    monkeypatch.setattr(adapter, "HTTPConnection", lambda *a, **kw: connection)
    with pytest.raises(LLMError) as error:
        generate(adapter.LlamaCppBackend(model="alias"))
    assert "PRIVATE" not in str(error.value)
    assert "PRIVATE" not in caplog.text
    assert connection.closed


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308, 400, 401, 500, 503])
def test_http_errors_and_redirects_never_followed(status, monkeypatch):
    connection = FakeConnection("127.0.0.1", 18080, timeout=30)
    connection.status = status
    connection.raw = b"PRIVATE_RESPONSE http://private.invalid"
    calls = []

    def factory(*args, **kwargs):
        calls.append(True)
        return connection

    monkeypatch.setattr(adapter, "HTTPConnection", factory)
    with pytest.raises(LLMError, match="^Local LLM request failed\\.$"):
        generate(adapter.LlamaCppBackend(model="alias"))
    assert calls == [True]
    assert len(connection.requests) == 1
    assert connection.read_size is None
    assert connection.closed


@pytest.mark.parametrize("error_type", [ConnectionRefusedError, TimeoutError,
                                         OSError, HTTPException])
def test_transport_failures_are_sanitized(error_type, monkeypatch):
    connection = FakeConnection("127.0.0.1", 18080, timeout=30)
    connection.error = error_type("PRIVATE_PROMPT internal/path http://private")
    monkeypatch.setattr(adapter, "HTTPConnection", lambda *a, **kw: connection)
    with pytest.raises(LLMError) as error:
        generate(adapter.LlamaCppBackend(model="alias"))
    assert str(error.value) == "Local LLM request failed."
    assert error.value.__suppress_context__
    assert connection.closed


def test_response_bound_and_exact_output(monkeypatch):
    connection = FakeConnection("127.0.0.1", 18080, timeout=30)
    text = " \u0645\u0631\u062d\u0628\u0627\n"
    connection.raw = json.dumps(
        {"choices": [{"message": {"content": text}}]}
    ).encode()
    monkeypatch.setattr(adapter, "HTTPConnection", lambda *a, **kw: connection)
    backend = adapter.LlamaCppBackend(model="alias")
    assert generate(backend).text == text
    monkeypatch.setattr(adapter, "_MAX_RESPONSE_BYTES", 5)
    with pytest.raises(LLMError, match="Invalid local LLM response"):
        generate(backend)
    assert connection.read_size == 6


def test_service_compatibility_repeated_calls_and_independence(connections):
    first = LLMService(lambda: adapter.LlamaCppBackend(model="first"))
    second = LLMService(lambda: adapter.LlamaCppBackend(model="second"))
    for service in (first, first, second):
        assert service.generate([LLMMessage("user", "Question")]).text
    assert len(connections) == 3
    assert all(connection.closed for connection in connections)
    assert [json.loads(c.requests[0][2])["model"] for c in connections] == [
        "first", "first", "second"
    ]


@pytest.mark.parametrize("messages, config", [
    ([], LLMGenerationConfig()),
    ([LLMMessage("tool", "private")], LLMGenerationConfig()),
    ([LLMMessage("user", " ")], LLMGenerationConfig()),
    ([{}], LLMGenerationConfig()),
    ([LLMMessage("user", "private")], LLMGenerationConfig(True, 1)),
    ([LLMMessage("user", "private")], LLMGenerationConfig(0, True)),
    ([LLMMessage("user", "private")], LLMGenerationConfig(0, 4097)),
])
def test_invalid_direct_requests_do_not_connect(messages, config, connections):
    with pytest.raises(ValueError):
        adapter.LlamaCppBackend(model="alias").generate(messages, config=config)
    assert connections == []


def test_import_and_construction_do_not_connect(monkeypatch):
    import http.client

    def forbidden(*args, **kwargs):
        pytest.fail("Import and construction must not create HTTP connections.")

    with monkeypatch.context() as patch:
        patch.setattr(http.client, "HTTPConnection", forbidden)
        importlib.reload(adapter)
        adapter.LlamaCppBackend(model="alias")
    importlib.reload(adapter)


def test_generation_has_no_file_or_process_access(monkeypatch, connections):
    import builtins
    import subprocess

    def forbidden(*args, **kwargs):
        pytest.fail("Adapter must not access files or launch processes.")

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", forbidden)
        patch.setattr(subprocess, "Popen", forbidden)
        response = generate(adapter.LlamaCppBackend(model="alias"))
    assert response.text == "Synthetic reply"
    assert len(connections) == 1


@pytest.mark.parametrize("stage", ["getresponse", "read"])
def test_response_transport_failures_close_connection(stage, monkeypatch):
    connection = FakeConnection("127.0.0.1", 18080, timeout=30)

    def fail(*args):
        raise TimeoutError("PRIVATE_RESPONSE internal/path")

    monkeypatch.setattr(connection, stage, fail)
    monkeypatch.setattr(adapter, "HTTPConnection", lambda *a, **kw: connection)
    with pytest.raises(LLMError, match="^Local LLM request failed\\.$"):
        generate(adapter.LlamaCppBackend(model="alias"))
    assert connection.closed
