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
    LLMResponseError,
    LLMService,
    LLMTokenBudgetError,
    LLMTransportError,
)


class FakeConnection:
    def __init__(self, host, port, *, timeout):
        self.destination = (host, port, timeout)
        self.requests = []
        self.status = 200
        self.raw = b'{"choices":[{"message":{"content":"Synthetic reply"}}]}'
        self.override_path = "/v1/chat/completions"
        self.path = None
        self.error = None
        self.closed = False
        self.read_size = None

    def request(self, method, path, *, body, headers):
        self.path = path
        self.requests.append((method, path, body, headers))
        if self.error is not None:
            raise self.error

    def getresponse(self):
        return self

    def read(self, size):
        self.read_size = size
        defaults = {
            "/apply-template": b'{"prompt":"rendered prompt"}',
            "/tokenize": b'{"tokens":[1,2,3]}',
            "/v1/chat/completions": self.raw,
        }
        raw = self.raw if self.path == self.override_path else defaults[self.path]
        return raw[:size]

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
    backend = adapter.LlamaCppBackend(
        context_window_tokens=2048, model="explicit-local-alias", timeout=30
    )
    assert connections == []
    config = LLMGenerationConfig(temperature=0.25, max_new_tokens=77)
    assert backend.generate(messages, config=config) == LLMResponse("Synthetic reply")
    connection = connections[-1]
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
    assert [c.requests[0][1] for c in connections] == [
        "/apply-template", "/tokenize", "/v1/chat/completions"
    ]
    assert json.loads(connections[0].requests[0][2]) == {
        "messages": [{"role": m.role, "content": m.content} for m in before]
    }
    assert json.loads(connections[1].requests[0][2]) == {
        "content": "rendered prompt", "add_special": False, "parse_special": True
    }
    assert all(c.closed for c in connections)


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
        adapter.LlamaCppBackend(context_window_tokens=2048, model="alias", base_url=url)
    assert connections == []


@pytest.mark.parametrize("url, host, port", [
    ("http://127.0.0.1", "127.0.0.1", 80),
    ("http://127.0.0.1:18080/", "127.0.0.1", 18080),
    ("http://[::1]:18080", "::1", 18080),
])
def test_explicit_loopback_urls(url, host, port, connections):
    generate(adapter.LlamaCppBackend(
        context_window_tokens=2048, model="alias", base_url=url
    ))
    assert connections[0].destination[:2] == (host, port)


@pytest.mark.parametrize("timeout", [None, True, 0, -1, 3601, "30",
                                        float("nan"), float("inf")])
def test_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="Timeout"):
        adapter.LlamaCppBackend(
            context_window_tokens=2048, model="alias", timeout=timeout
        )


@pytest.mark.parametrize("model", [None, 123, "", " \n"])
def test_explicit_nonblank_model_required(model):
    with pytest.raises(ValueError, match="Model"):
        adapter.LlamaCppBackend(context_window_tokens=2048, model=model)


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
        generate(adapter.LlamaCppBackend(context_window_tokens=2048, model="alias"))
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
    with pytest.raises(LLMError, match="^Local LLM preflight unavailable\\.$"):
        generate(adapter.LlamaCppBackend(context_window_tokens=2048, model="alias"))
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
        generate(adapter.LlamaCppBackend(context_window_tokens=2048, model="alias"))
    assert str(error.value) == "Local LLM preflight unavailable."
    assert error.value.__suppress_context__
    assert connection.closed


def test_response_bound_and_exact_output(monkeypatch):
    connection = FakeConnection("127.0.0.1", 18080, timeout=30)
    text = " \u0645\u0631\u062d\u0628\u0627\n"
    connection.raw = json.dumps(
        {"choices": [{"message": {"content": text}}]}
    ).encode()
    monkeypatch.setattr(adapter, "HTTPConnection", lambda *a, **kw: connection)
    backend = adapter.LlamaCppBackend(context_window_tokens=2048, model="alias")
    assert generate(backend).text == text
    monkeypatch.setattr(adapter, "_MAX_RESPONSE_BYTES", 5)
    with pytest.raises(LLMError, match="Local LLM preflight unavailable"):
        generate(backend)
    assert connection.read_size == 6


def test_service_compatibility_repeated_calls_and_independence(connections):
    first = LLMService(lambda: adapter.LlamaCppBackend(
        context_window_tokens=2048, model="first"
    ))
    second = LLMService(lambda: adapter.LlamaCppBackend(
        context_window_tokens=2048, model="second"
    ))
    for service in (first, first, second):
        assert service.generate([LLMMessage("user", "Question")]).text
    assert len(connections) == 9
    assert all(connection.closed for connection in connections)
    assert [json.loads(c.requests[0][2])["model"] for c in connections[2::3]] == [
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
        backend = adapter.LlamaCppBackend(context_window_tokens=2048, model="alias")
        backend.generate(messages, config=config)
    assert connections == []


def test_import_and_construction_do_not_connect(monkeypatch):
    import http.client

    def forbidden(*args, **kwargs):
        pytest.fail("Import and construction must not create HTTP connections.")

    with monkeypatch.context() as patch:
        patch.setattr(http.client, "HTTPConnection", forbidden)
        importlib.reload(adapter)
        adapter.LlamaCppBackend(context_window_tokens=2048, model="alias")
    importlib.reload(adapter)


def test_generation_has_no_file_or_process_access(monkeypatch, connections):
    import builtins
    import subprocess

    def forbidden(*args, **kwargs):
        pytest.fail("Adapter must not access files or launch processes.")

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", forbidden)
        patch.setattr(subprocess, "Popen", forbidden)
        response = generate(adapter.LlamaCppBackend(
            context_window_tokens=2048, model="alias"
        ))
    assert response.text == "Synthetic reply"
    assert len(connections) == 3


@pytest.mark.parametrize("stage", ["getresponse", "read"])
def test_response_transport_failures_close_connection(stage, monkeypatch):
    connection = FakeConnection("127.0.0.1", 18080, timeout=30)

    def fail(*args):
        raise TimeoutError("PRIVATE_RESPONSE internal/path")

    monkeypatch.setattr(connection, stage, fail)
    monkeypatch.setattr(adapter, "HTTPConnection", lambda *a, **kw: connection)
    with pytest.raises(LLMError, match="^Local LLM preflight unavailable\\.$"):
        generate(adapter.LlamaCppBackend(context_window_tokens=2048, model="alias"))
    assert connection.closed


def transport(monkeypatch, *, path, raw=None, status=200, error=None):
    """Override one endpoint while preserving real adapter request sequencing."""
    created = []

    class RoutedConnection(FakeConnection):
        def request(self, method, requested_path, *, body, headers):
            if requested_path == path:
                self.status = status
                self.error = error
                if raw is not None:
                    self.raw = raw
                    self.override_path = path
            super().request(method, requested_path, body=body, headers=headers)

    def factory(host, port, *, timeout):
        connection = RoutedConnection(host, port, timeout=timeout)
        created.append(connection)
        return connection

    monkeypatch.setattr(adapter, "HTTPConnection", factory)
    return created


@pytest.mark.parametrize("prompt_tokens, output_tokens, accepted", [
    (1792, 256, True), (1793, 256, False),
    (1793, 255, True), (1792, 257, False), (2048, 1, False),
])
def test_exact_budget_and_actual_output_reservation(
    monkeypatch, prompt_tokens, output_tokens, accepted
):
    connections = transport(
        monkeypatch, path="/tokenize",
        raw=json.dumps({"tokens": [123] * prompt_tokens}).encode(),
    )
    backend = adapter.LlamaCppBackend(model="alias", context_window_tokens=2048)
    messages = [LLMMessage("user", "PRIVATE_QUESTION")]
    config = LLMGenerationConfig(max_new_tokens=output_tokens)
    if accepted:
        assert backend.generate(messages, config=config).text == "Synthetic reply"
        payload = json.loads(connections[-1].requests[0][2])
        assert payload["max_tokens"] == output_tokens
        assert len(connections) == 3
    else:
        with pytest.raises(
            LLMTokenBudgetError, match="^Local LLM token budget exceeded\\.$"
        ):
            backend.generate(messages, config=config)
        assert len(connections) == 2
        assert all(c.path != "/v1/chat/completions" for c in connections)
    assert all(c.closed for c in connections)


@pytest.mark.parametrize("raw", [
    b"PRIVATE malformed", b"\xff", b"[]", b"{}", b'{"prompt":null}',
    b'{"prompt":42}', b'{"prompt":""}', b'{"prompt":" \\n\\t"}',
])
def test_invalid_template_fails_closed(monkeypatch, raw, caplog):
    connections = transport(monkeypatch, path="/apply-template", raw=raw)
    with pytest.raises(LLMError, match="^Local LLM preflight unavailable\\.$"):
        generate(adapter.LlamaCppBackend(model="alias", context_window_tokens=2048))
    assert len(connections) == 1
    assert connections[0].closed
    assert "PRIVATE" not in caplog.text


@pytest.mark.parametrize("tokens", [
    None, [], {}, "PRIVATE_TOKENS", [True], [False], [1.0], ["1"],
    [None], [[1]], [-1], [2**31], [1, False],
])
def test_invalid_token_arrays_fail_closed(monkeypatch, tokens, caplog):
    connections = transport(
        monkeypatch, path="/tokenize",
        raw=json.dumps({"tokens": tokens}).encode(),
    )
    with pytest.raises(LLMError) as error:
        generate(adapter.LlamaCppBackend(model="alias", context_window_tokens=2048))
    assert str(error.value) == "Local LLM preflight unavailable."
    assert len(connections) == 2
    assert all(c.closed for c in connections)
    assert "PRIVATE" not in caplog.text


@pytest.mark.parametrize("raw", [b"{}", b"null", b"[]", b"PRIVATE_INVALID_JSON"])
def test_invalid_token_response_schema(monkeypatch, raw):
    connections = transport(monkeypatch, path="/tokenize", raw=raw)
    with pytest.raises(LLMError, match="preflight unavailable"):
        generate(adapter.LlamaCppBackend(model="alias", context_window_tokens=2048))
    assert len(connections) == 2
    assert all(c.closed for c in connections)


@pytest.mark.parametrize("path", ["/apply-template", "/tokenize"])
@pytest.mark.parametrize("status", [301, 302, 303, 307, 308, 404, 500, 503])
def test_endpoint_errors_fail_closed(monkeypatch, path, status):
    connections = transport(monkeypatch, path=path, status=status)
    with pytest.raises(LLMError, match="preflight unavailable"):
        generate(adapter.LlamaCppBackend(model="alias", context_window_tokens=2048))
    assert all(c.path != "/v1/chat/completions" for c in connections)
    assert all(c.closed for c in connections)
    assert connections[-1].read_size is None


@pytest.mark.parametrize("path", ["/apply-template", "/tokenize"])
def test_endpoint_timeouts_fail_closed(monkeypatch, path):
    connections = transport(
        monkeypatch, path=path, error=TimeoutError("PRIVATE internal details")
    )
    with pytest.raises(LLMError, match="^Local LLM preflight unavailable\\.$"):
        generate(adapter.LlamaCppBackend(model="alias", context_window_tokens=2048))
    assert all(c.path != "/v1/chat/completions" for c in connections)
    assert all(c.closed for c in connections)


@pytest.mark.parametrize("path", ["/apply-template", "/tokenize",
                                  "/v1/chat/completions"])
def test_each_response_is_bounded(monkeypatch, path):
    monkeypatch.setattr(adapter, "_MAX_RESPONSE_BYTES", 100)
    connections = transport(monkeypatch, path=path, raw=b"x" * 101)
    with pytest.raises(LLMError):
        generate(adapter.LlamaCppBackend(model="alias", context_window_tokens=2048))
    assert connections[-1].read_size == 101
    assert all(c.closed for c in connections)
    if path != "/v1/chat/completions":
        assert all(c.path != "/v1/chat/completions" for c in connections)


@pytest.mark.parametrize("value", [None, True, False, 0, -1, 2048.0, "2048",
                                   float("nan"), float("inf")])
def test_invalid_context_configuration(value, connections):
    with pytest.raises(ValueError, match="Context window"):
        adapter.LlamaCppBackend(model="alias", context_window_tokens=value)
    assert connections == []


def test_context_configuration_is_required(connections):
    with pytest.raises(TypeError):
        adapter.LlamaCppBackend(model="alias")
    assert connections == []


def test_rendered_unicode_prompt_is_tokenized_unchanged(monkeypatch):
    prompt = "<role> \u0645\u0631\u062d\u0628\u0627\n\t<assistant> "
    connections = transport(
        monkeypatch, path="/apply-template",
        raw=json.dumps({"prompt": prompt}).encode(),
    )
    generate(adapter.LlamaCppBackend(model="alias", context_window_tokens=2048))
    assert json.loads(connections[1].requests[0][2]) == {
        "content": prompt, "add_special": False, "parse_special": True
    }


def test_service_sanitizes_preflight_failure(monkeypatch):
    connections = transport(monkeypatch, path="/tokenize", raw=b"PRIVATE_RESPONSE")
    service = LLMService(lambda: adapter.LlamaCppBackend(
        model="alias", context_window_tokens=2048
    ))
    with pytest.raises(LLMError, match="^LLM generation failed\\.$"):
        service.generate([LLMMessage("user", "PRIVATE_PROMPT")])
    assert len(connections) == 2


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308, 400, 401, 500, 503])
def test_completion_http_errors_remain_sanitized(monkeypatch, status):
    connections = transport(
        monkeypatch, path="/v1/chat/completions", status=status,
        raw=b"PRIVATE_RESPONSE http://private.invalid",
    )
    with pytest.raises(LLMError, match="^Local LLM request failed\\.$"):
        generate(adapter.LlamaCppBackend(model="alias", context_window_tokens=2048))
    assert len(connections) == 3
    assert connections[-1].read_size is None
    assert all(c.closed for c in connections)


@pytest.mark.parametrize("error_type", [ConnectionRefusedError, TimeoutError,
                                         OSError, HTTPException])
def test_completion_transport_errors_after_preflight(monkeypatch, error_type):
    connections = transport(
        monkeypatch, path="/v1/chat/completions",
        error=error_type("PRIVATE internal details"),
    )
    with pytest.raises(LLMError, match="^Local LLM request failed\\.$"):
        generate(adapter.LlamaCppBackend(model="alias", context_window_tokens=2048))
    assert len(connections) == 3
    assert all(c.closed for c in connections)


@pytest.mark.parametrize("path", [
    "/apply-template", "/tokenize", "/v1/chat/completions",
])
@pytest.mark.parametrize("failure", [
    ConnectionRefusedError, TimeoutError, HTTPException, 302, 400, 503,
])
def test_transport_category_at_each_endpoint(monkeypatch, path, failure, caplog):
    options = (
        {"status": failure} if isinstance(failure, int)
        else {"error": failure("PRIVATE diagnostics /internal/path")}
    )
    connections = transport(monkeypatch, path=path, **options)
    with pytest.raises(LLMTransportError) as error:
        generate(adapter.LlamaCppBackend(model="alias", context_window_tokens=2048))
    expected = (
        "Local LLM request failed." if path == "/v1/chat/completions"
        else "Local LLM preflight unavailable."
    )
    assert str(error.value) == expected
    assert connections[-1].path == path
    assert all(c.closed for c in connections)
    assert "PRIVATE" not in caplog.text


@pytest.mark.parametrize("path", [
    "/apply-template", "/tokenize", "/v1/chat/completions",
])
@pytest.mark.parametrize("raw", [b"PRIVATE invalid JSON", b"\xff", b"[]", b"{}"])
def test_response_category_at_each_endpoint(monkeypatch, path, raw, caplog):
    connections = transport(monkeypatch, path=path, raw=raw)
    with pytest.raises(LLMResponseError) as error:
        generate(adapter.LlamaCppBackend(model="alias", context_window_tokens=2048))
    if path != "/v1/chat/completions":
        assert str(error.value) == "Local LLM preflight unavailable."
    elif raw in (b"PRIVATE invalid JSON", b"\xff"):
        assert str(error.value) == "Local LLM request failed."
    else:
        assert str(error.value) == "Invalid local LLM response."
    assert connections[-1].path == path
    assert all(c.closed for c in connections)
    assert "PRIVATE" not in caplog.text


@pytest.mark.parametrize("path, raw", [
    ("/apply-template", b'{"prompt":42}'),
    ("/tokenize", b'{"tokens":[true]}'),
    ("/tokenize", b'{"tokens":[]}'),
    ("/v1/chat/completions", b'{"choices":[]}'),
    ("/v1/chat/completions", b'{"choices":[{"message":{"content":" "}}]}'),
])
def test_invalid_payload_category_survives_service(monkeypatch, path, raw):
    connections = transport(monkeypatch, path=path, raw=raw)
    service = LLMService(lambda: adapter.LlamaCppBackend(
        model="alias", context_window_tokens=2048
    ))
    with pytest.raises(LLMResponseError, match="^LLM generation failed\\.$"):
        service.generate([LLMMessage("user", "PRIVATE prompt")])
    assert connections[-1].path == path


@pytest.mark.parametrize("path", [
    "/apply-template", "/tokenize", "/v1/chat/completions",
])
def test_oversized_response_has_response_category(monkeypatch, path):
    monkeypatch.setattr(adapter, "_MAX_RESPONSE_BYTES", 100)
    connections = transport(monkeypatch, path=path, raw=b"x" * 101)
    with pytest.raises(LLMResponseError):
        generate(adapter.LlamaCppBackend(model="alias", context_window_tokens=2048))
    assert connections[-1].path == path
    assert connections[-1].read_size == 101
    assert all(c.closed for c in connections)


@pytest.mark.parametrize("error_type", [TypeError, AttributeError])
def test_adapter_does_not_wrap_programming_errors(monkeypatch, error_type):
    original = error_type("Synthetic programming defect")
    connections = transport(monkeypatch, path="/tokenize", error=original)
    with pytest.raises(error_type) as error:
        generate(adapter.LlamaCppBackend(model="alias", context_window_tokens=2048))
    assert error.value is original
    assert connections[-1].path == "/tokenize"
    assert all(c.closed for c in connections)
