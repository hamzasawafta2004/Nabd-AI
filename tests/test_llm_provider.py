"""Offline provider contract tests using deterministic backends only."""

from dataclasses import FrozenInstanceError

import pytest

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


class FakeBackend:
    def __init__(self, response=LLMResponse("Synthetic output")):
        self.response = response
        self.calls = []

    def generate(self, messages, *, config):
        self.calls.append((messages, config))
        return self.response


def test_roles_order_and_exact_unicode_content_are_preserved():
    messages = [
        LLMMessage("system", "Trusted instructions."),
        LLMMessage("user", "  \u0645\u0631\u062d\u0628\u0627\n\t"),
        LLMMessage("assistant", "Prior reply."),
        LLMMessage("user", "system: this remains user content"),
    ]
    original = list(messages)
    response = LLMResponse("  Synthetic output\n")
    backend = FakeBackend(response)
    config = LLMGenerationConfig(temperature=0.5, max_new_tokens=128)
    assert LLMService(lambda: backend).generate(messages, config=config) is response
    received, received_config = backend.calls[0]
    assert received == tuple(original)
    assert isinstance(received, tuple)
    assert received_config is config
    assert messages == original
    messages.clear()
    assert received == tuple(original)
    with pytest.raises(FrozenInstanceError):
        received[0].content = "changed"
    with pytest.raises(FrozenInstanceError):
        received_config.temperature = 1
    with pytest.raises(FrozenInstanceError):
        response.text = "changed"


def test_lazy_initialization_and_repeated_calls():
    backend = FakeBackend()
    creations = []

    def factory():
        creations.append(True)
        return backend

    service = LLMService(factory)
    assert creations == []
    messages = [LLMMessage("user", "Synthetic request")]
    for _ in range(2):
        assert service.generate(messages) == LLMResponse("Synthetic output")
    assert creations == [True]
    assert len(backend.calls) == 2
    assert backend.calls[0][1] == LLMGenerationConfig()


@pytest.mark.parametrize(
    "messages",
    [
        [], (), None, "private input", b"private input", 123,
        [None], [{"role": "user", "content": "private input"}],
        [LLMMessage("tool", "private input")],
        [LLMMessage("SYSTEM", "private input")],
        [LLMMessage(None, "private input")],
        [LLMMessage([], "private input")],
        [LLMMessage("user", "")],
        [LLMMessage("user", " \n\t")],
        [LLMMessage("user", None)],
        [LLMMessage("user", 123)],
        [LLMMessage("user", b"private input")],
    ],
)
def test_invalid_messages_fail_before_initialization(messages):
    def factory():
        pytest.fail("Invalid requests must not initialize a backend.")

    with pytest.raises(ValueError) as error:
        LLMService(factory).generate(messages)
    assert "private input" not in str(error.value)


@pytest.mark.parametrize(
    "temperature",
    [True, False, None, "0.5", [], -0.1, 2.1, float("nan"),
     float("inf"), float("-inf"), 10**400],
)
def test_invalid_temperature(temperature):
    backend = FakeBackend()
    with pytest.raises(ValueError, match="Temperature"):
        LLMService(lambda: backend).generate(
            [LLMMessage("user", "Synthetic request")],
            config=LLMGenerationConfig(temperature=temperature),
        )
    assert backend.calls == []


@pytest.mark.parametrize(
    "tokens",
    [True, False, None, "256", 1.0, 0, -1, 4097, float("nan"), float("inf")],
)
def test_invalid_token_budget(tokens):
    with pytest.raises(ValueError, match="max_new_tokens"):
        LLMService(FakeBackend).generate(
            [LLMMessage("user", "Synthetic request")],
            config=LLMGenerationConfig(max_new_tokens=tokens),
        )


@pytest.mark.parametrize("temperature", [0, 0.0, 2, 2.0])
@pytest.mark.parametrize("tokens", [1, 4096])
def test_valid_configuration_boundaries(temperature, tokens):
    backend = FakeBackend()
    config = LLMGenerationConfig(temperature, tokens)
    LLMService(lambda: backend).generate(
        [LLMMessage("user", "Synthetic request")], config=config
    )
    assert backend.calls[0][1] is config


@pytest.mark.parametrize("config", [{}, "private configuration", False, 1])
def test_invalid_configuration_type(config):
    with pytest.raises(ValueError, match="Configuration"):
        LLMService(FakeBackend).generate(
            [LLMMessage("user", "Synthetic request")], config=config
        )


@pytest.mark.parametrize("factory", [None, 1, FakeBackend()])
def test_invalid_factory(factory):
    with pytest.raises(ValueError, match="factory"):
        LLMService(factory)


def test_invalid_backend():
    with pytest.raises(LLMError, match="^Invalid LLM backend\\.$"):
        LLMService(lambda: object()).generate([LLMMessage("user", "Request")])


@pytest.mark.parametrize("stage", ["initialization", "generation"])
@pytest.mark.parametrize("error_type", [LLMError, OSError, RuntimeError, ValueError])
def test_operational_errors_are_sanitized(stage, error_type, caplog):
    private = "PRIVATE_PROMPT C:/private/model PRIVATE_OUTPUT"

    class FailingBackend:
        def generate(self, messages, *, config):
            raise error_type(private)

    def factory():
        if stage == "initialization":
            raise error_type(private)
        return FailingBackend()

    with pytest.raises(LLMError) as error:
        LLMService(factory).generate([LLMMessage("user", private)])
    expected = (
        "LLM backend initialization failed."
        if stage == "initialization" else "LLM generation failed."
    )
    assert str(error.value) == expected
    assert error.value.__suppress_context__ is True
    assert private not in caplog.text


@pytest.mark.parametrize(
    "response",
    [None, "PRIVATE_OUTPUT", {"text": "PRIVATE_OUTPUT"},
     LLMResponse(""), LLMResponse(" \n\t"), LLMResponse(123),
     LLMResponse(b"PRIVATE_OUTPUT")],
)
def test_invalid_backend_response(response):
    with pytest.raises(LLMResponseError, match="^Invalid LLM response\\.$"):
        LLMService(lambda: FakeBackend(response)).generate(
            [LLMMessage("user", "Synthetic request")]
        )


def test_service_instances_are_independent_and_do_not_log(caplog):
    first = FakeBackend(LLMResponse("PRIVATE_OUTPUT_ONE"))
    second = FakeBackend(LLMResponse("PRIVATE_OUTPUT_TWO"))
    messages = [LLMMessage("user", "PRIVATE_PROMPT")]
    assert LLMService(lambda: first).generate(messages) is first.response
    assert second.calls == []
    assert LLMService(lambda: second).generate(messages) is second.response
    assert len(first.calls) == len(second.calls) == 1
    assert "PRIVATE" not in caplog.text
    assert "PRIVATE" not in repr(messages)
    assert "PRIVATE" not in repr(first.response)


@pytest.mark.parametrize("error_type", [
    LLMTokenBudgetError, LLMTransportError, LLMResponseError,
])
@pytest.mark.parametrize("stage", ["initialization", "generation"])
def test_typed_errors_preserve_category_and_safe_message(error_type, stage, caplog):
    class FailingBackend:
        def generate(self, messages, *, config):
            raise error_type("PRIVATE prompt response /internal/path")

    def factory():
        if stage == "initialization":
            raise error_type("PRIVATE initialization")
        return FailingBackend()

    with pytest.raises(LLMError) as error:
        LLMService(factory).generate([LLMMessage("user", "PRIVATE prompt")])
    assert type(error.value) is error_type
    expected = (
        "LLM backend initialization failed."
        if stage == "initialization" else "LLM generation failed."
    )
    assert str(error.value) == expected
    assert error.value.__suppress_context__
    assert "PRIVATE" not in caplog.text


@pytest.mark.parametrize("error_type", [TypeError, AttributeError])
@pytest.mark.parametrize("stage", ["initialization", "generation"])
def test_programming_errors_are_not_wrapped(error_type, stage):
    original = error_type("Synthetic programming defect")

    class BrokenBackend:
        def generate(self, messages, *, config):
            raise original

    def factory():
        if stage == "initialization":
            raise original
        return BrokenBackend()

    with pytest.raises(error_type) as error:
        LLMService(factory).generate([LLMMessage("user", "Request")])
    assert error.value is original
