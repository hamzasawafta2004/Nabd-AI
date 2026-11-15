"""Runtime-independent generation contracts; no model or network integration.

Roles keep application instructions separate from user data, but do not prevent
prompt injection. Callers must assign roles from trusted application logic.
Temperature and output limits are application guardrails, not runtime guarantees
or a context-window check. Adapters must reject unsupported settings explicitly.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Literal, Protocol


@dataclass(frozen=True)
class LLMMessage:
    role: Literal["system", "user", "assistant"]
    content: str = field(repr=False)


@dataclass(frozen=True)
class LLMGenerationConfig:
    """Temperature: 0..2; max_new_tokens: 1..4096, inclusive."""

    temperature: float = 0.0
    max_new_tokens: int = 256


@dataclass(frozen=True)
class LLMResponse:
    text: str = field(repr=False)


class LLMError(Exception):
    """A safe generation or backend initialization failure."""


class LLMTokenBudgetError(LLMError):
    """Verified prompt and output reservation exceed the context window."""


class LLMTransportError(LLMError):
    """HTTP exchange failed; this does not imply retryability."""


class LLMResponseError(LLMError):
    """The backend response violates the expected response contract."""


class LLMBackend(Protocol):
    """Adapters translate provider-specific operational failures to LLMError.

    Implementations must honor settings without silently changing them. They
    must not log private messages or output. Programming errors are not masked
    by this contract; no retries or concurrency guarantees are provided.
    """

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        config: LLMGenerationConfig,
    ) -> LLMResponse: ...


class LLMService:
    """Validate requests before lazily creating a per-instance backend.

    Pass a factory, or ``lambda: backend`` for an existing backend. This service
    performs no prompt templating, retrieval, token counting, or role promotion.
    DTOs are validated at the service boundary, including backend responses.
    """

    def __init__(self, backend_factory: Callable[[], LLMBackend]) -> None:
        if not callable(backend_factory):
            raise ValueError("Backend factory must be callable.")
        self._backend_factory = backend_factory
        self._backend: LLMBackend | None = None

    def _get_backend(self) -> LLMBackend:
        if self._backend is None:
            try:
                backend = self._backend_factory()
            except LLMTokenBudgetError:
                raise LLMTokenBudgetError(
                    "LLM backend initialization failed."
                        ) from None
            except LLMTransportError:
                raise LLMTransportError("LLM backend initialization failed.") from None
            except LLMResponseError:
                raise LLMResponseError("LLM backend initialization failed.") from None
            except (LLMError, OSError, RuntimeError, ValueError):
                raise LLMError("LLM backend initialization failed.") from None
            if not callable(getattr(backend, "generate", None)):
                raise LLMError("Invalid LLM backend.")
            self._backend = backend
        return self._backend

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        config: LLMGenerationConfig | None = None,
    ) -> LLMResponse:
        if isinstance(messages, (str, bytes)) or not isinstance(
            messages, Sequence
        ):
            raise ValueError("Messages must be a nonempty sequence of LLMMessage.")
        snapshot = tuple(messages)
        if not snapshot:
            raise ValueError("Messages must be a nonempty sequence of LLMMessage.")
        for message in snapshot:
            if not isinstance(message, LLMMessage):
                raise ValueError("Each message must be an LLMMessage.")
            if not isinstance(message.role, str) or message.role not in (
                "system", "user", "assistant"
            ):
                raise ValueError("Message role must be system, user, or assistant.")
            if not isinstance(message.content, str) or not message.content.strip():
                raise ValueError("Message content must be a nonblank string.")

        if config is None:
            config = LLMGenerationConfig()
        if not isinstance(config, LLMGenerationConfig):
            raise ValueError("Configuration must be an LLMGenerationConfig.")
        temperature = config.temperature
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not 0 <= temperature <= 2
            or not isfinite(temperature)
        ):
            raise ValueError("Temperature must be a finite number from 0 to 2.")
        tokens = config.max_new_tokens
        if isinstance(tokens, bool) or not isinstance(tokens, int) or not (
            1 <= tokens <= 4096
        ):
            raise ValueError("max_new_tokens must be an integer from 1 to 4096.")

        backend = self._get_backend()
        try:
            response = backend.generate(snapshot, config=config)
        except LLMTokenBudgetError:
            raise LLMTokenBudgetError("LLM generation failed.") from None
        except LLMTransportError:
            raise LLMTransportError("LLM generation failed.") from None
        except LLMResponseError:
            raise LLMResponseError("LLM generation failed.") from None
        except (LLMError, OSError, RuntimeError, ValueError):
            raise LLMError("LLM generation failed.") from None
        if (
            not isinstance(response, LLMResponse)
            or not isinstance(response.text, str)
            or not response.text.strip()
        ):
            raise LLMResponseError("Invalid LLM response.")
        return response
