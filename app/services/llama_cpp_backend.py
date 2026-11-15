"""Local-only llama.cpp HTTP adapter; the caller manages server and model.

Mandatory preflight uses behavior manually verified for llama.cpp b12248 and
the local Qwen3 setup, not a universal template/tokenization guarantee. Any
model, runtime, chat-template, thinking-mode, or server-setting change requires
compatibility revalidation. The configured context window MUST match the actual
server slot (2048 in the tested setup); it is not inferred or auto-verified.
Thinking output consumes generation tokens too. A budget check cannot guarantee
completion or correctness. No authentication, readiness guarantee, or truncation
is provided. No /no_think is inserted. The timeout bounds socket operations, not
total generation time. Each JSON response is limited to 4 MiB.
"""

import json
from collections.abc import Sequence
from http.client import HTTPConnection, HTTPException
from math import isfinite
from urllib.parse import urlsplit

from app.services.llm_provider import (
    LLMError,
    LLMGenerationConfig,
    LLMMessage,
    LLMResponse,
    LLMResponseError,
    LLMTokenBudgetError,
    LLMTransportError,
)

_MAX_RESPONSE_BYTES = 4 * 1024 * 1024


def _destination(base_url: str) -> tuple[str, int]:
    """Accept only canonical literal loopback HTTP origins, optionally with /."""
    invalid = "Server URL must be an explicit HTTP loopback origin."
    if not isinstance(base_url, str) or any(
        char.isspace() or ord(char) < 32 or ord(char) == 127 for char in base_url
    ):
        raise ValueError(invalid)
    try:
        parsed = urlsplit(base_url)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        raise ValueError(invalid) from None
    if (
        parsed.scheme != "http"
        or host not in ("127.0.0.1", "::1")
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or "?" in base_url
        or "#" in base_url
    ):
        raise ValueError(invalid)
    authority = "[::1]" if host == "::1" else "127.0.0.1"
    if port is not None:
        if not 1 <= port <= 65535:
            raise ValueError(invalid)
        authority += f":{port}"
    if base_url not in (f"http://{authority}", f"http://{authority}/"):
        raise ValueError(invalid)
    return host, port if port is not None else 80


class LlamaCppBackend:
    """Implement LLMBackend with one fresh, closed connection per HTTP request.

    Supply model and context_window_tokens explicitly for lazy LLMService use.
    Direct calls also validate the existing provider input contract. Expected
    HTTP/JSON failures become LLMError, compatible with LLMService sanitization.
    No proxy, redirect, retry, persistent session, or environment lookup is used.
    """

    def __init__(
        self,
        *,
        model: str,
        context_window_tokens: int,
        base_url: str = "http://127.0.0.1:18080",
        timeout: float = 120.0,
    ) -> None:
        self._host, self._port = _destination(base_url)
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Model identifier must be a nonblank string.")
        if type(context_window_tokens) is not int or context_window_tokens < 1:
            raise ValueError("Context window must be a positive integer.")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not 0 < timeout <= 3600
            or not isfinite(timeout)
        ):
            raise ValueError("Timeout must be finite and within (0, 3600] seconds.")
        self._model = model
        self._timeout = timeout
        self._context_window_tokens = context_window_tokens

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        config: LLMGenerationConfig,
    ) -> LLMResponse:
        if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
            raise ValueError("Messages must be a nonempty message sequence.")
        snapshot = tuple(messages)
        if not snapshot:
            raise ValueError("Messages must be a nonempty message sequence.")
        for message in snapshot:
            if (
                not isinstance(message, LLMMessage)
                or not isinstance(message.role, str)
                or message.role not in ("system", "user", "assistant")
                or not isinstance(message.content, str)
                or not message.content.strip()
            ):
                raise ValueError("Invalid message role or content.")
        if not isinstance(config, LLMGenerationConfig):
            raise ValueError("Configuration must be an LLMGenerationConfig.")
        if (
            isinstance(config.temperature, bool)
            or not isinstance(config.temperature, (int, float))
            or not 0 <= config.temperature <= 2
            or not isfinite(config.temperature)
        ):
            raise ValueError("Temperature must be a finite number from 0 to 2.")
        if (
            isinstance(config.max_new_tokens, bool)
            or not isinstance(config.max_new_tokens, int)
            or not 1 <= config.max_new_tokens <= 4096
        ):
            raise ValueError("max_new_tokens must be an integer from 1 to 4096.")

        payload = {
            "model": self._model,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in snapshot
            ],
            "temperature": config.temperature,
            "max_tokens": config.max_new_tokens,
            "stream": False,
        }
        self._preflight(payload["messages"], config.max_new_tokens)
        data = self._post_json("/v1/chat/completions", payload)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMResponseError("Invalid local LLM response.")
        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError("Invalid local LLM response.")
        return LLMResponse(content)

    def _preflight(self, messages: list[dict[str, str]], output_tokens: int) -> None:
        try:
            template = self._post_json("/apply-template", {"messages": messages})
            prompt = template.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise LLMResponseError("Local LLM preflight unavailable.")
            tokenized = self._post_json(
                "/tokenize",
                {"content": prompt, "add_special": False, "parse_special": True},
            )
            tokens = tokenized.get("tokens")
            # IDs are nonnegative signed-32-bit llama token identifiers. This
            # checks representation, not vocabulary membership. Byte bounds
            # limit array size; over-budget arrays are rejected below.
            if (
                not isinstance(tokens, list)
                or not tokens
                or any(
                    type(token) is not int or not 0 <= token < 2**31
                    for token in tokens
                )
            ):
                raise LLMResponseError("Local LLM preflight unavailable.")
        except LLMTokenBudgetError:
            raise LLMTokenBudgetError("Local LLM preflight unavailable.") from None
        except LLMTransportError:
            raise LLMTransportError("Local LLM preflight unavailable.") from None
        except LLMResponseError:
            raise LLMResponseError("Local LLM preflight unavailable.") from None
        except LLMError:
            raise LLMError("Local LLM preflight unavailable.") from None
        if len(tokens) + output_tokens > self._context_window_tokens:
            raise LLMTokenBudgetError("Local LLM token budget exceeded.")

    def _post_json(self, path: str, payload: dict) -> dict:
        """Internal fixed endpoints share bounded, proxy-free HTTP protections."""
        connection = None
        try:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(
                "utf-8"
            )
            connection = HTTPConnection(self._host, self._port, timeout=self._timeout)
            connection.request(
                "POST", path, body=body,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
            )
            response = connection.getresponse()
            # http.client does not follow redirects; reject every non-200 status.
            if response.status != 200:
                raise LLMTransportError("Local LLM request failed.")
            raw = response.read(_MAX_RESPONSE_BYTES + 1)
            if len(raw) > _MAX_RESPONSE_BYTES:
                raise LLMResponseError("Invalid local LLM response.")
            try:
                data = json.loads(raw.decode("utf-8"))
            except (ValueError, RecursionError):
                raise LLMResponseError("Local LLM request failed.") from None
        except (OSError, HTTPException):
            raise LLMTransportError("Local LLM request failed.") from None
        except (ValueError, RecursionError):
            raise LLMError("Local LLM request failed.") from None
        finally:
            if connection is not None:
                try:
                    connection.close()
                except (OSError, HTTPException):
                    pass

        if not isinstance(data, dict):
            raise LLMResponseError("Invalid local LLM response.")
        return data
