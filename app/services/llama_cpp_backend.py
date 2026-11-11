"""Local-only llama.cpp HTTP adapter; the caller manages server and model.

No authentication, readiness guarantee, token budgeting, or prompt truncation is
provided. Configure thinking mode in the runtime/chat template in a later task;
this adapter never inserts /no_think or rewrites messages. Server-side context
handling must be configured separately. The timeout bounds socket operations,
not total generation time. Responses are limited to 4 MiB of JSON.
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
    """Implement LLMBackend with one fresh, closed connection per generation.

    Use LLMService(lambda: LlamaCppBackend(model=...)) for lazy integration.
    Direct calls also validate the existing provider input contract. Expected
    HTTP/JSON failures become LLMError, compatible with LLMService sanitization.
    No proxy, redirect, retry, persistent session, or environment lookup is used.
    """

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "http://127.0.0.1:18080",
        timeout: float = 120.0,
    ) -> None:
        self._host, self._port = _destination(base_url)
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Model identifier must be a nonblank string.")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not 0 < timeout <= 3600
            or not isfinite(timeout)
        ):
            raise ValueError("Timeout must be finite and within (0, 3600] seconds.")
        self._model = model
        self._timeout = timeout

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
        connection = None
        try:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(
                "utf-8"
            )
            connection = HTTPConnection(self._host, self._port, timeout=self._timeout)
            connection.request(
                "POST", "/v1/chat/completions", body=body,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
            )
            response = connection.getresponse()
            # http.client does not follow redirects; reject every non-200 status.
            if response.status != 200:
                raise LLMError("Local LLM request failed.")
            raw = response.read(_MAX_RESPONSE_BYTES + 1)
            if len(raw) > _MAX_RESPONSE_BYTES:
                raise LLMError("Invalid local LLM response.")
            data = json.loads(raw.decode("utf-8"))
        except (OSError, HTTPException, ValueError, RecursionError):
            raise LLMError("Local LLM request failed.") from None
        finally:
            if connection is not None:
                try:
                    connection.close()
                except (OSError, HTTPException):
                    pass

        if not isinstance(data, dict):
            raise LLMError("Invalid local LLM response.")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError("Invalid local LLM response.")
        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise LLMError("Invalid local LLM response.")
        return LLMResponse(content)
