"""Explicit local llama.cpp configuration without startup connections."""

from app.core.resources import AppResources, LLMConfigurationError


def configure_local_llm(
    resources: AppResources, *, model: str, context_window_tokens: int,
    base_url: str = "http://127.0.0.1:18080", timeout: float = 120.0,
) -> None:
    """Configure the existing loopback-only adapter without contacting it."""
    from app.services.llama_cpp_backend import LlamaCppBackend
    from app.services.llm_provider import LLMService

    try:
        backend = LlamaCppBackend(
            model=model, context_window_tokens=context_window_tokens,
            base_url=base_url, timeout=timeout,
        )
    except (ValueError, OSError, RuntimeError):
        raise LLMConfigurationError("Invalid local LLM configuration.") from None
    resources.configure_llm_service(LLMService(lambda: backend))
