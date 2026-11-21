"""Session-scoped grounded chat through the app-owned bounded worker."""

import re
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, Security

from app.api.dependencies import get_resources
from app.api.sessions import session_header
from app.core.async_dispatch import dispatch
from app.core.bounded_worker import WorkerBusyError, WorkerClosedError
from app.core.resources import AppResources, LLMConfigurationError
from app.schemas import ErrorResponse, GroundedChatRequest, GroundedChatResponse
from app.services.document_registry import RegistryClosedError, RegistryNotFoundError

router = APIRouter(prefix="/v1", tags=["grounded chat"])


class _QuestionTooLarge(Exception):
    pass


class _ServiceUnavailable(Exception):
    pass


class _GenerationFailure(Exception):
    pass


def _answer(resources: AppResources, token: str, document_id: str, message: str):
    # Import inference contracts only on an admitted worker, never at startup.
    from app.services.embeddings import EmbeddingTokenLimitError
    from app.services.llm_provider import (
        LLMError,
        LLMTokenBudgetError,
        LLMTransportError,
    )
    from app.services.rag_answer import RAGAnswerService

    with resources.registry.lease(token, document_id) as pipeline:
        try:
            llm = resources.get_llm_service()
        except LLMConfigurationError:
            raise _ServiceUnavailable() from None
        try:
            result = RAGAnswerService(pipeline, llm).answer(
                message, max_context_chars=3000
            )
        except (EmbeddingTokenLimitError, LLMTokenBudgetError):
            raise _QuestionTooLarge() from None
        except LLMTransportError:
            raise _ServiceUnavailable() from None
        except LLMError:
            raise _GenerationFailure() from None
        return GroundedChatResponse(
            status=result.status, answer=result.answer,
            sources=[{
                "rank": source.rank,
                "page_number": source.result.chunk.page_number,
                "start_char": source.result.chunk.start_char,
                "end_char": source.result.chunk.end_char,
            } for source in result.sources],
        )


@router.post(
    "/chat", response_model=GroundedChatResponse,
    responses={code: {"model": ErrorResponse, "description": description}
               for code, description in [
                   (404, "Document not found"), (413, "Input limit exceeded"),
                   (422, "Invalid chat request"), (503, "Chat unavailable"),
                   (500, "Chat failed"),
               ]},
)
async def grounded_chat(
    payload: GroundedChatRequest,
    request: Request,
    response: Response,
    resources: Annotated[AppResources, Depends(get_resources)],
    token: Annotated[str | None, Security(session_header)],
) -> GroundedChatResponse:
    """Return generated text and the metadata of included retrieved chunks."""
    no_store = {"Cache-Control": "no-store"}
    if (len(request.headers.getlist("X-Nabd-Session")) != 1 or token is None
            or re.fullmatch(r"[A-Za-z0-9_-]{43}", token) is None
            or re.fullmatch(r"[A-Za-z0-9_-]{43}", payload.document_id) is None):
        raise HTTPException(404, "Document not found.", headers=no_store)
    try:
        result = await dispatch(
            resources.worker, _answer, resources, token, payload.document_id,
            payload.message,
        )
    except RegistryNotFoundError:
        raise HTTPException(404, "Document not found.", headers=no_store) from None
    except _QuestionTooLarge:
        raise HTTPException(
            413, "Chat input limit exceeded.", headers=no_store
        ) from None
    except (
        RegistryClosedError, WorkerBusyError, WorkerClosedError, _ServiceUnavailable,
    ):
        raise HTTPException(
            503, "Chat service unavailable.", headers=no_store
        ) from None
    except _GenerationFailure:
        raise HTTPException(500, "Chat failed.", headers=no_store) from None
    except Exception:
        raise HTTPException(500, "Chat failed.", headers=no_store) from None
    response.headers["Cache-Control"] = "no-store"
    return result
