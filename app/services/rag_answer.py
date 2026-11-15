"""Orchestrate prepared retrieval and generation without creating runtimes.

The default 1200-character evidence budget is conservative, NOT a guarantee of
fitting 2048 model tokens. Real inference with long contexts requires model-aware
preflight of the complete templated prompt and reservation of output tokens.
This layer has neither tokenizer nor truncation logic. The injected LLMService
uses its default generation configuration (256 output tokens).
"""

from dataclasses import dataclass, field
from typing import Literal

from app.services.context_assembly import ContextAssembly, assemble_context
from app.services.embeddings import EmbeddingError
from app.services.llm_provider import (
    LLMError,
    LLMResponseError,
    LLMService,
    LLMTokenBudgetError,
    LLMTransportError,
)
from app.services.rag_prompt import build_rag_messages
from app.services.retrieval_pipeline import RetrievalPipeline
from app.services.semantic_retrieval import RetrievalResult


@dataclass(frozen=True)
class RAGSource:
    """A rank in the retrieved candidates and its unchanged original result.

    Inclusion means supplied to the model, not necessarily cited or used by it.
    Chunk metadata is available provenance, not a verified external citation.
    """

    rank: int
    result: RetrievalResult = field(repr=False)


@dataclass(frozen=True)
class RAGAnswer:
    """Generated means generation occurred, not that an answer is verified.

    Uncertainty in generated text is forwarded unchanged. No semantic relevance
    or hallucination-free guarantee is made. Omitted source bodies are excluded.
    """

    status: Literal["generated", "insufficient_evidence"]
    answer: str = field(repr=False)
    sources: tuple[RAGSource, ...] = field(repr=False)
    retrieved_count: int
    assembly: ContextAssembly = field(repr=False)


def _included_sources(
    assembly: ContextAssembly, candidates: tuple[RetrievalResult, ...]
) -> tuple[RAGSource, ...]:
    """Read only generated frame headers, never scan passage text for ranks.

    Depends on assemble_context's documented header/length/newline format.
    No independent budget selection or source renumbering is performed here.
    """
    sources = []
    position = 0
    while position < len(assembly.context):
        header_end = assembly.context.index("\n\n", position)
        header = assembly.context[position:header_end].splitlines()
        rank = int(header[0].removeprefix("Rank: "))
        length = int(header[-1].removeprefix("Text-Length: "))
        sources.append(RAGSource(rank, candidates[rank - 1]))
        position = header_end + 2 + length + 1
    return tuple(sources)


class RAGAnswerService:
    """Reuse an already prepared pipeline and an externally configured LLM.

    No preparation, caching, model creation, or direct I/O happens here. Any
    inference I/O belongs to the injected services; tests use fake backends.
    """

    def __init__(
        self, pipeline: RetrievalPipeline, llm_service: LLMService
    ) -> None:
        if not isinstance(pipeline, RetrievalPipeline):
            raise ValueError("A RetrievalPipeline instance is required.")
        if not isinstance(llm_service, LLMService):
            raise ValueError("An LLMService instance is required.")
        self._pipeline = pipeline
        self._llm_service = llm_service

    def answer(
        self, question: str, *, k: int = 5, max_context_chars: int = 1200
    ) -> RAGAnswer:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a nonblank string.")
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer.")
        if type(max_context_chars) is not int or max_context_chars < 1:
            raise ValueError("max_context_chars must be a positive integer.")
        try:
            candidates = tuple(self._pipeline.query(question, k=k))
        except EmbeddingError:
            raise EmbeddingError("RAG query embedding failed.") from None
        except (OSError, RuntimeError):
            raise RuntimeError(
                "RAG retrieval failed; a prepared index is required."
            ) from None
        # Existing ValueError validation (including embedding token overflow)
        # propagates unchanged under the pipeline's privacy-safe contract.
        assembly = assemble_context(candidates, max_chars=max_context_chars)
        sources = _included_sources(assembly, candidates)
        if not sources:
            return RAGAnswer(
                "insufficient_evidence",
                "Insufficient evidence: no retrieved passage was included.",
                (), len(candidates), assembly,
            )
        messages = build_rag_messages(question, assembly)
        try:
            response = self._llm_service.generate(messages)
        except LLMTokenBudgetError:
            raise LLMTokenBudgetError("RAG generation failed.") from None
        except LLMTransportError:
            raise LLMTransportError("RAG generation failed.") from None
        except LLMResponseError:
            raise LLMResponseError("RAG generation failed.") from None
        except (LLMError, OSError, RuntimeError):
            raise LLMError("RAG generation failed.") from None
        return RAGAnswer(
            "generated", response.text, sources, len(candidates), assembly
        )
