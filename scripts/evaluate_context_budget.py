"""Compare real local RAG context budgets on fixed synthetic documents.

Requires an already running loopback llama-server with a 2048-token context.
Results are for manual review and are not automatic accuracy scores.
"""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from app.services.e5_backend import E5Backend
from app.services.embeddings import EmbeddingError, EmbeddingService
from app.services.llama_cpp_backend import LlamaCppBackend
from app.services.llm_provider import LLMError, LLMService, LLMTokenBudgetError
from app.services.rag_answer import RAGAnswerService
from app.services.retrieval_pipeline import RetrievalPipeline

BUDGETS = (1200, 3000)
DATASET = (
    {
        "id": "english_garden",
        "text": (
            "The community garden opens each spring. "
            "The volunteers tend the paths and water the plants. " * 12
            + "The garden workshop starts in April. "
            + "Members discuss planting plans and share equipment. " * 15
            + "The garden has six wooden benches."
        ),
        "questions": (
            ("direct", "When does the workshop start?", "April"),
            ("paraphrase", "How many seats are made of wood?", "six wooden benches"),
            ("absent", "What is the garden's street address?", None),
        ),
    },
    {
        "id": "arabic_library",
        "text": (
            "تفتح المكتبة أبوابها للزوار كل أسبوع. "
            "ينظم المتطوعون الكتب ويساعدون القراء في البحث. " * 12
            + "يبدأ لقاء القراءة يوم الخميس. "
            + "تقدم المكتبة أنشطة ثقافية متنوعة للزوار. " * 15
            + "تضم المكتبة ثلاث قاعات للمطالعة."
        ),
        "questions": (
            ("direct", "متى يبدأ لقاء القراءة؟", "يوم الخميس"),
            ("paraphrase", "كم غرفة مخصصة للقراءة؟", "ثلاث قاعات"),
            ("absent", "ما رقم هاتف المكتبة؟", None),
        ),
    },
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="enable real inference")
    parser.add_argument("--e5-dir", type=Path, required=True)
    parser.add_argument("--model", required=True, help="local llama-server model name")
    args = parser.parse_args()
    if not args.run:
        parser.error("Pass --run to explicitly enable real inference.")
    if not args.e5_dir.is_absolute():
        parser.error("--e5-dir must be an absolute local workspace directory.")

    backend = E5Backend(args.e5_dir)
    embeddings = EmbeddingService(lambda: backend)
    llm_backend = LlamaCppBackend(
        model=args.model, context_window_tokens=2048,
        base_url="http://127.0.0.1:18080", timeout=180.0,
    )
    llm = LLMService(lambda: llm_backend)
    records = []
    for document in DATASET:
        pipeline = RetrievalPipeline(embeddings)
        try:
            pipeline.prepare(document["text"].encode("utf-8"), document_type="txt")
        except (EmbeddingError, ValueError, RuntimeError):
            for category, question, evidence in document["questions"]:
                for budget in BUDGETS:
                    records.append({
                        "document": document["id"], "category": category,
                        "question": question, "expected_evidence": evidence,
                        "budget_chars": budget, "outcome": "preparation_failed",
                        "supporting_evidence_in_prompt": None, "answer": None,
                        "answer_status": None, "sources": None,
                        "latency_seconds": None, "answer_correct": None,
                        "abstention_correct": None,
                    })
            continue
        service = RAGAnswerService(pipeline, llm)
        for category, question, evidence in document["questions"]:
            for budget in BUDGETS:
                record = {
                    "document": document["id"], "category": category,
                    "question": question, "expected_evidence": evidence,
                    "budget_chars": budget, "outcome": None,
                    "supporting_evidence_in_prompt": None, "answer": None,
                    "answer_status": None, "sources": None,
                    "latency_seconds": None, "answer_correct": None,
                    "abstention_correct": None,
                }
                started = perf_counter()
                try:
                    result = service.answer(question, k=5, max_context_chars=budget)
                    record["outcome"] = "completed"
                    record["answer"] = result.answer
                    record["answer_status"] = result.status
                    record["sources"] = [
                        {
                            "rank": source.rank,
                            "page_number": source.result.chunk.page_number,
                            "start_char": source.result.chunk.start_char,
                            "end_char": source.result.chunk.end_char,
                        }
                        for source in result.sources
                    ]
                    if evidence is not None and result.status == "generated":
                        record["supporting_evidence_in_prompt"] = any(
                            evidence in source.result.chunk.text
                            for source in result.sources
                        )
                except LLMTokenBudgetError:
                    record["outcome"] = "llm_token_budget_exceeded"
                except (EmbeddingError, LLMError, ValueError, RuntimeError):
                    record["outcome"] = "service_failed"
                finally:
                    record["latency_seconds"] = round(perf_counter() - started, 3)
                records.append(record)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps({"context_window_tokens": 2048, "results": records},
                     ensure_ascii=False, indent=2))
    return 0 if all(item["outcome"] == "completed" for item in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
