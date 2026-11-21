"""Synthetic context-budget evaluation; no real model or token accounting.

Recall@5 is the fraction of labeled relevant chunks retrieved. MRR is the
mean reciprocal rank of the first relevant chunk. Both exclude questions
with no relevant chunk. Context recall uses the same denominator as Recall@5.
Characters do not measure model tokens or establish real-model quality.
"""

import math

import pytest

from app.services.document_extraction import ExtractedPage
from app.services.embeddings import EmbeddedChunk
from app.services.llm_provider import LLMResponse, LLMService
from app.services.rag_answer import RAGAnswerService
from app.services.retrieval_pipeline import RetrievalPipeline
from app.services.semantic_retrieval import SemanticRetriever
from app.services.text_chunking import chunk_pages

BUDGETS = (1200, 2000, 3000)


def page(text, position):
    """Place a synthetic fact inside a 1000-character page."""
    return ("x" * position + text).ljust(1000, "x")


# Relevant chunk labels are (page number, start offset), independently of
# similarity scores. Rank orders below are deliberately controlled, not E5 data.
CASES = (
    {
        "name": "short_direct",
        "pages": [ExtractedPage(None, "The library opens on Monday.")],
        "question": "When does the library open?",
        "relevant": {(None, 0)},
        "order": [0],
        "expected": "Monday",
    },
    {
        "name": "middle_direct",
        "pages": [ExtractedPage(1, page("A garden has six gates.", 25)),
                  ExtractedPage(2, page("The workshop begins in April.", 500)),
                  ExtractedPage(3, page("The park is open daily.", 900))],
        "question": "When does the workshop begin?",
        "relevant": {(2, 0)},
        "order": [0, 1, 2],
        "expected": "April",
    },
    {
        "name": "middle_paraphrase",
        "pages": [ExtractedPage(1, page("A garden has six gates.", 25)),
                  ExtractedPage(2, page("The workshop begins in April.", 500)),
                  ExtractedPage(3, page("The park is open daily.", 900))],
        "question": "Which month starts the workshop?",
        "relevant": {(2, 0)},
        "order": [0, 1, 2],
        "expected": "April",
    },
    {
        "name": "arabic_end",
        "pages": [ExtractedPage(1, page("المكتبة مفتوحة يوميا.", 10)),
                  ExtractedPage(2, page("موعد اللقاء هو يوم الخميس.", 900))],
        "question": "متى موعد اللقاء؟",
        "relevant": {(2, 0)},
        "order": [1, 0],
        "expected": "الخميس",
    },
    {
        "name": "outside_top_five",
        "pages": [ExtractedPage(i, page(f"Section {i}.", 10))
                  for i in range(1, 6)]
                 + [ExtractedPage(6, page("The launch is in July.", 500))],
        "question": "When is the launch?",
        "relevant": {(6, 0)},
        "order": [0, 1, 2, 3, 4, 5],
        "expected": "July",
    },
    {
        "name": "absent",
        "pages": [ExtractedPage(None, "The library opens on Monday.")],
        "question": "What is the library's street address?",
        "relevant": set(),
        "order": [0],
        "expected": None,
    },
)


def ranked_results(case):
    chunks = chunk_pages(case["pages"])
    entries = []
    for index, chunk in enumerate(chunks):
        vector = [0.0] * 384
        vector[index] = 1.0
        entries.append(EmbeddedChunk(chunk, tuple(vector)))
    query = [0.0] * 384
    for rank, index in enumerate(case["order"]):
        query[index] = len(chunks) - rank
    return SemanticRetriever(entries).retrieve(query, k=5)


def label(result):
    return (result.chunk.page_number, result.chunk.start_char)


class FixedPipeline(RetrievalPipeline):
    def __init__(self, results):
        self.results = results

    def query(self, text, *, k=5):
        return self.results[:k]


class FakeLLM:
    def __init__(self, answer):
        self.answer = answer
        self.messages = None

    def generate(self, messages, *, config):
        self.messages = messages
        return LLMResponse(self.answer)


def assert_exact_frames(answer, results):
    """Parse by declared lengths so document text cannot impersonate headers."""
    context = answer.assembly.context
    position = 0
    observed = []
    while position < len(context):
        end = context.index("\n\n", position)
        header = context[position:end].splitlines()
        rank = int(header[0].removeprefix("Rank: "))
        length = int(header[-1].removeprefix("Text-Length: "))
        chunk = results[rank - 1].chunk
        start = end + 2
        assert length == len(chunk.text)
        assert context[start:start + length] == chunk.text
        assert context[start + length] == "\n"
        observed.append((rank, results[rank - 1]))
        position = start + length + 1
    assert observed == [(source.rank, source.result) for source in answer.sources]
    assert answer.assembly.used_chars == len(context)
    assert answer.assembly.included_count == len(observed)
    assert answer.assembly.omitted_count == len(results) - len(observed)


@pytest.fixture(scope="module")
def comparison_rows():
    return {}


@pytest.mark.parametrize("budget", BUDGETS)
def test_synthetic_retrieval_and_context_metrics(
    budget, record_property, comparison_rows
):
    recall_values = []
    reciprocal_ranks = []
    context_recalls = []
    counts = []
    lengths = []
    for case in CASES:
        results = ranked_results(case)
        llm = FakeLLM("Synthetic response")
        service = RAGAnswerService(FixedPipeline(results), LLMService(lambda: llm))
        answer = service.answer(case["question"], max_context_chars=budget)
        assert_exact_frames(answer, results)
        assert answer.assembly.used_chars <= budget
        assert llm.messages is not None
        assert answer.assembly.context in llm.messages[1].content
        counts.append(answer.assembly.included_count)
        lengths.append(answer.assembly.used_chars)

        relevant = case["relevant"]
        if relevant:
            retrieved = [label(result) for result in results]
            included = {label(source.result) for source in answer.sources}
            recall_values.append(len(relevant.intersection(retrieved)) / len(relevant))
            matching = [i for i, value in enumerate(retrieved, 1) if value in relevant]
            reciprocal_ranks.append(1 / matching[0] if matching else 0.0)
            context_recalls.append(len(relevant.intersection(included)) / len(relevant))
            if case["name"] == "middle_direct":
                assert (2, 0) in retrieved
                assert ((2, 0) in included) is (budget >= 3000)
            if case["name"] == "outside_top_five":
                assert (6, 0) not in retrieved and (6, 0) not in included

    metrics = {
        "budget": budget,
        "recall_at_5": sum(recall_values) / len(recall_values),
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "evidence_in_context_recall": sum(context_recalls) / len(context_recalls),
        "mean_included_chunks": sum(counts) / len(counts),
        "mean_context_chars": sum(lengths) / len(lengths),
    }
    assert math.isclose(metrics["recall_at_5"], 4 / 5)
    assert math.isclose(metrics["mrr"], 3 / 5)
    for key, value in metrics.items():
        record_property(key, value)
    comparison_rows[budget] = metrics
    if all(value in comparison_rows for value in BUDGETS):
        print("\nBudget  Recall@5  MRR    Evidence recall  Mean chunks  Mean chars")
        for value in BUDGETS:
            row = comparison_rows[value]
            print(
                f"{value:>6}  {row['recall_at_5']:>8.3f}  {row['mrr']:>5.3f}  "
                f"{row['evidence_in_context_recall']:>15.3f}  "
                f"{row['mean_included_chunks']:>11.2f}  "
                f"{row['mean_context_chars']:>10.1f}"
            )


def test_missing_evidence_and_ignored_evidence_are_distinguishable():
    case = next(item for item in CASES if item["name"] == "middle_direct")
    results = ranked_results(case)
    llm = FakeLLM("I cannot answer.")
    service = RAGAnswerService(FixedPipeline(results), LLMService(lambda: llm))
    omitted = service.answer(case["question"], max_context_chars=1200)
    present = service.answer(case["question"], max_context_chars=3000)
    assert case["expected"] not in omitted.assembly.context
    assert case["expected"] in present.assembly.context
    assert omitted.answer == present.answer == "I cannot answer."
    assert_exact_frames(omitted, results)
    assert_exact_frames(present, results)


def test_absent_answer_is_separate_from_retrieval_recall():
    case = next(item for item in CASES if item["name"] == "absent")
    results = ranked_results(case)
    llm = FakeLLM("The document does not say.")
    answer = RAGAnswerService(FixedPipeline(results), LLMService(lambda: llm)).answer(
        case["question"]
    )
    assert case["relevant"] == set()
    assert answer.status == "generated"
    assert answer.answer == "The document does not say."
    assert_exact_frames(answer, results)
