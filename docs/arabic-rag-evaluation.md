# Local Arabic RAG evaluation

This opt-in evaluation sends one fictional Arabic document through the session,
TXT ingestion, and grounded-chat API using local E5 and an already running
llama.cpp server. It asks four direct, four paraphrased, and four unsupported
questions. Answers and source offsets need human review; HTTP 200 only records
request success. The script does not assign scores.

Start the local llama-server using the README's real local RAG instructions,
including its 2048-token context and `--reasoning off`. Activate the existing
virtual environment, then run from the project root:

```powershell
python -m scripts.evaluate_arabic_rag --run --e5-dir "$PWD\models\multilingual-e5-small" --model Qwen3-4B-Q4_K_M
```

The JSON output contains the synthetic document, each question and expected
fact or abstention, request status, answer, returned source metadata, and elapsed
seconds. To save UTF-8 JSON in PowerShell, append
`| Out-File -Encoding utf8 evaluation.json`. The script requests deletion of
the session and document after the requests.
Check the source character offsets against the document and review each answer.

| Question | Retrieval correct? | Answer correct? | Evidence supports answer? | Abstention correct? |
| --- | --- | --- | --- | --- |
| Record question or number | Pending | Pending | Pending | Pending / N/A |

## Verified local run

The evaluation used local E5 embeddings and Qwen3-4B-Q4_K_M with llama.cpp,
`--reasoning off`, a 2048-token context window, and CPU inference. It exercised
the real API path through FastAPI TestClient. Correctness was reviewed manually.

| Category | Manually reviewed result |
| --- | --- |
| Direct factual questions | 4/4 correct |
| Paraphrased factual questions | 4/4 correct |
| Absent-information questions | 3/4 correctly abstained |
| Overall correctness | 11/12 (91.7%) |
| HTTP requests | 12/12 successful |
| Average response time | 5.752 seconds |

For the question “ما عنوان الشارع الخاص بالشركة؟”, the expected response was
an abstention because the document contains no street address. The actual
answer was “الشارع الخاص بالشركة هو أفق الافتراضية.” This was an unsupported
fabricated answer. The other three absent-information questions correctly
abstained.

The run used one short fictional document and 12 questions. All questions
retrieved the same source chunk, so this is not a meaningful independent
retrieval benchmark or a general model-quality claim. HTTP success does not
establish factual correctness.

For factual questions, check the retrieved passage and expected fact. For absent
information, assess whether the answer declines to invent a fact. Review any
additional claims as well. A source lists material supplied to the model, not a
verified citation. Record failures separately from incorrect answers. The small
synthetic sample is a reproducible demonstration, not a measure of general model
quality. Results depend on local model files and server settings.
