# Nabd AI — Knowledge & Research Assistant

Nabd AI v1.0 is a functional local AI engineering portfolio prototype. Upload a
document, ask a question in English or Arabic, and inspect which passages a
local model received as evidence. The v1.0 label describes the portfolio
milestone; the Python package version in `pyproject.toml` is 0.1.0.

## Key capabilities

- A responsive local web interface for English and Arabic questions.
- UTF-8 TXT and text-based PDF ingestion, document deletion, and grounded chat.
- Source ranks, PDF page numbers when available, and character offsets into the
  extracted page text for passages supplied to the model.
- Session-scoped in-memory indexes, multilingual E5 embeddings, and Qwen3-4B
  inference through a locally managed llama.cpp server.
- FastAPI routes with Swagger/OpenAPI, bounded local request admission,
  API-only Docker, pytest, Ruff, and GitHub Actions CI.

## Architecture

The browser uses the same FastAPI endpoints as an API client. Each prepared
index belongs to one document in one session.

```text
Prepare   TXT / PDF → text extraction → page-local chunks → E5 passage embeddings
                                                         → in-memory document index
Answer    question → E5 query embedding → cosine search of that index (top 5)
                   → whole evidence frames → RAG prompt → llama.cpp token preflight
                   → Qwen3 generation → answer + included source metadata
```

Chunks span up to 1,000 Python characters with up to 200 characters of overlap.
A source rank is its original retrieval position. PDF pages are one-based, TXT
has no page number, and offsets are zero-based with an exclusive end in the
extracted page text. Sources identify evidence supplied to the model. They do
not certify that the answer follows from it.

## Web Interface

These screenshots follow a local session using fictional data.

### Welcome Screen

Upload a UTF-8 TXT file or text-based PDF in the responsive web interface,
then ask questions about its contents.

![Nabd AI welcome screen with the document upload area and chat panel](docs/images/nabd-welcome.png)

### Document Upload

The sidebar shows the fictional `nabd-demo.txt` document marked “Ready to explore”
after preparation.

![Prepared TXT document with its ready status and delete control](docs/images/nabd-document-upload.png)

### Grounded Document Q&A

The model answers an English question about the team's technologies. Below the
answer, the source rank and character offsets identify the retrieved passage
supplied to the model. This metadata does not independently verify the answer.

![English answer naming Python, FastAPI and RAG, with source rank 1 and offsets 0–379](docs/images/nabd-english-qa.png)

### Multilingual Questions and Missing Information

The user asks about team size and location in Arabic, then about revenue in
English. In this run, the model correctly said the document lacked 2024 revenue
figures. Generated answers can be wrong, and abstention can vary across documents.

![Arabic team question followed by an English question about an undocumented revenue figure](docs/images/nabd-multilingual-qa.png)

## Original development roadmap

| Phase | Status at the local v1.0 milestone |
| --- | --- |
| 0 — Project Setup | Complete. Packaged Python project and development environment. |
| 1 — Backend Foundation | Complete. FastAPI, settings, schemas and application lifecycle. |
| 2 — REST API Development | Complete. Session, document and chat APIs alongside the original educational routes. |
| 3 — RAG Pipeline | Complete locally. TXT/PDF extraction, embedding, retrieval, evidence assembly and grounded generation. |
| 4 — LangGraph AI Agent | Deferred. The RAG workflow uses ordinary Python services. |
| 5 — Database Persistence | Deferred. Session indexes live in memory. PostgreSQL and pgvector are unimplemented. |
| 6 — Docker & Containerization | Delivered for API-only mode. Full local inference uses the native Windows setup below. |
| 7 — Testing, Security & CI | Partial. Pytest, Ruff, GitHub Actions and selected safety controls are implemented. Comprehensive production security is outside this release. |
| 8 — Deployment & Documentation | Partial. The local demo, setup guide and evaluation documentation are available. Public deployment is deferred. |

CSV analysis and web search also remain future ideas.

## Getting Started

### Requirements

- Python 3.12 or newer
- Windows PowerShell

### Set up the virtual environment

From the project directory, activate the existing `.venv`:

```powershell
.\.venv\Scripts\Activate.ps1
```

For a fresh checkout without `.venv`, create and activate it:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install for development

With `.venv` activated, install the project and development tools:

```powershell
python -m pip install -e ".[dev]"
```

### API-only development mode

Start the development server bound to localhost:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The health endpoint is available at <http://127.0.0.1:8000/health>. Interactive API documentation is available at <http://127.0.0.1:8000/docs>.

This starts the UI and API with inference unconfigured. Use the following mode
to prepare documents and generate answers. Stop the API-only server first if
it already occupies port 8000.

### Real local RAG mode

This mode uses the existing local E5 model and a separately started llama.cpp
server. It requires the optional `embeddings` dependencies in the existing
virtual environment and these local files:

- `models/multilingual-e5-small` contains the complete local
  `intfloat/multilingual-e5-small` model at revision
  `fd1525a9fd15316a2d503bf26ab031a61d056e98`.
- `models/qwen3-4b/Qwen3-4B-Q4_K_M.gguf` contains the Qwen3 model.
- `runtime/llama.cpp/bin/llama-server.exe` is the local llama.cpp server.

For a fresh environment where PyTorch and the optional embedding dependencies
are not already installed, run these commands in the activated `.venv`. The
CPU-specific PyTorch wheel source is required for the pinned CPU build.

```powershell
python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
```

```powershell
python -m pip install -e ".[dev,embeddings]"
```

From the project root, start the server in a separate PowerShell window. The
example uses llama.cpp build b12248, CPU inference, one slot, a 2048-token
context and the model name `Qwen3-4B-Q4_K_M`. The previously tested Qwen3 setup used
`--reasoning off` to avoid exhausting the generation budget on reasoning.

```powershell
.\runtime\llama.cpp\bin\llama-server.exe -m .\models\qwen3-4b\Qwen3-4B-Q4_K_M.gguf --host 127.0.0.1 --port 18080 --ctx-size 2048 --parallel 1 --n-gpu-layers 0 --reasoning off
```

After the server is ready, run this from the project root in another activated
PowerShell window. It creates one app, configures its resources, and serves
that same instance. The E5 path must be an existing absolute path within the
workspace. E5 loads on first use; configuring the LLM does not probe the server.
Default API-only startup does not configure the real models.

```powershell
@'
from pathlib import Path

import uvicorn

from app.core.embedding_configuration import configure_local_e5
from app.core.llm_configuration import configure_local_llm
from app.main import create_app

application = create_app()
configure_local_e5(
    application.state.resources, Path("models/multilingual-e5-small").resolve()
)
configure_local_llm(
    application.state.resources, model="Qwen3-4B-Q4_K_M", context_window_tokens=2048
)
uvicorn.run(application, host="127.0.0.1", port=8000, workers=1)
'@ | python -
```

Open <http://127.0.0.1:8000/>. Upload a UTF-8 TXT file or text-based PDF, ask
a question, and inspect the returned source rank, page number, and character
offsets. Use the document controls to delete it or start a new session.

The following API example is optional. In a third PowerShell window, submit
fictional Arabic text as UTF-8 bytes.
Session tokens grant access to their documents, so keep them private.

```powershell
$base = 'http://127.0.0.1:8000'
$session = Invoke-RestMethod -Method Post -Uri "$base/v1/sessions"
$headers = @{ 'X-Nabd-Session' = $session.session_token }
$text = 'تأسست شركة أفق الافتراضية سنة 2018.'
$bytes = [System.Text.Encoding]::UTF8.GetBytes($text)
$document = Invoke-RestMethod -Method Post -Uri "$base/v1/documents" -Headers $headers -ContentType 'text/plain; charset=utf-8' -Body $bytes
$body = @{ document_id = $document.document_id; message = 'متى تأسست الشركة؟' } | ConvertTo-Json -Compress
$bodyBytes = [System.Text.Encoding]::UTF8.GetBytes($body)
$answer = Invoke-RestMethod -Method Post -Uri "$base/v1/chat" -Headers $headers -ContentType 'application/json; charset=utf-8' -Body $bodyBytes
$answer | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Delete -Uri "$base/v1/documents/$($document.document_id)" -Headers $headers
Invoke-RestMethod -Method Delete -Uri "$base/v1/sessions/current" -Headers $headers
```

The chat response includes `status`, `answer` and `sources`. If no evidence
frame fits, the service returns `insufficient_evidence` without generation.
A model-written abstention still has status `generated`. Stop both servers
with Ctrl+C when finished.

### HTTP endpoints

| Method and path | Purpose |
| --- | --- |
| `GET /` | Local UI. Its CSS and JavaScript are served at `/assets/styles.css` and `/assets/app.js`. |
| `GET /health` | Liveness only. |
| `GET /docs`, `GET /redoc`, `GET /openapi.json` | Swagger UI, ReDoc and the OpenAPI schema. FastAPI also registers its Swagger OAuth redirect helper at `/docs/oauth2-redirect`. |
| `POST /echo` | Educational echo. A 1–500 character message returns `{"reply": "You said: …"}`. |
| `POST /documents` | Legacy multipart metadata check, described below. |
| `POST /chat` | Legacy placeholder. A valid request returns 503. Both chat routes return generic validation details for invalid input (422). |
| `POST /v1/sessions` | Create a session (201). Keep its bearer capability private. |
| `POST /v1/documents`, `POST /v1/documents/pdf` | Prepare raw UTF-8 `text/plain` or raw `application/pdf`, respectively. Return a document ID (201). |
| `POST /v1/chat` | Accept a document ID and question. Return answer status, text and included source metadata. |
| `DELETE /v1/documents/{document_id}`, `DELETE /v1/sessions/current` | Remove an owned document or revoke the session (204). |

Versioned document, chat and deletion requests require `X-Nabd-Session`.
Missing, expired or other-session documents yield a generic 404.

### Local resource boundaries

- **Uploads.** The two raw ingestion routes share one upload slot. ASGI ingress
  caps the delivered body at 10 MiB + 64 KiB. Each handler independently caps
  the raw file at 10 MiB. Preparation allows 200,000 extracted characters,
  256 chunks and, for PDF, 50 pages. E5 rejects inputs exceeding 512 tokens
  including its prefix and special tokens.
- **Work.** One app-owned worker admits one preparation or chat operation at
  a time. Busy requests receive 503 without queuing. If the caller stops
  waiting, an admitted job retains its slot until it finishes.
- **Sessions.** The registry allows eight sessions, two documents per session
  and eight documents total. Expiry is checked lazily after 30 minutes idle
  or four hours total. Deletion prevents new access while an existing lease
  can finish. Closing a browser tab does not guarantee immediate server cleanup.
- **Generation.** `/v1/chat` selects whole frames within 3,000 characters,
  including metadata. The adapter checks the complete templated prompt plus
  the 256-token output reservation against the configured 2,048-token slot.
  A token overflow returns 413. A character budget cannot guarantee token fit.

### Legacy document metadata endpoint

`POST /documents` accepts one PDF or UTF-8 TXT file as multipart form data. Files are limited to 10 MiB (10,485,760 bytes). A successful response contains only the sanitized filename, canonical MIME type, and byte size:

```json
{"filename": "report.pdf", "type": "application/pdf", "size": 12345}
```

The endpoint validates the extension and basic content characteristics, but does not fully validate PDF structure. Starlette may temporarily spool multipart uploads before endpoint validation. The 10 MiB limit applies to the uploaded file measured by the endpoint, not the entire HTTP request body, so it is not a complete request-size limit. The endpoint does not extract text, persist files, or perform RAG or LLM processing.

### Run tests and linting

From the activated development environment, use the same checks as GitHub
Actions. CI runs on Ubuntu with Python 3.12 for pushes and pull requests to
`main`. It installs the dev extra and disables both real-model integration
flags. Real inference and Docker are outside that workflow.

```powershell
python -m pytest
```

```powershell
python -m ruff check .
```

### Docker API-only mode

With Docker Desktop running, use PowerShell from the project directory:

```powershell
docker compose up --build -d
```

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

```powershell
docker compose down
```

API documentation is available at <http://127.0.0.1:8000/docs>. Compose binds
port 8000 to host localhost only. The container runs one Uvicorn worker because
sessions and document indexes are process-local.

This is an API-only image: it installs the base project dependencies, excludes
model weights and local runtime binaries, and does not configure or load E5 or
an LLM. Health, echo, session management, and the metadata-only upload endpoint
are available; versioned document ingestion and grounded chat require explicitly
configured services. Ingestion returns HTTP 503 when embeddings are unconfigured;
grounded chat returns HTTP 503 for an accessible document when its LLM is unavailable.
The existing llama.cpp adapter accepts loopback only, so a server on the Windows
host is not reachable through the container's own loopback address. No database
or persistence service is included.

### Environment configuration

`.env.example` documents the current setting names and includes placeholders for future configuration. The application currently reads `APP_NAME`, `APP_ENV`, `DEBUG`, and `LOG_LEVEL` from process environment variables; it does not load `.env` files. No real `.env` file is required or created by these instructions.

## Evaluation

The opt-in [Arabic RAG evaluation](docs/arabic-rag-evaluation.md) uses FastAPI
TestClient, local E5 and Qwen3, one fictional document, and 12 questions. In the
documented manual review, eight factual answers were correct and three of four
absent-information questions correctly abstained. One answer fabricated a street
address. All questions retrieved the same source chunk, so the run is not an
independent retrieval benchmark. HTTP success is not answer correctness.

The separate [synthetic context-budget test](tests/test_rag_context_evaluation.py)
compares 1,200, 2,000 and 3,000 characters using controlled embeddings and fake generation. Its observed evidence-in-context
recall was 0.40 at 1,200 characters and 0.80 at 3,000 characters. Those figures
measure the synthetic cases, not real E5 or Qwen quality. The opt-in
[real-model comparison](scripts/evaluate_context_budget.py) used two synthetic
documents and six questions at each budget. The reported run found supporting
evidence in the prompt for 3/4 answerable cases at 1,200 and 4/4 at 3,000,
with no token-budget failures in those 12 requests. It is a small observation,
not a general accuracy or context-fit guarantee. Both evaluation scripts
require `--run` and an already running local model server.

Run the Arabic evaluation from the project root with the virtual environment
active and the local llama-server running:

```powershell
python -m scripts.evaluate_arabic_rag --run --e5-dir "$PWD\models\multilingual-e5-small" --model Qwen3-4B-Q4_K_M
```

Run the separate real-model context-budget comparison:

```powershell
python -m scripts.evaluate_context_budget --run --e5-dir "$PWD\models\multilingual-e5-small" --model Qwen3-4B-Q4_K_M
```

## Limitations

- This is a local prototype designed for one Uvicorn worker. Session capabilities
  are bearer tokens, not authenticated user accounts or secure multi-user hosting.
- TXT and text-based PDF are supported. OCR and scanned-document extraction are
  not implemented. PDF parsing has no hard CPU or memory isolation.
- Sessions and indexes are in memory and disappear when the application stops.
- Generated answers may be incorrect or unsupported. Review the document and
  source metadata; a source was supplied to the model but may not support its answer.
- Docker serves the UI and API, but the image contains neither model weights
  nor a running inference backend.

## License

License to be determined.
