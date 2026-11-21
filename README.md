# Nabd AI — Knowledge & Research Assistant

Nabd AI is a local document question-answering assistant and AI engineering
portfolio project. It retrieves passages from uploaded documents and supplies
them to a local language model for grounded answers.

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

```text
Local web UI → FastAPI session and document routes → extraction → chunking
                                                  → local E5 embeddings
Question → semantic retrieval → context assembly → local llama.cpp → answer
```

Prepared document indexes are held in memory per session. Grounded chat returns
the metadata of passages supplied to the model. These are not verified citations.

*UI screenshot placeholder — a synthetic-data screenshot can be added here.*

## Project Status

**Phase 0 — Project Setup:** Complete.

**Phases 1–3:** The backend, REST API, and local in-memory RAG pipeline are implemented. The current application provides:

- A FastAPI application with `GET /health` and `POST /echo`.
- `APIRouter` modules for the API routes and Pydantic request and response models. The echo request validates `message` as a required string between 1 and 500 characters.
- `pydantic-settings` configuration for `APP_NAME`, `APP_ENV`, `DEBUG`, and `LOG_LEVEL`.
- A basic named `nabd_ai` logger helper. Application-specific events are not yet logged.
- FastAPI's default HTTP 404 response for unknown routes and HTTP 422 validation responses for invalid echo requests.
- Pytest tests and Ruff linting configuration.

The echo endpoint is educational: it returns the submitted message with a prefix and does not use AI or store messages.

## Development Roadmap

- [x] Phase 0 — Project Setup
- [x] Phase 1 — Backend Foundation
- [x] Phase 2 — REST API Development
- [x] Phase 3 — RAG Pipeline
- [ ] Phase 4 — LangGraph AI Agent
- [ ] Phase 5 — Database Persistence
- [x] Phase 6 — Docker & Containerization (API-only)
- [ ] Phase 7 — Testing, Security & CI
- [ ] Phase 8 — Deployment & Documentation

The project includes an in-memory RAG pipeline, a local llama.cpp adapter, and
session-scoped TXT ingestion and grounded chat APIs. E5 and the LLM require
explicit configuration; they are not loaded at application startup. LangGraph
agents, PostgreSQL, pgvector, CSV analysis, web search, and deployment are not
yet implemented. Phase 7 has automated tests and CI; further security and release
verification remain. Phase 8 documentation is in progress.

## Technology

- **Language:** Python 3.12
- **Backend:** FastAPI, Pydantic
- **Retrieval:** multilingual-e5-small and in-memory cosine similarity
- **Generation:** Qwen3-4B through local llama.cpp
- **Testing:** Pytest
- **Version Control:** Git, GitHub
- **Containerization and CI:** Docker, GitHub Actions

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

### Try the echo endpoint

Send this JSON body to `POST /echo`:

```json
{"message": "Hello, Nabd AI!"}
```

The response is:

```json
{"reply": "You said: Hello, Nabd AI!"}
```

### Chat endpoint status

`POST /chat` remains a placeholder and returns HTTP 503 for valid requests.
The separate `POST /v1/chat` endpoint can produce grounded answers when the
application's embedding and LLM services have been explicitly configured and a
session document has been prepared. Generated answers are not verified facts.

The versioned API supports sessions, raw TXT and PDF ingestion, grounded chat,
and session-scoped deletion. Indexes are lost when the application stops.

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

The response includes `status`, `answer`, and `sources`. Each source has a
retrieval rank, `page_number` (`null` for TXT), and character offsets into the
extracted page text. These show what was supplied as evidence; review the generated
answer for accuracy. The model can abstain or make mistakes. Stop both servers
with Ctrl+C when finished. Session indexes are temporary and process-local.

### API endpoints

The versioned API uses `X-Nabd-Session` for document and chat operations:

- `POST /v1/sessions` creates a session capability.
- `POST /v1/documents` accepts a raw UTF-8 `text/plain` body.
- `POST /v1/documents/pdf` accepts a raw `application/pdf` body.
- `POST /v1/chat` answers a question about a prepared document.
- `DELETE /v1/documents/{document_id}` and `DELETE /v1/sessions/current`
  remove the document or session.

`GET /health` is a liveness check and `GET /docs` provides interactive OpenAPI
documentation. `POST /echo` is educational. The legacy `POST /chat` returns 503
for valid requests. Invalid chat inputs use a generic 422 response.

Versioned ingestion accepts files up to 10 MiB, at most 200,000 extracted
characters and 256 chunks, and up to 50 PDF pages. The app limits upload
admission and runs preparation and chat through a single bounded worker. A busy
or unconfigured service can return 503. `POST /v1/chat` allows up to 3,000
context characters; model-aware token preflight can still reject an oversized
prompt and output reservation. Character counts are not token counts.

### Legacy document metadata endpoint

`POST /documents` accepts one PDF or UTF-8 TXT file as multipart form data. Files are limited to 10 MiB (10,485,760 bytes). A successful response contains only the sanitized filename, canonical MIME type, and byte size:

```json
{"filename": "report.pdf", "type": "application/pdf", "size": 12345}
```

The endpoint validates the extension and basic content characteristics, but does not fully validate PDF structure. Starlette may temporarily spool multipart uploads before endpoint validation. The 10 MiB limit applies to the uploaded file measured by the endpoint, not the entire HTTP request body, so it is not a complete request-size limit. The endpoint does not extract text, persist files, or perform RAG or LLM processing.

Unknown routes return HTTP 404, and invalid `POST /echo` requests return HTTP 422. Future application-specific errors may use FastAPI's `HTTPException` with safe, user-facing details.

### Run tests and linting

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
uses controlled embeddings and fake generation. Its observed evidence-in-context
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
- The Docker image is API-only and does not run the full RAG stack. LangGraph,
  PostgreSQL, pgvector, and public deployment are not implemented.

## License

License to be determined.
