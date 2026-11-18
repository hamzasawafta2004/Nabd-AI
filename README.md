# Nabd AI — Knowledge & Research Assistant

Nabd AI is an AI engineering project for building a knowledge and research assistant that will provide grounded answers from documents and support structured data workflows.

## Project Status

**Phase 0 — Project Setup:** Complete.

**Phase 1 — Backend Foundation:** Complete. The current application provides:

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
- [ ] Phase 3 — RAG Pipeline
- [ ] Phase 4 — LangGraph AI Agent
- [ ] Phase 5 — Database Persistence
- [ ] Phase 6 — Docker & Containerization
- [ ] Phase 7 — Testing, Security & CI
- [ ] Phase 8 — Deployment & Documentation

The project includes an in-memory RAG pipeline, a local llama.cpp adapter, and
session-scoped TXT ingestion and grounded chat APIs. E5 and the LLM require
explicit configuration; they are not loaded at application startup. LangGraph
agents, database persistence, and deployment are not yet implemented.

## Planned Tech Stack

- **Language:** Python 3.12
- **Backend:** FastAPI, Pydantic
- **AI:** LLMs, RAG, LangGraph
- **Database:** PostgreSQL, pgvector
- **Testing:** Pytest
- **Version Control:** Git, GitHub
- **Deployment:** Docker, GitHub Actions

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

### Run the local API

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

The versioned API provides `POST /v1/sessions`, `POST /v1/documents` for raw
UTF-8 TXT, `POST /v1/chat`, and session-scoped deletion endpoints. Sessions and
document indexes are held in memory and are lost when the application stops.

### Phase 3 extraction capability

An internal extraction service supports UTF-8 TXT and text-based PDF content. Scanned PDFs without extractable text are reported as having no extractable text; OCR is not supported. This service is not connected to `POST /documents`, which continues to validate uploads and return metadata only.

### Upload document metadata

`POST /documents` accepts one PDF or UTF-8 TXT file as multipart form data. Files are limited to 10 MiB (10,485,760 bytes). A successful response contains only the sanitized filename, canonical MIME type, and byte size:

```json
{"filename": "report.pdf", "type": "application/pdf", "size": 12345}
```

The endpoint validates the extension and basic content characteristics, but does not fully validate PDF structure. Starlette may temporarily spool multipart uploads before endpoint validation. The 10 MiB limit applies to the uploaded file measured by the endpoint, not the entire HTTP request body, so it is not a complete request-size limit. The endpoint does not extract text, persist files, or perform RAG or LLM processing.

Unknown routes return HTTP 404, and invalid `POST /echo` requests return HTTP 422. Future application-specific errors may use FastAPI's `HTTPException` with safe, user-facing details.

### Run tests and linting

```powershell
python -m pytest
python -m ruff check .
```

### Run the API with Docker

With Docker Desktop running, use PowerShell from the project directory:

```powershell
docker compose up --build -d
Invoke-RestMethod http://127.0.0.1:8000/health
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

## License

License to be determined.
