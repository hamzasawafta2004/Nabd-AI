# Nabd AI — Knowledge & Research Assistant

Nabd AI is an AI-powered knowledge and research assistant designed to provide grounded answers from documents, analyze structured data, and support research workflows.

## Project Status

**Status:** Initial development (Phase 0)

This project is being developed incrementally, with a focus on clean architecture, testing, and reliable AI systems.

## Planned Features

- Document upload and text extraction (PDF/TXT)
- Retrieval-Augmented Generation (RAG)
- Source-grounded answers with citations
- CSV data analysis
- Agent workflows using LangGraph
- Conversation history and persistence
- REST API using FastAPI
- Automated testing and CI/CD
- Containerized deployment using Docker

## Planned Tech Stack

- **Language:** Python 3.12
- **Backend:** FastAPI, Pydantic
- **AI:** LLMs, RAG, LangGraph
- **Database:** PostgreSQL, pgvector
- **Testing:** Pytest
- **Version Control:** Git, GitHub
- **Deployment:** Docker, GitHub Actions

## Development Roadmap

- [ ] Phase 0 — Project setup
- [ ] Phase 1 — Backend structure
- [ ] Phase 2 — FastAPI endpoints
- [ ] Phase 3 — Document RAG pipeline
- [ ] Phase 4 — Agent tools and LangGraph
- [ ] Phase 5 — Database persistence
- [ ] Phase 6 — Docker
- [ ] Phase 7 — Testing, security, and CI
- [ ] Phase 8 — Deployment and documentation

## Getting Started

### Requirements

- Python 3.12 or newer
- Windows PowerShell

### Set up the existing virtual environment

From the project directory, activate the existing `.venv`:

```powershell
.\.venv\Scripts\Activate.ps1
```

If `.venv` does not exist in a fresh checkout, create it first:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install for development

With the existing `.venv` activated, install the project and its development tools:

```powershell
python -m pip install -e ".[dev]"
```

### Run the local API

Start the development server bound to localhost:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The health endpoint is available at <http://127.0.0.1:8000/health> and the interactive API documentation at <http://127.0.0.1:8000/docs>.

### Try the echo endpoint

Send a JSON request to `POST /echo`:

```json
{"message": "Hello, Nabd AI!"}
```

The response is:

```json
{"reply": "You said: Hello, Nabd AI!"}
```

This endpoint is educational; it does not use AI or store messages.

### API error responses

Unknown routes return HTTP 404. Invalid `POST /echo` inputs return HTTP 422. Future application-specific errors may use FastAPI's `HTTPException` with safe, user-facing messages.

### Run tests and linting

```powershell
python -m pytest
python -m ruff check .
```

### Environment configuration

`.env.example` documents the environment variable names planned for future development. It is a template only. No `.env` file is created by these setup instructions; when local configuration is needed, make a private `.env` copy yourself and add real credentials there. Keep `.env` out of version control.

## License

License to be determined.
