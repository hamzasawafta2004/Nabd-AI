"""Local interface contracts without model initialization."""

from fastapi.testclient import TestClient

from app.main import create_app


def test_local_interface_assets_and_existing_endpoints():
    app = create_app()
    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert page.headers["content-type"].startswith("text/html")
        assert page.headers["cache-control"] == "no-store"
        assert 'href="/assets/styles.css"' in page.text
        assert 'src="/assets/app.js"' in page.text
        assert 'aria-label="Delete the current document"' in page.text
        assert 'role="status"' in page.text
        assert 'id="question" dir="auto"' in page.text
        assert client.get("/assets/styles.css").status_code == 200
        javascript = client.get("/assets/app.js")
        assert javascript.status_code == 200
        assert javascript.headers["content-type"].startswith("text/javascript")
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/docs").status_code == 200
        assert client.post("/v1/sessions").status_code == 201
        assert "/" not in app.openapi()["paths"]
        assert "/assets/app.js" not in app.openapi()["paths"]


def test_interface_uses_existing_api_and_safe_dom():
    app = create_app()
    with TestClient(app) as client:
        script = client.get("/assets/app.js").text
        assert '"/v1/sessions"' in script
        assert '"/v1/sessions/current"' in script
        assert '"/v1/documents"' in script
        assert '"/v1/documents/pdf"' in script
        assert '"/v1/chat"' in script
        assert '"X-Nabd-Session"' in script
        assert '"text/plain; charset=utf-8"' in script
        assert '"application/pdf"' in script
        assert '"application/json"' in script
        assert "document_id: state.documentId" in script
        assert "textContent = text" in script
        assert 'content.dir = "auto"' in script
        assert 'identity.className = "source-identity"' in script
        assert 'offsets.className = "source-offsets"' in script
        assert 'setBusy(true, "Preparing your document…")' in script
        assert "generating an answer" in script
        assert "innerHTML" not in script
        assert "localStorage" not in script
        assert "sessionStorage" not in script
        assert "console." not in script
