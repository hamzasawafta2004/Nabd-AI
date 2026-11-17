"""Fake-only tests for session-scoped document deletion."""

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.document_registry import DocumentRegistry


def test_owner_delete_cross_session_and_expired_session():
    now = [0.0]
    app = create_app()
    app.state.resources.registry = DocumentRegistry(
        clock=lambda: now[0], session_idle_ttl_seconds=10
    )
    registry = app.state.resources.registry
    with TestClient(app) as client:
        owner = registry.create_session()
        other = registry.create_session()
        item = object()
        handle = registry.prepare_document(owner, lambda: item)
        url = f"/v1/documents/{handle}"
        foreign = client.delete(url, headers={"X-Nabd-Session": other})
        assert foreign.status_code == 404
        assert foreign.json() == {"detail": "Document not found."}
        with registry.lease(owner, handle) as held:
            assert held is item
            deleted = client.delete(url, headers={"X-Nabd-Session": owner})
            assert deleted.status_code == 204 and deleted.content == b""
            assert deleted.headers["cache-control"] == "no-store"
            assert registry._occupied == 1
        assert registry._occupied == 0
        repeated = client.delete(url, headers={"X-Nabd-Session": owner})
        assert repeated.status_code == 404 and repeated.json() == foreign.json()
        replacement = registry.prepare_document(owner, object)
        now[0] = 10
        expired = client.delete(
            f"/v1/documents/{replacement}", headers={"X-Nabd-Session": owner}
        )
        assert expired.status_code == 404 and expired.json() == foreign.json()


def test_missing_malformed_and_closed_session_have_safe_responses(caplog):
    app = create_app()
    registry = app.state.resources.registry
    with TestClient(app) as client:
        owner = registry.create_session()
        handle = registry.prepare_document(owner, object)
        for headers in ({}, {"X-Nabd-Session": "PRIVATE_TOKEN"}):
            response = client.delete(f"/v1/documents/{handle}", headers=headers)
            assert response.status_code == 404
            assert response.json() == {"detail": "Document not found."}
            assert "PRIVATE_TOKEN" not in response.text
        registry.close()
        response = client.delete(
            f"/v1/documents/{handle}", headers={"X-Nabd-Session": owner}
        )
        assert response.status_code == 503
        assert owner not in response.text and handle not in response.text
    assert "PRIVATE_TOKEN" not in caplog.text


def test_openapi_documents_security_and_legacy_routes():
    schema = create_app().openapi()
    operation = schema["paths"]["/v1/documents/{document_id}"]["delete"]
    assert operation["security"] == [{"NabdSessionCapability": []}]
    assert {"204", "404", "503"} <= operation["responses"].keys()
    assert "post" in schema["paths"]["/v1/documents"]
    assert "post" in schema["paths"]["/documents"]
    assert "post" in schema["paths"]["/chat"]
