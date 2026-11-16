"""Session API tests use in-process clients and no inference services."""

import re

import pytest
from fastapi.testclient import TestClient

from app.core.resources import AppResources
from app.main import create_app
from app.services.document_registry import DocumentRegistry


def test_create_and_delete_session_without_token_leakage(caplog):
    application = create_app()
    with TestClient(application) as client:
        created = client.post("/v1/sessions")
        assert created.status_code == 201
        assert created.headers["cache-control"] == "no-store"
        assert set(created.json()) == {"session_token"}
        token = created.json()["session_token"]
        assert re.fullmatch(r"[A-Za-z0-9_-]{43}", token)
        assert token not in str(created.request.url)
        assert all(token not in value for value in created.headers.values())
        deleted = client.delete(
               "/v1/sessions/current",
               headers={"X-Nabd-Session": token},
                 )
        assert deleted.status_code == 204
        assert deleted.content == b""
        assert token not in str(deleted.request.url)
        again = client.delete("/v1/sessions/current", headers={"X-Nabd-Session": token})
        assert again.status_code == 404
        assert again.json() == {"detail": "Session not found."}
        assert token not in again.text
        assert token not in caplog.text


@pytest.mark.parametrize("headers", [
    {}, {"X-Nabd-Session": ""}, {"X-Nabd-Session": "PRIVATE_invalid"},
    {"X-Nabd-Session": "A" * 43},
    [("X-Nabd-Session", "A" * 43), ("X-Nabd-Session", "B" * 43)],
])
def test_missing_malformed_and_unknown_capabilities_are_generic(headers, caplog):
    with TestClient(create_app()) as client:
        response = client.delete("/v1/sessions/current", headers=headers)
    assert response.status_code == 404
    assert response.json() == {"detail": "Session not found."}
    assert "PRIVATE_invalid" not in response.text
    assert "PRIVATE_invalid" not in caplog.text


def test_expired_session_and_independent_apps():
    now = [0.0]
    first, second = create_app(), create_app()
    first.state.resources.registry = DocumentRegistry(
        clock=lambda: now[0], session_idle_ttl_seconds=10
    )
    with TestClient(first) as one, TestClient(second) as two:
        token = one.post("/v1/sessions").json()["session_token"]
        headers = {"X-Nabd-Session": token}
        foreign = two.delete("/v1/sessions/current", headers=headers)
        assert foreign.status_code == 404
        now[0] = 10
        expired = one.delete("/v1/sessions/current", headers=headers)
        assert expired.status_code == 404
        assert expired.json() == foreign.json() == {"detail": "Session not found."}


def test_capacity_and_closed_registry_return_generic_503():
    application = create_app()
    application.state.resources.registry = DocumentRegistry(max_sessions=1)
    with TestClient(application) as client:
        token = client.post("/v1/sessions").json()["session_token"]
        full = client.post("/v1/sessions")
        assert full.status_code == 503
        assert full.json() == {"detail": "Session unavailable."}
        application.state.resources.close()
        for response in (
            client.post("/v1/sessions"),
            client.delete("/v1/sessions/current", headers={"X-Nabd-Session": token}),
        ):
            assert response.status_code == 503
            assert response.json() == {"detail": "Session unavailable."}
            assert token not in response.text


def test_unexpected_failure_is_not_misclassified_or_exposed():
    class BrokenRegistry:
        def create_session(self):
            raise RuntimeError("PRIVATE internal path")

        def close(self):
            pass

    application = create_app()
    application.state.resources = AppResources(registry=BrokenRegistry())
    with TestClient(application, raise_server_exceptions=False) as client:
        response = client.post("/v1/sessions")
    assert response.status_code == 500
    assert "PRIVATE" not in response.text


def test_openapi_security_is_scoped_to_deletion():
    schema = create_app().openapi()
    scheme = schema["components"]["securitySchemes"]["NabdSessionCapability"]
    assert scheme["type"] == "apiKey"
    assert scheme["in"] == "header"
    assert scheme["name"] == "X-Nabd-Session"
    assert "not account authentication" in scheme["description"]
    paths = schema["paths"]
    create = paths["/v1/sessions"]["post"]
    delete = paths["/v1/sessions/current"]["delete"]
    assert create.get("security", []) == []
    assert delete["security"] == [{"NabdSessionCapability": []}]
    assert {"201", "503"} <= create["responses"].keys()
    assert {"204", "404", "503"} <= delete["responses"].keys()
    for path in ("/health", "/echo", "/documents", "/chat"):
        for operation in paths[path].values():
            assert operation.get("security", []) == []
