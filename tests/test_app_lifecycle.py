"""Factory and dependency tests; no real inference services are required."""

import builtins
import importlib.util
import socket
import subprocess
import threading
from pathlib import Path
from typing import Annotated

import pytest
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from app.api.chat import router as chat_router
from app.api.dependencies import get_resources
from app.api.document_management import router as document_management_router
from app.api.documents import router as documents_router
from app.api.echo import router as echo_router
from app.api.grounded_chat import router as grounded_chat_router
from app.api.health import router as health_router
from app.api.sessions import router as sessions_router
from app.core.bounded_worker import BoundedWorker, WorkerClosedError
from app.core.resources import AppResources
from app.main import app, create_app, get_app_name
from app.services.document_registry import DocumentRegistry, RegistryClosedError
from app.web.routes import router as web_router


def test_app_instances_own_independent_disabled_resources():
    first, second = create_app(), create_app()
    assert isinstance(app, FastAPI)
    containers = (app.state.resources, first.state.resources, second.state.resources)
    assert all(isinstance(item, AppResources) for item in containers)
    assert all(item.enabled is False for item in containers)
    assert len({id(item) for item in containers}) == 3
    assert all(isinstance(item.registry, DocumentRegistry) for item in containers)
    assert len({id(item.registry) for item in containers}) == 3
    assert all(isinstance(item.worker, BoundedWorker) for item in containers)
    assert len({id(item.worker) for item in containers}) == 3
    first.state.resources.enabled = True
    assert second.state.resources.enabled is False
    assert app.state.resources.enabled is False


def test_accessor_uses_request_application():
    for application in (create_app(), create_app()):
        request = Request({"type": "http", "app": application})
        assert get_resources(request) is application.state.resources


@pytest.mark.parametrize("invalid", [None, {}, "PRIVATE_INTERNAL_VALUE", object()])
def test_invalid_resources_have_generic_failure(invalid):
    application = create_app()
    application.state.resources = invalid
    with pytest.raises(HTTPException) as error:
        get_resources(Request({"type": "http", "app": application}))
    assert error.value.status_code == 503
    assert error.value.detail == "Application resources are unavailable."


def test_missing_resources_have_generic_failure():
    application = FastAPI()
    with pytest.raises(HTTPException) as error:
        get_resources(Request({"type": "http", "app": application}))
    assert error.value.status_code == 503
    assert error.value.detail == "Application resources are unavailable."


def test_dependency_overrides_are_app_scoped():
    first, second = create_app(), create_app()
    seen = []

    def probe(resources: Annotated[AppResources, Depends(get_resources)]):
        seen.append(resources)
        return {"enabled": resources.enabled}

    # Routes exist only on these test-created apps, never on the exported app.
    first.add_api_route("/_test/resources", probe)
    second.add_api_route("/_test/resources", probe)
    fake = AppResources(enabled=True)
    first.dependency_overrides[get_resources] = lambda: fake
    try:
        with TestClient(first) as client:
            assert client.get("/_test/resources").json() == {"enabled": True}
        with TestClient(second) as client:
            assert client.get("/_test/resources").json() == {"enabled": False}
        assert seen[0] is fake
        assert seen[1] is second.state.resources
        assert first.state.resources.enabled is False
        assert get_resources not in second.dependency_overrides
        assert get_resources not in app.dependency_overrides
    finally:
        first.dependency_overrides.clear()


def test_factory_preserves_route_order_and_full_openapi_contract():
    # Reproduce the pre-factory registration as an independent schema baseline.
    baseline = FastAPI(title=get_app_name())
    for router in (
        health_router, echo_router, documents_router, chat_router, sessions_router,
        document_management_router, grounded_chat_router, web_router,
    ):
        baseline.include_router(router)
    application = create_app()
    def direct_routes(instance):
        return [
            (route.path, route.methods) for route in instance.routes
            if hasattr(route, "path") and hasattr(route, "methods")
        ]

    assert direct_routes(application) == direct_routes(baseline)
    assert application.openapi() == baseline.openapi()
    assert app.openapi() == application.openapi()
    paths = application.openapi()["paths"]
    assert list(paths) == [
        "/health", "/echo", "/documents", "/chat",
        "/v1/sessions", "/v1/sessions/current",
        "/v1/documents",
        "/v1/documents/pdf",
        "/v1/documents/{document_id}",
        "/v1/chat",
    ]
    # Included-router wrappers need not expose path/methods. Check their actual
    # public path operations too, so filtering wrappers cannot hide differences.
    assert [(path, tuple(operations)) for path, operations in paths.items()] == [
        ("/health", ("get",)), ("/echo", ("post",)),
        ("/documents", ("post",)), ("/chat", ("post",)),
        ("/v1/sessions", ("post",)), ("/v1/sessions/current", ("delete",)),
        ("/v1/documents", ("post",)),
        ("/v1/documents/pdf", ("post",)),
        ("/v1/documents/{document_id}", ("delete",)),
        ("/v1/chat", ("post",)),
    ]
    assert set(paths["/chat"]["post"]["responses"]) == {"422", "503"}
    pdf = paths["/v1/documents/pdf"]["post"]
    assert pdf["requestBody"]["required"] is True
    assert pdf["requestBody"]["content"]["application/pdf"]["schema"] == {
        "type": "string", "format": "binary"
    }
    assert set(pdf["responses"]) == {"201", "400", "404", "413", "415", "500", "503"}
    assert pdf["responses"]["201"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/DocumentCreateResponse"
    }
    assert pdf["security"] == [{"NabdSessionCapability": []}]


@pytest.mark.parametrize("use_exported_app", [False, True])
def test_factory_and_exported_app_keep_api_behavior(use_exported_app):
    application = app if use_exported_app else create_app()
    with TestClient(application) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}
        echo = client.post("/echo", json={"message": "Hello"})
        assert echo.status_code == 200
        assert echo.json() == {"reply": "You said: Hello"}
        document = client.post(
            "/documents", files={"file": ("notes.txt", b"Synthetic text")}
        )
        assert document.status_code == 200
        assert document.json() == {
            "filename": "notes.txt", "type": "text/plain", "size": 14
        }
        chat = client.post("/chat", json={"message": "PRIVATE_QUESTION"})
        assert chat.status_code == 503
        assert chat.json() == {"detail": "Chat service is not available yet."}
        invalid_chat = client.post("/chat", json={"message": " "})
        assert invalid_chat.status_code == 422
        assert invalid_chat.json() == {"detail": "Invalid chat request."}
        for path in ("/echo", "/documents"):
            invalid = client.post(path)
            assert invalid.status_code == 422
            assert isinstance(invalid.json()["detail"], list)
        missing = client.get("/does-not-exist")
        assert missing.status_code == 404
        assert missing.json() == {"detail": "Not Found"}
        assert client.get("/docs").status_code == 200


def test_import_creation_and_lifecycle_do_not_load_services_or_connect(monkeypatch):
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        fromlist = args[2] if len(args) > 2 else kwargs.get("fromlist", ())
        forbidden_service = (
            name.startswith("app.services.")
            and name != "app.services.document_registry"
        ) or (
            name == "app.services"
            and any(item != "document_registry" for item in (fromlist or ()))
        )
        if forbidden_service or (
            name.split(".")[0] in {"torch", "transformers", "sentence_transformers"}
        ):
            pytest.fail("Application lifecycle must not import inference services.")
        return original_import(name, *args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("Application lifecycle must not connect or launch processes.")

    # Windows builds asyncio's internal socketpair using socket.connect.
    # Permit only calls made inside the original socketpair implementation,
    # on that same thread. This does not allow arbitrary loopback connections.
    internal_socketpair = threading.local()
    original_socketpair = socket.socketpair

    def allowed_socketpair(*args, **kwargs):
        previous = getattr(internal_socketpair, "active", False)
        internal_socketpair.active = True
        try:
            return original_socketpair(*args, **kwargs)
        finally:
            internal_socketpair.active = previous

    def guard_socket_call(original):
        def guarded(*args, **kwargs):
            if getattr(internal_socketpair, "active", False):
                return original(*args, **kwargs)
            return forbidden(*args, **kwargs)
        return guarded

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(socket, "socketpair", allowed_socketpair)
    for target, name in (
        (socket, "create_connection"), (socket, "getaddrinfo"),
        (socket.socket, "connect"), (socket.socket, "connect_ex"),
    ):
        monkeypatch.setattr(target, name, guard_socket_call(getattr(target, name)))
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    # Execute the entrypoint as an isolated module when this test is run,
    # without reloading or replacing the app imported by other test modules.
    path = Path(__file__).resolve().parents[1] / "app" / "main.py"
    spec = importlib.util.spec_from_file_location("_nabd_factory_test", path)
    assert spec is not None and spec.loader is not None
    isolated = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(isolated)
    assert isinstance(isolated.app, FastAPI)
    for application in (isolated.app, isolated.create_app()):
        resources = application.state.resources
        assert resources.enabled is False
        with TestClient(application) as client:
            assert application.state.resources is resources
            assert client.get("/health").json() == {"status": "ok"}
            assert resources.enabled is False
        assert application.state.resources is resources
        assert resources.enabled is False


def test_shutdown_closes_only_owning_app_and_resources_close_is_idempotent():
    first, second = create_app(), create_app()
    first_registry = first.state.resources.registry
    second_registry = second.state.resources.registry
    with TestClient(first):
        first_registry.create_session()
        second_registry.create_session()
    with pytest.raises(RegistryClosedError):
        first_registry.create_session()
    with pytest.raises(WorkerClosedError):
        first.state.resources.worker.submit(lambda: None)
    first.state.resources.close()
    first.state.resources.close()
    second_registry.create_session()
    assert second.state.resources.worker.submit(lambda: 42).result(timeout=5) == 42
    second.state.resources.close()


def test_lifespan_closes_original_resources_if_state_is_replaced():
    application = create_app()
    owned = application.state.resources
    replacement = AppResources()
    with TestClient(application):
        application.state.resources = replacement
    with pytest.raises(RegistryClosedError):
        owned.registry.create_session()
    with pytest.raises(WorkerClosedError):
        owned.worker.submit(lambda: None)
    replacement.registry.create_session()
    assert replacement.worker.submit(lambda: 1).result(timeout=5) == 1
    replacement.close()


def test_client_exception_still_closes_registry():
    application = create_app()
    registry = application.state.resources.registry
    with pytest.raises(RuntimeError, match="synthetic failure"):
        with TestClient(application):
            registry.create_session()
            raise RuntimeError("synthetic failure")
    with pytest.raises(RegistryClosedError):
        registry.create_session()
    with pytest.raises(WorkerClosedError):
        application.state.resources.worker.submit(lambda: None)


def test_second_lifespan_does_not_reopen_registry():
    application = create_app()
    registry = application.state.resources.registry
    with TestClient(application):
        registry.create_session()
    with TestClient(application) as client:
        assert application.state.resources.registry is registry
        with pytest.raises(RegistryClosedError):
            registry.create_session()
        with pytest.raises(WorkerClosedError):
            application.state.resources.worker.submit(lambda: None)
        assert client.get("/health").json() == {"status": "ok"}
    assert create_app().state.resources.registry is not registry


def test_close_order_and_worker_failure_preserves_original_error():
    calls = []
    original = RuntimeError("synthetic worker error")

    class FailingWorker:
        def close(self):
            calls.append("worker")
            raise original

    class FakeRegistry:
        def close(self):
            calls.append("registry")

    resources = AppResources(registry=FakeRegistry(), worker=FailingWorker())
    with pytest.raises(RuntimeError) as error:
        resources.close()
    assert error.value is original
    assert calls == ["worker", "registry"]


def test_close_preserves_worker_error_if_both_closes_fail():
    worker_error = RuntimeError("synthetic worker error")
    registry_error = RuntimeError("synthetic registry error")

    class FailingClose:
        def __init__(self, error):
            self.error = error

        def close(self):
            raise self.error

    resources = AppResources(
        registry=FailingClose(registry_error), worker=FailingClose(worker_error)
    )
    with pytest.raises(RuntimeError) as error:
        resources.close()
    assert error.value is worker_error
    assert error.value.__cause__ is registry_error


def test_shutdown_revokes_new_leases_but_existing_lease_can_finish():
    application = create_app()
    registry = application.state.resources.registry
    resource = object()
    session = registry.create_session()
    document = registry.prepare_document(session, lambda: resource)
    with registry.lease(session, document) as held:
        with TestClient(application):
            assert held is resource
        assert held is resource
        with pytest.raises(RegistryClosedError):
            registry.create_session()
        with pytest.raises(RegistryClosedError):
            with registry.lease(session, document):
                pytest.fail("Closed registry must not grant leases.")
        assert registry._occupied == 1
    assert registry._occupied == 0


def test_pending_preparation_cannot_publish_after_shutdown():
    application = create_app()
    registry = application.state.resources.registry
    entered, release = threading.Event(), threading.Event()
    errors = []
    handles = []

    def prepare():
        entered.set()
        if not release.wait(5):
            raise RuntimeError("Preparation wait timed out.")
        return object()

    def worker(session):
        try:
            handles.append(registry.prepare_document(session, prepare))
        except Exception as error:
            errors.append(error)

    thread = None
    try:
        with TestClient(application):
            session = registry.create_session()
            thread = threading.Thread(target=worker, args=(session,))
            thread.start()
            assert entered.wait(5)
        assert registry._occupied == 1
        with pytest.raises(RegistryClosedError):
            registry.create_session()
    finally:
        release.set()
        if thread is not None:
            thread.join(5)
    assert thread is not None and not thread.is_alive()
    assert handles == []
    assert len(errors) == 1 and isinstance(errors[0], RegistryClosedError)
    assert registry._occupied == 0
    assert registry._preparing == 0


def test_lifespan_keeps_running_worker_lease_until_job_finishes():
    application = create_app()
    resources = application.state.resources
    registry, worker = resources.registry, resources.worker
    entered, release = threading.Event(), threading.Event()
    session = registry.create_session()
    resource = object()
    handle = registry.prepare_document(session, lambda: resource)

    def job():
        with registry.lease(session, handle) as held:
            entered.set()
            if not release.wait(5):
                raise RuntimeError("Worker wait timed out.")
            return held is resource

    future = None
    try:
        with TestClient(application):
            future = worker.submit(job)
            assert entered.wait(5)
        assert registry._occupied == 1
        assert not future.done()
        with pytest.raises(WorkerClosedError):
            worker.submit(lambda: None)
        with pytest.raises(RegistryClosedError):
            with registry.lease(session, handle):
                pytest.fail("Closed registry must not grant a lease.")
    finally:
        release.set()
        if future is not None:
            assert future.result(timeout=5) is True
        resources.close()
    assert registry._occupied == 0


def test_worker_preparation_cannot_publish_after_lifespan_shutdown():
    application = create_app()
    registry = application.state.resources.registry
    worker = application.state.resources.worker
    entered, release = threading.Event(), threading.Event()
    session = registry.create_session()

    def prepare():
        entered.set()
        if not release.wait(5):
            raise RuntimeError("Preparation wait timed out.")
        return object()

    future = None
    try:
        with TestClient(application):
            future = worker.submit(registry.prepare_document, session, prepare)
            assert entered.wait(5)
        assert registry._occupied == 1
        with pytest.raises(WorkerClosedError):
            worker.submit(lambda: None)
    finally:
        release.set()
        if future is not None:
            with pytest.raises(RegistryClosedError):
                future.result(timeout=5)
        application.state.resources.close()
    assert registry._occupied == 0
    assert registry._preparing == 0
