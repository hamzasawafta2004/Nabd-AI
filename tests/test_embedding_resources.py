"""Fake-only tests for explicit per-app embedding ownership."""

import threading

import pytest
from fastapi.testclient import TestClient

from app.core.bounded_worker import WorkerBusyError
from app.core.embedding_configuration import configure_local_e5
from app.core.resources import AppResources, EmbeddingConfigurationError
from app.main import create_app


def test_unconfigured_injection_and_one_time_configuration():
    resources = AppResources()
    try:
        assert resources.enabled is False
        with pytest.raises(EmbeddingConfigurationError, match="not configured"):
            resources.get_embedding_service()
        with pytest.raises(EmbeddingConfigurationError, match="required"):
            resources.configure_embedding_service(None)
        service = object()
        resources.configure_embedding_service(service)
        assert resources.get_embedding_service() is service
        with pytest.raises(EmbeddingConfigurationError, match="already configured"):
            resources.configure_embedding_service(object())
        assert resources.get_embedding_service() is service
    finally:
        resources.close()
    with pytest.raises(EmbeddingConfigurationError, match="closed"):
        resources.get_embedding_service()
    with pytest.raises(EmbeddingConfigurationError, match="closed"):
        resources.configure_embedding_service(object())


def test_independent_app_services_and_legacy_schema():
    first, second = create_app(), create_app()
    first_service, second_service = object(), object()
    first.state.resources.configure_embedding_service(first_service)
    second.state.resources.configure_embedding_service(second_service)
    assert first.state.resources.get_embedding_service() is first_service
    assert second.state.resources.get_embedding_service() is second_service
    assert first.openapi() == second.openapi()
    with TestClient(first) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.post("/chat", json={"message": "hello"}).status_code == 503
    with pytest.raises(EmbeddingConfigurationError, match="closed"):
        first.state.resources.get_embedding_service()
    assert second.state.resources.get_embedding_service() is second_service
    second.state.resources.close()


def test_concurrent_configuration_has_exactly_one_winner():
    resources = AppResources()
    barrier = threading.Barrier(3)
    successes, failures = [], []
    services = [object(), object()]

    def configure(service):
        try:
            barrier.wait(timeout=5)
            resources.configure_embedding_service(service)
            successes.append(service)
        except EmbeddingConfigurationError as error:
            failures.append(error)

    threads = [
    threading.Thread(target=configure, args=(service,))
    for service in services
    ]
    for thread in threads:
        thread.start()
    try:
        barrier.wait(timeout=5)
        for thread in threads:
            thread.join(5)
        assert all(not thread.is_alive() for thread in threads)
        assert len(successes) == len(failures) == 1
        assert resources.get_embedding_service() is successes[0]
    finally:
        resources.close()


def test_configuration_racing_close_never_reopens_resources():
    resources = AppResources()
    barrier = threading.Barrier(3)
    outcomes = []

    def configure():
        barrier.wait(timeout=5)
        try:
            resources.configure_embedding_service(object())
            outcomes.append("configured")
        except EmbeddingConfigurationError:
            outcomes.append("closed")

    def close():
        barrier.wait(timeout=5)
        resources.close()

    threads = [threading.Thread(target=configure), threading.Thread(target=close)]
    for thread in threads:
        thread.start()
    try:
        barrier.wait(timeout=5)
        for thread in threads:
            thread.join(5)
        assert all(not thread.is_alive() for thread in threads)
        assert len(outcomes) == 1
        with pytest.raises(EmbeddingConfigurationError, match="closed"):
            resources.get_embedding_service()
        with pytest.raises(EmbeddingConfigurationError, match="closed"):
            resources.configure_embedding_service(object())
    finally:
        resources.close()


def test_running_worker_keeps_service_after_shutdown():
    resources = AppResources()
    service = object()
    resources.configure_embedding_service(service)
    entered, release = threading.Event(), threading.Event()

    def job():
        held = resources.get_embedding_service()
        entered.set()
        if not release.wait(5):
            raise RuntimeError("Synthetic timeout")
        return held

    future = resources.worker.submit(job)
    try:
        assert entered.wait(5)
        with pytest.raises(WorkerBusyError):
            resources.worker.submit(lambda: None)
        resources.close()
        with pytest.raises(EmbeddingConfigurationError, match="closed"):
            resources.get_embedding_service()
    finally:
        release.set()
        assert future.result(timeout=5) is service
        resources.close()


def test_explicit_local_configuration_constructs_one_lazy_service(monkeypatch):
    from app.services import e5_backend, embeddings

    calls = []

    class FakeBackend:
        def __init__(self, path):
            calls.append(("backend", path))

    class FakeService:
        def __init__(self, backend_factory):
            self.factory = backend_factory
            calls.append(("service",))

    monkeypatch.setattr(e5_backend, "E5Backend", FakeBackend)
    monkeypatch.setattr(embeddings, "EmbeddingService", FakeService)
    resources = AppResources()
    try:
        configure_local_e5(resources, "synthetic local path")
        service = resources.get_embedding_service()
        assert calls == [("backend", "synthetic local path"), ("service",)]
        assert service.factory() is service.factory()
        assert calls == [("backend", "synthetic local path"), ("service",)]
    finally:
        resources.close()


def test_invalid_local_configuration_is_safe_and_not_published(monkeypatch):
    from app.services import e5_backend

    def fail(_path):
        raise ValueError("PRIVATE internal model path")

    monkeypatch.setattr(e5_backend, "E5Backend", fail)
    resources = AppResources()
    try:
        with pytest.raises(EmbeddingConfigurationError) as error:
            configure_local_e5(resources, "PRIVATE path")
        assert str(error.value) == "Invalid local embedding configuration."
        assert error.value.__suppress_context__
        with pytest.raises(EmbeddingConfigurationError, match="not configured"):
            resources.get_embedding_service()
    finally:
        resources.close()
