"""Offline registry tests with synthetic resources and controlled clocks."""

import threading

import pytest

from app.services.document_registry import (
    DocumentRegistry,
    RegistryCapacityError,
    RegistryClosedError,
    RegistryDocumentLimitError,
    RegistryEmbeddingUnavailableError,
    RegistryInvalidDocumentError,
    RegistryNotFoundError,
    RegistryPreparationError,
)


class Clock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now


def test_capabilities_are_unique_and_owner_scoped():
    registry = DocumentRegistry()
    first, second = registry.create_session(), registry.create_session()
    resource = object()
    handle = registry.prepare_document(first, lambda: resource)
    other = registry.prepare_document(second, object)
    assert len({first, second, handle, other}) == 4
    with registry.lease(first, handle) as result:
        assert result is resource
    for session, document in [(second, handle), (first, "missing"),
                              ("missing", handle), (first, None)]:
        with pytest.raises(RegistryNotFoundError) as error:
            with registry.lease(session, document):
                pytest.fail("Invalid capability must not resolve.")
        assert str(error.value) == "Resource not found."


@pytest.mark.parametrize("keyword,value", [
    ("max_sessions", True), ("max_sessions", 0),
    ("max_documents_per_session", 1.0), ("max_documents_total", -1),
    ("max_concurrent_preparations", 0),
    ("session_idle_ttl_seconds", float("nan")),
    ("session_absolute_ttl_seconds", float("inf")),
    ("session_idle_ttl_seconds", True), ("clock", None),
])
def test_invalid_configuration(keyword, value):
    with pytest.raises(ValueError):
        DocumentRegistry(**{keyword: value})


def test_session_and_document_capacity():
    registry = DocumentRegistry(max_sessions=2, max_documents_per_session=1,
                                max_documents_total=1)
    first, second = registry.create_session(), registry.create_session()
    with pytest.raises(RegistryCapacityError):
        registry.create_session()
    handle = registry.prepare_document(first, object)
    for session in (first, second):
        with pytest.raises(RegistryCapacityError):
            registry.prepare_document(session, object)
    registry.delete_document(first, handle)
    registry.prepare_document(second, object)
    registry.delete_session(first)
    registry.create_session()


def test_preparation_failure_is_private_and_releases_capacity():
    registry = DocumentRegistry(max_documents_total=1)
    session = registry.create_session()

    def fail():
        raise RuntimeError("PRIVATE text and /private/path")

    with pytest.raises(RegistryPreparationError) as error:
        registry.prepare_document(session, fail)
    assert str(error.value) == "Document preparation failed."
    assert error.value.__suppress_context__
    registry.prepare_document(session, object)


def test_expiration_uses_idle_and_absolute_deadlines():
    clock = Clock()
    registry = DocumentRegistry(clock=clock, session_idle_ttl_seconds=10,
                                session_absolute_ttl_seconds=25)
    session = registry.create_session()
    handle = registry.prepare_document(session, object)
    for now in (9, 18, 24):
        clock.now = now
        with registry.lease(session, handle):
            pass
    clock.now = 25
    assert registry.expire() == 1
    assert registry.expire() == 0
    with pytest.raises(RegistryNotFoundError):
        with registry.lease(session, handle):
            pass
    session = registry.create_session()
    clock.now = 35
    with pytest.raises(RegistryNotFoundError):
        registry.prepare_document(session, object)


@pytest.mark.parametrize("remove", ["document", "session", "expire", "close"])
def test_lease_revocation_and_deferred_capacity(remove):
    clock = Clock()
    registry = DocumentRegistry(clock=clock, max_documents_total=1,
                                session_idle_ttl_seconds=10)
    session = registry.create_session()
    resource = object()
    handle = registry.prepare_document(session, lambda: resource)
    with registry.lease(session, handle) as held:
        if remove == "document":
            registry.delete_document(session, handle)
        elif remove == "session":
            registry.delete_session(session)
        elif remove == "expire":
            clock.now = 10
            registry.expire()
        else:
            registry.close()
        assert held is resource
        expected = RegistryClosedError if remove == "close" else RegistryNotFoundError
        with pytest.raises(expected):
            with registry.lease(session, handle):
                pass
        if remove != "close":
            target = session if remove == "document" else registry.create_session()
            with pytest.raises(RegistryCapacityError):
                registry.prepare_document(target, object)
    if remove != "close":
        registry.prepare_document(target, object)


@pytest.mark.parametrize("action", ["delete", "expire", "close"])
def test_inflight_preparation_is_reserved_and_never_resurrected(action):
    clock = Clock()
    registry = DocumentRegistry(clock=clock, max_documents_total=1,
                                session_idle_ttl_seconds=10)
    session = registry.create_session()
    second = registry.create_session()
    entered, release = threading.Event(), threading.Event()
    errors = []

    def prepare():
        entered.set()
        assert release.wait(5)
        return object()

    def worker():
        try:
            registry.prepare_document(session, prepare)
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert entered.wait(5)
        with pytest.raises(RegistryCapacityError):
            registry.prepare_document(second, object)
        if action == "delete":
            registry.delete_session(session)
        elif action == "expire":
            clock.now = 10
            registry.expire()
        else:
            registry.close()
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    expected = RegistryClosedError if action == "close" else RegistryNotFoundError
    assert len(errors) == 1 and isinstance(errors[0], expected)
    if action != "close":
        new_session = registry.create_session()
        registry.prepare_document(new_session, object)


def test_close_is_idempotent_and_instances_are_independent():
    first, second = DocumentRegistry(), DocumentRegistry()
    token = first.create_session()
    first.close()
    first.close()
    assert first.expire() == 0
    for operation in (first.create_session,
                      lambda: first.prepare_document(token, object),
                      lambda: first.delete_session(token)):
        with pytest.raises(RegistryClosedError):
            operation()
    with pytest.raises(RegistryClosedError):
        with first.lease(token, "missing"):
            pass
    second.prepare_document(second.create_session(), object)


@pytest.mark.parametrize("error_type,message", [
    (RegistryInvalidDocumentError, "Invalid document."),
    (RegistryDocumentLimitError, "Document limit exceeded."),
    (RegistryEmbeddingUnavailableError, "Embedding service unavailable."),
])
def test_typed_preparation_failure_is_sanitized_and_releases_capacity(
    error_type, message, caplog
):
    registry = DocumentRegistry(max_documents_total=1, max_documents_per_session=1)
    session = registry.create_session()
    handles = []

    def fail():
        raise error_type("PRIVATE content /private/path token")

    with pytest.raises(RegistryPreparationError) as error:
        handles.append(registry.prepare_document(session, fail))
    assert type(error.value) is error_type
    assert str(error.value) == message
    assert error.value.__suppress_context__
    assert "PRIVATE" not in caplog.text
    assert handles == []
    assert registry._occupied == registry._preparing == 0
    handle = registry.prepare_document(session, object)
    assert isinstance(handle, str)


@pytest.mark.parametrize("error_type,message", [
    (RuntimeError, "PRIVATE document limit exceeded"),
    (ValueError, "PRIVATE embedding service unavailable"),
    (RegistryPreparationError, "PRIVATE invalid document"),
])
def test_unclassified_preparation_errors_remain_generic(error_type, message):
    registry = DocumentRegistry(max_documents_total=1)
    session = registry.create_session()

    def fail():
        raise error_type(message)

    with pytest.raises(RegistryPreparationError) as error:
        registry.prepare_document(session, fail)
    assert type(error.value) is RegistryPreparationError
    assert str(error.value) == "Document preparation failed."
    assert error.value.__suppress_context__
    assert registry._occupied == registry._preparing == 0
    registry.prepare_document(session, object)


@pytest.mark.parametrize("action", ["delete", "close"])
@pytest.mark.parametrize("error_type", [
    RegistryInvalidDocumentError,
    RegistryDocumentLimitError,
    RegistryEmbeddingUnavailableError,
])
def test_typed_failure_during_deletion_or_closure_cannot_publish(action, error_type):
    registry = DocumentRegistry(max_documents_total=1)
    session = registry.create_session()
    entered, release = threading.Event(), threading.Event()
    errors, handles = [], []

    def prepare():
        entered.set()
        if not release.wait(5):
            raise RuntimeError("Preparation wait timed out.")
        raise error_type("PRIVATE source")

    def worker():
        try:
            handles.append(registry.prepare_document(session, prepare))
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert entered.wait(5)
        if action == "delete":
            registry.delete_session(session)
        else:
            registry.close()
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert handles == []
    assert len(errors) == 1 and type(errors[0]) is error_type
    assert "PRIVATE" not in str(errors[0])
    assert registry._occupied == registry._preparing == 0
    if action == "delete":
        with pytest.raises(RegistryNotFoundError):
            registry.prepare_document(session, object)
        registry.prepare_document(registry.create_session(), object)
    else:
        with pytest.raises(RegistryClosedError):
            registry.create_session()
