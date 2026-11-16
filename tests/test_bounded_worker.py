"""Deterministic offline tests for single-slot worker ownership."""

import asyncio
import threading
from concurrent.futures import Future

import pytest

from app.core.bounded_worker import BoundedWorker, WorkerBusyError, WorkerClosedError
from app.services.document_registry import DocumentRegistry, RegistryNotFoundError


def test_success_releases_admission_and_preserves_arguments():
    worker = BoundedWorker()
    try:
        future = worker.submit(lambda value, *, suffix: value + suffix, "a", suffix="b")
        assert future.result(timeout=5) == "ab"
        released = threading.Event()
        future.add_done_callback(lambda _: released.set())
        assert released.wait(5)
        assert worker.submit(lambda: 42).result(timeout=5) == 42
    finally:
        worker.close()


def test_busy_rejects_without_running_and_close_does_not_wait():
    worker = BoundedWorker()
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    ran = threading.Event()

    def job():
        entered.set()
        if not release.wait(5):
            raise RuntimeError("Timed out")
        return 42

    future = worker.submit(job)
    closer = None
    try:
        assert entered.wait(5)
        with pytest.raises(WorkerBusyError) as error:
            worker.submit(ran.set, "PRIVATE prompt")
        assert "PRIVATE" not in str(error.value)
        closer = threading.Thread(target=lambda: (worker.close(), closed.set()))
        closer.start()
        assert closed.wait(5)
        with pytest.raises(WorkerClosedError) as error:
            worker.submit(ran.set, "PRIVATE token")
        assert "PRIVATE" not in str(error.value)
        assert not ran.is_set()
        worker.close()
    finally:
        release.set()
        assert future.result(timeout=5) == 42
        if closer is not None:
            closer.join(5)
    assert closer is not None and not closer.is_alive()


def test_failures_release_admission_without_masking_errors():
    worker = BoundedWorker()
    try:
        for _ in range(3):
            def fail():
                raise RuntimeError("synthetic failure")

            future = worker.submit(fail)
            done = threading.Event()
            future.add_done_callback(lambda _: done.set())
            with pytest.raises(RuntimeError, match="synthetic failure"):
                future.result(timeout=5)
            assert done.wait(5)
        assert worker.submit(lambda: "ok").result(timeout=5) == "ok"
    finally:
        worker.close()


def test_submission_failure_releases_reservation(monkeypatch):
    worker = BoundedWorker()
    original = worker._executor.submit

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic submit failure")

    try:
        monkeypatch.setattr(worker._executor, "submit", fail)
        with pytest.raises(RuntimeError, match="submit failure"):
            worker.submit(lambda: None)
        monkeypatch.setattr(worker._executor, "submit", original)
        assert worker.submit(lambda: 7).result(timeout=5) == 7
    finally:
        worker.close()


def test_prestart_cancellation_releases_admission(monkeypatch):
    worker = BoundedWorker()
    pending = Future()
    original = worker._executor.submit
    invoked = threading.Event()
    try:
        monkeypatch.setattr(worker._executor, "submit", lambda *a, **kw: pending)
        assert worker.submit(invoked.set) is pending
        assert pending.cancel()
        monkeypatch.setattr(worker._executor, "submit", original)
        assert worker.submit(lambda: 9).result(timeout=5) == 9
        assert not invoked.is_set()
    finally:
        worker.close()


def test_submit_close_race_is_serialized(monkeypatch):
    worker = BoundedWorker()
    entered, release = threading.Event(), threading.Event()
    original = worker._executor.submit
    futures, errors = [], []

    def delayed_submit(*args, **kwargs):
        entered.set()
        if not release.wait(5):
            raise RuntimeError("Timed out")
        return original(*args, **kwargs)

    def submitter():
        try:
            futures.append(worker.submit(lambda: 1))
        except Exception as error:
            errors.append(error)

    monkeypatch.setattr(worker._executor, "submit", delayed_submit)
    submit_thread = threading.Thread(target=submitter)
    close_thread = threading.Thread(target=worker.close)
    submit_thread.start()
    try:
        assert entered.wait(5)
        close_thread.start()
    finally:
        release.set()
        submit_thread.join(5)
        if close_thread.ident is not None:
            close_thread.join(5)
        worker.close()
    assert not submit_thread.is_alive() and not close_thread.is_alive()
    assert not errors and len(futures) == 1
    if not futures[0].cancelled():
        assert futures[0].result(timeout=5) == 1
    with pytest.raises(WorkerClosedError):
        worker.submit(lambda: None)


def test_independent_workers():
    first, second = BoundedWorker(), BoundedWorker()
    entered, release = threading.Event(), threading.Event()

    def blocked():
        entered.set()
        return release.wait(5)

    future = first.submit(blocked)
    try:
        assert entered.wait(5)
        assert second.submit(lambda: "independent").result(timeout=5) == "independent"
    finally:
        release.set()
        assert future.result(timeout=5)
        first.close()
        second.close()


def test_cancelled_async_wait_keeps_worker_and_registry_lease():
    worker = BoundedWorker()
    registry = DocumentRegistry(max_documents_total=1)
    session = registry.create_session()
    resource = object()
    handle = registry.prepare_document(session, lambda: resource)
    entered, release = threading.Event(), threading.Event()

    def job():
        with registry.lease(session, handle) as held:
            entered.set()
            if not release.wait(5):
                raise RuntimeError("Timed out")
            assert held is resource

    async def exercise():
        future = worker.submit(job)
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            wrapped = asyncio.wrap_future(future)
            wrapped.cancel()
            with pytest.raises(asyncio.CancelledError):
                await wrapped
            registry.delete_document(session, handle)
            with pytest.raises(RegistryNotFoundError):
                with registry.lease(session, handle):
                    pass
            with pytest.raises(WorkerBusyError):
                worker.submit(lambda: None)
            assert registry._occupied == 1
        finally:
            release.set()
            await asyncio.to_thread(future.result, 5)
            registry.close()
            worker.close()
        assert registry._occupied == 0

    asyncio.run(exercise())
