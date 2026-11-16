"""Offline async dispatch tests using synthetic work and bounded events."""

import asyncio
import threading
from concurrent.futures import Future

import pytest

from app.core.async_dispatch import dispatch
from app.core.bounded_worker import BoundedWorker, WorkerBusyError, WorkerClosedError
from app.services.document_registry import DocumentRegistry, RegistryNotFoundError


def test_result_arguments_and_worker_failure():
    async def exercise():
        worker = BoundedWorker()
        original = RuntimeError("synthetic worker failure")

        def fail():
            raise original

        try:
            assert await dispatch(worker, lambda x, *, y: x + y, 2, y=3) == 5
            with pytest.raises(RuntimeError) as error:
                await dispatch(worker, fail)
            assert error.value is original
        finally:
            worker.close()

    asyncio.run(exercise())


def test_cancelled_dispatch_retains_lease_and_admission_until_completion():
    async def exercise():
        worker, other = BoundedWorker(), BoundedWorker()
        registry = DocumentRegistry(max_documents_total=1)
        session = registry.create_session()
        resource = object()
        handle = registry.prepare_document(session, lambda: resource)
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()
        finished = threading.Event()
        calls = []

        def job():
            try:
                with registry.lease(session, handle) as held:
                    calls.append(True)
                    loop.call_soon_threadsafe(entered.set)
                    if not release.wait(5):
                        raise RuntimeError("Synthetic timeout")
                    assert held is resource
            finally:
                finished.set()

        task = asyncio.create_task(dispatch(worker, job))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            assert await dispatch(other, lambda: 7) == 7
            with pytest.raises(WorkerBusyError):
                await dispatch(worker, lambda: None)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            registry.delete_document(session, handle)
            with pytest.raises(RegistryNotFoundError):
                with registry.lease(session, handle):
                    pytest.fail("Deleted document must be unavailable.")
            assert registry._occupied == 1
            with pytest.raises(WorkerBusyError):
                await dispatch(worker, lambda: None)
            # A separate loop callback must still run while the worker is blocked.
            responsive = asyncio.Event()
            loop.call_soon(responsive.set)
            await asyncio.wait_for(responsive.wait(), 5)
        finally:
            release.set()
            assert await asyncio.to_thread(finished.wait, 5)
            registry.close()
            worker.close()
            other.close()
        assert registry._occupied == 0
        assert calls == [True]

    asyncio.run(exercise())


def test_cancellation_before_coroutine_execution_does_not_submit():
    async def exercise():
        worker = BoundedWorker()
        called = []
        try:
            task = asyncio.create_task(dispatch(worker, lambda: called.append(True)))
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert called == []
            assert await dispatch(worker, lambda: 1) == 1
        finally:
            worker.close()

    asyncio.run(exercise())


def test_cancel_near_completion_and_subsequent_admission(monkeypatch):
    async def exercise():
        worker = BoundedWorker()
        loop = asyncio.get_running_loop()
        entered, finished = asyncio.Event(), asyncio.Event()
        release = threading.Event()
        calls = []
        original_submit = worker.submit

        def tracked_submit(*args, **kwargs):
            future = original_submit(*args, **kwargs)
            future.add_done_callback(lambda _: loop.call_soon_threadsafe(finished.set))
            return future

        monkeypatch.setattr(worker, "submit", tracked_submit)

        def job():
            calls.append(True)
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(5):
                raise RuntimeError("Synthetic timeout")
            return 9

        task = asyncio.create_task(dispatch(worker, job))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.wait_for(finished.wait(), 5)
            assert calls == [True]
            assert await dispatch(worker, lambda: 10) == 10
        finally:
            release.set()
            worker.close()

    asyncio.run(exercise())


def test_abandoned_failure_is_observed_without_loop_diagnostic(monkeypatch):
    async def exercise():
        worker = BoundedWorker()
        loop = asyncio.get_running_loop()
        reports = []
        previous = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, context: reports.append(context))
        entered, observed = asyncio.Event(), asyncio.Event()
        release = threading.Event()
        original_wrap = asyncio.wrap_future

        def tracked_wrap(future):
            wrapped = original_wrap(future)
            wrapped.add_done_callback(lambda _: observed.set())
            return wrapped

        def fail():
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(5):
                raise RuntimeError("Synthetic timeout")
            raise RuntimeError("PRIVATE prompt and internal path")

        monkeypatch.setattr(asyncio, "wrap_future", tracked_wrap)
        task = asyncio.create_task(dispatch(worker, fail))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()
            await asyncio.wait_for(observed.wait(), 5)
            assert reports == []
        finally:
            release.set()
            worker.close()
            loop.set_exception_handler(previous)

    asyncio.run(exercise())


def test_closed_worker_and_close_during_running_operation():
    async def exercise():
        worker = BoundedWorker()
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()
        release = threading.Event()

        def job():
            loop.call_soon_threadsafe(entered.set)
            if not release.wait(5):
                raise RuntimeError("Synthetic timeout")
            return "finished"

        task = asyncio.create_task(dispatch(worker, job))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            worker.close()
            with pytest.raises(WorkerClosedError):
                await dispatch(worker, lambda: None)
        finally:
            release.set()
        assert await asyncio.wait_for(task, 5) == "finished"

    asyncio.run(exercise())


def test_pending_future_cancelled_by_shutdown(monkeypatch):
    async def exercise():
        worker = BoundedWorker()
        pending = Future()
        submitted = asyncio.Event()

        def fake_submit(*args, **kwargs):
            submitted.set()
            return pending

        monkeypatch.setattr(worker._executor, "submit", fake_submit)
        task = asyncio.create_task(dispatch(worker, lambda: None))
        try:
            await asyncio.wait_for(submitted.wait(), 5)
            worker.close()
            assert pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
            assert worker._busy is False
        finally:
            pending.cancel()
            worker.close()

    asyncio.run(exercise())
