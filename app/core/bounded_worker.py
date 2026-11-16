"""Single-slot execution with immediate admission and no caller queue.

Application ownership and HTTP error mapping are intentionally left to callers.
Closing does not stop a running thread. ThreadPoolExecutor workers are non-daemon
and a hung job can prevent interpreter exit; process isolation is needed for
enforceable time limits. No arguments or worker results are logged here.
"""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from threading import RLock
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")


class WorkerBusyError(Exception):
    """The worker has no available admission."""


class WorkerClosedError(Exception):
    """The worker no longer accepts operations."""


class BoundedWorker:
    """Own one lazily started executor thread and at most one unfinished job.

    A running callable retains admission until it finishes, even if an async
    caller stops waiting. Exceptions remain on its concurrent Future.
    """

    def __init__(self) -> None:
        self._lock = RLock()
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._busy = False
        self._closed = False

    def submit(
    self,
    fn: Callable[P, T],
    *args: P.args,
    **kwargs: P.kwargs,
      ) -> Future[T]:
        """Reserve immediately or raise WorkerBusyError or WorkerClosedError."""
        if not callable(fn):
            raise ValueError("Worker operation must be callable.")
        with self._lock:
            if self._closed:
                raise WorkerClosedError("Worker is closed.")
            if self._busy:
                raise WorkerBusyError("Worker is busy.")
            self._busy = True
            try:
                future = self._executor.submit(fn, *args, **kwargs)
            except BaseException:
                self._busy = False
                raise
            future.add_done_callback(self._release)
            return future

    def _release(self, _future: Future) -> None:
        with self._lock:
            self._busy = False

    def close(self) -> None:
        """Reject new work and cancel pending work without waiting for execution."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        # Cancellation invokes completion callbacks; never hold the lock here.
        self._executor.shutdown(wait=False, cancel_futures=True)
