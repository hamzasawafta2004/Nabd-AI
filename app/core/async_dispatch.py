"""Await app-owned worker operations without cancelling running work.

Future ingestion must acquire preparation reservations inside the callable;
future chat must acquire and release its document lease inside the callable.
Those resources must survive request cancellation until actual work completes.
This helper does not map HTTP errors or bound uploads, PDF parsing, or threads.
If the event loop closes first, completion notification is not guaranteed.
"""

import asyncio
from collections.abc import Callable
from typing import ParamSpec, TypeVar

from app.core.bounded_worker import BoundedWorker

P = ParamSpec("P")
T = TypeVar("T")


def _observe_completion(future: asyncio.Future) -> None:
    """Retrieve abandoned exceptions without changing results or logging them."""
    if not future.cancelled():
        future.exception()


async def dispatch(
    worker: BoundedWorker,
    fn: Callable[P, T],
    *args: P.args,
    **kwargs: P.kwargs,
) -> T:
    """Submit once and await without propagating caller cancellation to the job."""
    concurrent_future = worker.submit(fn, *args, **kwargs)
    wrapped = asyncio.wrap_future(concurrent_future)
    wrapped.add_done_callback(_observe_completion)
    return await asyncio.shield(wrapped)
