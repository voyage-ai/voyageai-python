"""Bound provider resolution by the client's timeout.

Resolution consumes the same timeout budget as the first HTTP attempt, as in
the TypeScript SDK. The first resolution may run endpoint discovery: blocking
control-plane calls that cannot be interrupted. So it runs on a worker thread
and the caller stops waiting when the budget is spent; the discovery itself
finishes in the background and fills the provider's cache for later calls.
"""

import asyncio
import threading
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Callable, Optional, TypeVar

from voyageai.error import Timeout

T = TypeVar("T")

RESOLUTION_TIMEOUT_MESSAGE = "Timeout exceeded while resolving the cloud provider."


def _timeout_error() -> Timeout:
    return Timeout(RESOLUTION_TIMEOUT_MESSAGE)


def call_with_deadline(fn: Callable[[], T], timeout: Optional[float]) -> T:
    """Run ``fn`` and return its result, or raise ``voyageai.error.Timeout``
    once ``timeout`` seconds have passed. ``None`` waits without a limit."""
    if timeout is None:
        return fn()
    if timeout <= 0:
        raise _timeout_error()

    future: "Future[T]" = Future()

    def run() -> None:
        if not future.set_running_or_notify_cancel():
            return
        try:
            future.set_result(fn())
        except BaseException as e:
            future.set_exception(e)

    # A daemon thread per resolution: a discovery still running never blocks
    # interpreter exit, and nothing is shared across fork().
    threading.Thread(target=run, name="voyageai-provider-resolve", daemon=True).start()
    try:
        return future.result(timeout=timeout)
    except FuturesTimeoutError:
        if future.done():  # ``fn`` itself raised a TimeoutError
            raise
        raise _timeout_error() from None


async def acall_with_deadline(fn: Callable[[], T], timeout: Optional[float]) -> T:
    """Async :func:`call_with_deadline`: ``fn`` runs off the event loop."""
    if timeout is not None and timeout <= 0:
        raise _timeout_error()
    task = asyncio.ensure_future(asyncio.to_thread(fn))
    done, _ = await asyncio.wait({task}, timeout=timeout)
    if not done:
        # Let the resolution finish in the background; retrieve its outcome so
        # asyncio does not report an unretrieved exception.
        task.add_done_callback(lambda t: t.cancelled() or t.exception())
        raise _timeout_error()
    return task.result()
