from __future__ import annotations

import asyncio
import os
import threading
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Generator
from concurrent.futures import Future as ConcurrentFuture
from typing import Any, Generic, TypeVar

from . import _native

T = TypeVar("T")


# Python 3.11, which the SDK supports, has no syntax for type parameters.
class APIFuture(ABC, Generic[T]):  # noqa: UP046
    """A result that is on its way, for async code to await and blocking code to wait for.

    A wait that times out ends only itself: the operation goes on, and a later wait gets its
    result. Cancelling the task that awaits the future cancels the operation, and so do
    `asyncio.wait_for` and `asyncio.timeout`, which time out by cancelling that task. For a
    time limit that leaves the operation going, use `result_async(timeout=...)`; to keep it
    going when the task is cancelled, await `asyncio.shield(future)`.

    Example:
    ```python
    # In async code
    completed = await handle.generation_complete()

    # In blocking code
    completed = handle.generation_complete().result()
    ```
    """

    @abstractmethod
    async def result_async(self, timeout: float | None = None) -> T:
        """Waits for the result, as awaiting the future does, for at most `timeout` seconds.

        Raises:
            TimeoutError: The result did not arrive within `timeout`.
        """
        raise NotImplementedError

    @abstractmethod
    def result(self, timeout: float | None = None) -> T:
        """Blocks the calling thread until the result arrives, for at most `timeout`
        seconds. For blocking code: called on an event loop's thread, it blocks the loop.

        Raises:
            TimeoutError: The result did not arrive within `timeout`.
            RuntimeError: Called from a callback of `future()` before the result has
                arrived. Such a callback runs on the loop that the result arrives on.
        """
        raise NotImplementedError

    @abstractmethod
    def future(self) -> ConcurrentFuture[T]:
        """A `concurrent.futures.Future` of the result, for blocking code that works with
        standard futures: `concurrent.futures.wait`, `as_completed`, `add_done_callback`,
        or a library that takes a `Future`. Async code awaits the `APIFuture` itself, not
        the future this returns."""
        raise NotImplementedError

    async def coroutine(self) -> T:
        """This future as a coroutine, for APIs that take a coroutine rather than an
        awaitable, such as `asyncio.create_task`.

        Example:
        ```python
        task = asyncio.create_task(handle.generation_complete().coroutine())
        ```
        """
        return await self

    def __await__(self) -> Generator[Any, None, T]:
        return self.result_async().__await__()


class LoopFuture(APIFuture[T]):
    """The result of an operation that is waited for on an event loop.

    Every wait, async or blocking, shares one wait for the result on the SDK's own loop.
    """

    def __init__(self, start: Callable[[], Awaitable[T]]) -> None:
        """
        Args:
            start: Begins the wait for the result on the running event loop, which is the
                SDK's. Called once, by the first wait.
        """
        self._start = start
        # The wait that every wait shares, on the SDK's loop.
        self._future: ConcurrentFuture[T] | None = None

    async def result_async(self, timeout: float | None = None) -> T:
        shared = self._shared_wait()
        try:
            return await _wait_shielded(shared, timeout)
        except asyncio.CancelledError:
            # A cancelled task cancels the operation it waits for, as awaiting it directly
            # would; a timeout does not.
            shared.cancel()
            raise

    def result(self, timeout: float | None = None) -> T:
        future = self._shared_wait()
        if not future.done() and _on_sdk_event_loop():
            raise RuntimeError(
                "result() was called on the SDK's event loop, as a callback of future() "
                "is, and would block the loop that makes the result arrive. Call it from "
                "another thread."
            )
        return future.result(timeout)

    def future(self) -> ConcurrentFuture[T]:
        return self._shared_wait()

    def _shared_wait(self) -> ConcurrentFuture[T]:
        # Asked for even when the wait has started: in a forked child this raises, where
        # the parent's wait would never end.
        loop = sdk_event_loop()
        if self._future is None:
            self._future = asyncio.run_coroutine_threadsafe(_await(self._start), loop)
        return self._future


class ShieldedLoopFuture(LoopFuture[T]):
    """A `LoopFuture` whose waits never cancel the operation, not even a cancelled task's:
    something else stops it. A wait that ends early ends only itself, and a later wait gets
    the result.
    """

    async def result_async(self, timeout: float | None = None) -> T:
        return await _wait_shielded(self._shared_wait(), timeout)

    def future(self) -> ConcurrentFuture[T]:
        # A wait of its own, so that cancelling it ends only that wait.
        return asyncio.run_coroutine_threadsafe(
            _wait_shielded(self._shared_wait(), None), sdk_event_loop()
        )

    def _finished(self) -> bool:
        """Whether the shared wait has finished."""
        return self._future is not None and self._future.done()


async def _await(start: Callable[[], Awaitable[T]]) -> T:  # noqa: UP047
    return await start()


async def _wait_shielded(shared: ConcurrentFuture[T], timeout: float | None) -> T:  # noqa: UP047
    """The result of `shared`, waited for on the running loop for at most `timeout` seconds.
    A wait that times out or is cancelled leaves `shared` going."""
    # A wait with no time left must still get a result that has arrived, which `wait_for`
    # on Python 3.11 and 3.12 does not give a wrapped future.
    if shared.done() and not shared.cancelled():
        return shared.result()
    wait = asyncio.wrap_future(shared)
    # A failure that `shared` ends with after this wait ended goes to a later wait, so this
    # wait's copy of it must not be logged as never retrieved. `asyncio.shield` does not
    # retrieve it once the wait is cancelled, as a timeout does.
    wait.add_done_callback(_retrieve_exception)
    return await asyncio.wait_for(asyncio.shield(wait), timeout)


def _retrieve_exception(future: asyncio.Future[Any]) -> None:
    if not future.cancelled():
        future.exception()


def sdk_event_loop() -> asyncio.AbstractEventLoop:
    """The SDK's own event loop, for work that is not a caller's: it runs the waits for
    results, and logs what native code logs. Started the first time it is needed,
    it runs on a daemon thread of its own for the rest of the process.

    Raises:
        RuntimeError: This process is a fork of the one that started the loop. The SDK
            does not work in a forked child.
    """
    return _SDK_EVENT_LOOP.get()


class _SdkEventLoop:
    """The process's one SDK event loop, started with its thread the first time it is
    asked for."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        # The process that started the loop.
        self._pid: int | None = None
        self._lock = threading.Lock()

    def get(self) -> asyncio.AbstractEventLoop:
        # Read without the lock: once the loop has started, neither changes.
        if self._loop is not None:
            self._refuse_forked_child()
            return self._loop
        # Threads that make the SDK's first calls at the same time must not start a loop
        # each.
        with self._lock:
            if self._loop is None:
                loop = asyncio.new_event_loop()
                thread = threading.Thread(
                    target=loop.run_forever, name="tml-inference-loop", daemon=True
                )
                thread.start()
                _native.set_log_loop(loop)
                # The loop takes over native code's logging on its own thread. Until it
                # has, what native code logs goes to stderr, so wait for it.
                asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result()
                self._pid = os.getpid()
                self._loop = loop
            return self._loop

    def _refuse_forked_child(self) -> None:
        """A forked child has the loop but not the thread that runs it, so nothing it
        waited for there would ever arrive."""
        pid = os.getpid()
        if pid == self._pid:
            return
        raise RuntimeError(
            f"process {pid} is a fork of process {self._pid}, which started the "
            "tml-inference event loop; the SDK does not work in a forked child. Start "
            "worker processes with the spawn or forkserver method, or fork before the "
            "parent's first use of the SDK."
        )


_SDK_EVENT_LOOP = _SdkEventLoop()


def _on_sdk_event_loop() -> bool:
    """Whether the calling code runs on the SDK's event loop."""
    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        return False
    return running_loop is sdk_event_loop()
