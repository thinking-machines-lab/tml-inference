from __future__ import annotations

import asyncio
import os
import threading
from typing import Literal, assert_never

import pytest
from tml_inference._api_future import LoopFuture, ShieldedLoopFuture, sdk_event_loop


# A callback of `future()` runs on the SDK's own loop, which is the loop every result
# arrives on. A `result()` that blocked there would never return, and would stop every
# other generation of the process with it.
def test_result_refuses_to_block_the_sdk_event_loop() -> None:
    pending: LoopFuture[None] = LoopFuture(lambda: asyncio.get_running_loop().create_future())

    async def read_on_the_sdk_loop() -> None:
        pending.result()

    reading = asyncio.run_coroutine_threadsafe(read_on_the_sdk_loop(), sdk_event_loop())

    with pytest.raises(RuntimeError):
        reading.result(timeout=10)
    pending.future().cancel()


# The SDK's loop does not run in a forked child, so a wait that the parent had started
# would never end there. The child must get an error, not a hang.
@pytest.mark.skipif(not hasattr(os, "fork"), reason="the platform cannot fork")
def test_a_wait_started_before_a_fork_is_refused_in_the_child() -> None:
    pending: LoopFuture[None] = LoopFuture(lambda: asyncio.get_running_loop().create_future())
    pending.future()

    pid = os.fork()
    if pid == 0:
        try:
            pending.result(timeout=5)
        except RuntimeError:
            os._exit(0)
        except BaseException:
            os._exit(1)
        os._exit(2)
    _, status = os.waitpid(pid, 0)
    pending.future().cancel()

    assert os.waitstatus_to_exitcode(status) == 0


class _HeldOperation:
    """An operation that waits until the test finishes it, and records being cancelled."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.cancelled = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._outcome: asyncio.Future[str] | None = None

    async def run(self) -> str:
        self._loop = asyncio.get_running_loop()
        self._outcome = self._loop.create_future()
        self.started.set()
        try:
            return await self._outcome
        except asyncio.CancelledError:
            self.cancelled.set()
            raise

    def finish(self, result: str) -> None:
        assert self.started.wait(timeout=10)
        assert self._loop is not None and self._outcome is not None
        self._loop.call_soon_threadsafe(self._outcome.set_result, result)

    def fail(self, error: Exception) -> None:
        assert self.started.wait(timeout=10)
        assert self._loop is not None and self._outcome is not None
        self._loop.call_soon_threadsafe(self._outcome.set_exception, error)


_Kind = Literal["async", "blocking"]


# A timeout bounds only the wait: for `generation_complete()`, a caller that waits with a
# time limit and then waits again must get the generation's result, not a cancelled one.
@pytest.mark.parametrize("kind", ["async", "blocking"])
def test_a_wait_that_times_out_leaves_the_operation_for_a_later_wait(kind: _Kind) -> None:
    async def main() -> None:
        operation = _HeldOperation()
        future = LoopFuture(operation.run)

        with pytest.raises(TimeoutError):
            await _wait(future, kind, timeout=0.01)
        operation.finish("done")

        assert await _wait(future, kind, timeout=10) == "done"
        assert not operation.cancelled.is_set()

    asyncio.run(main())


# Cancelling the task that awaits the future is how async code stops an operation, as
# `asyncio.wait_for` and `asyncio.timeout` do, and cancelling `future()` is how blocking code
# does: either must cancel the operation.
@pytest.mark.parametrize("cancelled", ["awaiting task", "future()"])
def test_a_cancelled_wait_cancels_the_operation(cancelled: str) -> None:
    async def main() -> None:
        operation = _HeldOperation()
        future = LoopFuture(operation.run)
        wait = (
            asyncio.create_task(future.result_async())
            if cancelled == "awaiting task"
            else future.future()
        )
        await _until(operation.started)

        wait.cancel()

        await _until(operation.cancelled)

    asyncio.run(main())


# The future of a stream's read: no wait that ends early, by a cancelled task, a timeout or
# a cancelled `future()`, may cancel the read, or the event it takes would be lost. A later
# wait of the same kind gets its result.
@pytest.mark.parametrize("way", ["async cancel", "blocking timeout", "future cancel"])
def test_a_shielded_wait_that_ends_early_leaves_the_operation(way: _Way) -> None:
    async def main() -> None:
        operation = _HeldOperation()
        future = ShieldedLoopFuture(operation.run)

        await _end_a_wait_early(future, way, operation)
        operation.finish("done")

        assert await _wait_again(future, way) == "done"
        assert not operation.cancelled.is_set()

    asyncio.run(main())


# A failure that arrives after a wait ended early must reach a later wait, not be lost.
@pytest.mark.parametrize("way", ["async cancel", "blocking timeout"])
def test_a_failure_after_a_shielded_wait_ended_early_is_raised_by_a_later_wait(
    way: _Way,
) -> None:
    async def main() -> None:
        operation = _HeldOperation()
        future = ShieldedLoopFuture(operation.run)

        await _end_a_wait_early(future, way, operation)
        operation.fail(ValueError("failed"))

        with pytest.raises(ValueError, match="failed"):
            await _wait_again(future, way)

    asyncio.run(main())


async def _wait(future: LoopFuture[str], kind: _Kind, timeout: float) -> str:
    match kind:
        case "async":
            return await future.result_async(timeout=timeout)
        case "blocking":
            return future.result(timeout=timeout)
        case _:
            assert_never(kind)


async def _until(event: threading.Event) -> None:
    async with asyncio.timeout(10):
        while not event.is_set():
            await asyncio.sleep(0)


_Way = Literal["async cancel", "blocking timeout", "future cancel"]


async def _end_a_wait_early(future: LoopFuture[str], way: _Way, operation: _HeldOperation) -> None:
    match way:
        case "async cancel":
            wait = asyncio.create_task(future.result_async())
            await _until(operation.started)
            wait.cancel()
            await asyncio.wait([wait])
        case "blocking timeout":
            with pytest.raises(TimeoutError):
                future.result(timeout=0.01)
        case "future cancel":
            listener = future.future()
            assert operation.started.wait(timeout=10)
            assert listener.cancel()
        case _:
            assert_never(way)


async def _wait_again(future: LoopFuture[str], way: _Way) -> str:
    match way:
        case "async cancel":
            return await _wait(future, "async", timeout=10)
        case "blocking timeout" | "future cancel":
            return await _wait(future, "blocking", timeout=10)
        case _:
            assert_never(way)
