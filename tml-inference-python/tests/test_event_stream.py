from __future__ import annotations

import asyncio
import contextlib
import gc
import threading
from collections.abc import Iterator

import pytest
from tml_inference import _api_future
from tml_inference._api_future import sdk_event_loop
from tml_inference._generate_handle import _NativeEventStream


class _ReleasedNativeStream:
    """A native stream whose reads each wait until the test releases the next event, or
    until the stream is closed, which ends them as the native stream does."""

    def __init__(self) -> None:
        self._events = iter(["first", "second"])
        self._pending: asyncio.Future[object] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self.reading = threading.Event()
        self.delivered = threading.Event()
        self.closed = False

    def __anext__(self) -> asyncio.Future[object]:
        self._loop = asyncio.get_running_loop()
        self._pending = self._loop.create_future()
        if self.closed:
            self._pending.set_exception(StopAsyncIteration())
            return self._pending
        self._pending.add_done_callback(lambda _: self.delivered.set())
        self.reading.set()
        return self._pending

    async def aclose(self) -> None:
        self.close()

    def close(self) -> None:
        self.closed = True
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._end_read)

    def _end_read(self) -> None:
        if self._pending is not None and not self._pending.done():
            self._pending.set_exception(StopAsyncIteration())

    def release(self) -> None:
        assert self.reading.wait(timeout=10)
        self.reading.clear()
        assert self._loop is not None and self._pending is not None
        self._loop.call_soon_threadsafe(self._pending.set_result, next(self._events))

    def deliver_first(self) -> None:
        """Releases the first event and waits until the read that waits for it has it."""
        self.release()
        assert self.delivered.wait(timeout=10)
        _sdk_loop_turn()


# Ctrl-C in a blocking `for` loop leaves its read waiting on the SDK's loop. Dropping the
# stream as the interrupt unwinds is what must end the generation: left open, it runs on
# with no one to read it.
def test_dropping_a_stream_after_ctrl_c_in_a_read_closes_it() -> None:
    native = _ReleasedNativeStream()
    stream = _NativeEventStream(native)  # type: ignore[arg-type]

    gc.disable()
    try:
        # Not `pytest.raises`: its traceback would keep the stream alive.
        with _ctrl_c_in_the_blocking_wait(native), contextlib.suppress(KeyboardInterrupt):
            next(stream)
        assert native.reading.is_set()
        del stream
        assert native.closed
    finally:
        gc.enable()
    # The closed native stream ends the read, which must not outlive the test.
    assert native.delivered.wait(timeout=10)
    _sdk_loop_turn()


# A wait that ends early leaves its event in the future `next_event()` gave, and the stream
# gives that same future until it has its event: waiting on it again gets the event, and
# the next future gets the one after, so no event is skipped or seen twice.
def test_next_event_gives_one_future_per_event() -> None:
    native = _ReleasedNativeStream()
    stream = _NativeEventStream(native)  # type: ignore[arg-type]

    first = stream.next_event()
    with pytest.raises(TimeoutError):
        first.result(timeout=0.01)
    assert stream.next_event() is first
    native.release()
    assert first.result(timeout=10) == "first"

    second = stream.next_event()
    assert second is not first
    threading.Thread(target=native.release, daemon=True).start()
    assert second.result(timeout=10) == "second"


# A stream is documented to give `None` once it has been closed, by `close()` or `aclose()`:
# a read that is waiting ends with `None`, and so does every later read, even after an
# earlier read already got an event.
@pytest.mark.parametrize("closing", ["close", "aclose"])
def test_a_closed_stream_gives_none(closing: str) -> None:
    native = _ReleasedNativeStream()
    stream = _NativeEventStream(native)  # type: ignore[arg-type]

    async def aclose() -> None:
        await stream.aclose()

    with pytest.raises(TimeoutError):
        stream.next_event().result(timeout=0.01)
    native.deliver_first()
    waiting = stream.next_event()
    with pytest.raises(TimeoutError):
        waiting.result(timeout=0.01)

    if closing == "close":
        stream.close()
    else:
        asyncio.run(aclose())
    assert waiting.result(timeout=10) is None
    assert stream.next_event().result(timeout=10) is None


class _HeldNativeStream:
    """A native stream whose read the test resolves, and that records being closed."""

    def __init__(self) -> None:
        self.read: asyncio.Future[object] | None = None
        self.closed = False

    def __anext__(self) -> asyncio.Future[object]:
        self.read = asyncio.get_running_loop().create_future()
        return self.read

    async def aclose(self) -> None:
        self.closed = True

    def close(self) -> None:
        self.closed = True


# A caller may keep a cancelled `anext` task, as `asyncio.wait` callers do to look at it.
# Its traceback must not keep the stream: dropping the stream must still close it.
def test_a_kept_cancelled_anext_task_does_not_keep_the_stream() -> None:
    async def main() -> None:
        native = _HeldNativeStream()
        stream = _NativeEventStream(native)  # type: ignore[arg-type]
        task = asyncio.ensure_future(anext(stream))
        async with asyncio.timeout(10):
            while native.read is None:
                await asyncio.sleep(0)
        task.cancel()
        await asyncio.wait([task])

        gc.disable()
        try:
            del stream
            assert native.closed
        finally:
            gc.enable()

    asyncio.run(main())


def _sdk_loop_turn() -> None:
    """Waits for one more turn of the SDK's loop, which finishes what a read's outcome
    set off there."""
    asyncio.run_coroutine_threadsafe(asyncio.sleep(0), sdk_event_loop()).result(timeout=10)


@contextlib.contextmanager
def _ctrl_c_in_the_blocking_wait(native: _ReleasedNativeStream) -> Iterator[None]:
    """Raises `KeyboardInterrupt`, as Ctrl-C does, in the blocking wait for the next read
    once that read waits on the SDK's loop. It comes from the check just before the wait:
    nothing runs between the two."""

    def interrupt() -> bool:
        assert native.reading.wait(timeout=10)
        raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_api_future, "_on_sdk_event_loop", interrupt)
        yield
