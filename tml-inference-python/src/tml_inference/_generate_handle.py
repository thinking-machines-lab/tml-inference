from __future__ import annotations

import functools
from collections.abc import Awaitable
from typing import Protocol

from . import _native
from ._api_future import APIFuture, LoopFuture, ShieldedLoopFuture
from ._types import GenerateCompleteResponse, GenerateEvent


class GenerateEventStream(Protocol):
    """A stream of events from a generate request. Use for streaming outputs as they arrive.

    No read cancels the generation; the stream does, when it is closed, its `with` or
    `async with` block is left, or it is dropped. Iterating is the simple way to read the
    whole stream, but a step that ends early, as by a timeout, a cancelled task or Ctrl-C,
    can skip an event. Where a wait can end early, read with `next_event()`: a wait that
    ends early ends only itself, and the future still gets the event. Read a stream from one
    place at a time: steps that overlap share one read and get the same event.

    Example:
    ```python
    # In async code
    async for event in handle.event_stream():
        ...

    # In blocking code
    for event in handle.event_stream():
        ...

    # Closing the stream when the block ends
    async with handle.event_stream() as events:
        async for event in events:
            ...

    with handle.event_stream() as events:
        for event in events:
            ...

    # In blocking code, with a limit on the wait for each event
    with handle.event_stream() as events:
        while (event := events.next_event().result(timeout=10)) is not None:
            ...
    ```
    """

    def __aiter__(self) -> GenerateEventStream: ...

    def __anext__(self) -> Awaitable[GenerateEvent]: ...

    def aclose(self) -> Awaitable[None]:
        """Ends the iteration, and cancels the generation if it has not ended, as
        `contextlib.aclosing` does on the way out of its block. A read that is waiting
        for an event ends without one, as it does after the last event."""
        ...

    def __iter__(self) -> GenerateEventStream: ...

    def __next__(self) -> GenerateEvent:
        """Blocks the calling thread until the next event arrives. For blocking code:
        called on an event loop's thread, it blocks the loop."""
        ...

    def close(self) -> None:
        """`aclose` for blocking code, as `contextlib.closing` does on the way out of its
        block. It does not wait, so any thread can call it."""
        ...

    def __enter__(self) -> GenerateEventStream:
        """Returns the stream, which the `with` block closes on the way out."""
        ...

    def __exit__(self, *exc_info: object) -> None: ...

    async def __aenter__(self) -> GenerateEventStream:
        """Returns the stream, which the `async with` block closes on the way out."""
        ...

    async def __aexit__(self, *exc_info: object) -> None: ...

    def next_event(self) -> APIFuture[GenerateEvent | None]:
        """A future of the next event, or of `None` once the stream has ended or been
        closed. `None` alone does not mean the generation finished; its `OutputEndedEvent`
        does. A failed generation raises its failure from the future.

        Unlike other futures, no wait on this one cancels the read, not even one in a
        cancelled task; close the stream to stop the generation. Each call to its `future()`
        gives a new `concurrent.futures.Future`, and cancelling one ends only that wait. A
        wait that ends early ends only itself: the read goes on and the future still gets
        the event, so keep the future and wait on it again. Until then, `next_event()`
        returns the same future; once it has its event, the future of the event after. Read
        a stream from one place at a time. Keep the stream for as long as the future is in
        use: a stream that nothing refers to is closed, and a future that has no event yet
        then gives `None`.
        """
        ...


class GenerateHandle:
    """A handle for managing a single generate request, with options for reading outputs in a
    streaming fashion or all at once upon completion.

    The outputs can be read once. The first call to `event_stream` or `generation_complete`
    consumes the handle, and a later call to either raises a `RuntimeError`.

    Closing the event stream or cancelling the task that awaits `generation_complete`
    cancels the underlying generation. So does dropping the event stream, a
    `generation_complete` future that was never waited for, or a handle that was never
    consumed. Reading an event never does.

    Events that arrive before they are read are kept until they are read.
    """

    def __init__(self, native: _native.GenerateHandle) -> None:
        self._native = native

    def event_stream(self) -> GenerateEventStream:
        """The generation's events, in the order they arrive, ending after its
        `OutputEndedEvent`.

        If the generation fails, the iterator raises the failure after the events that
        arrived before it. Closing or dropping the iterator before its last event cancels
        the generation; reading never does. When a wait for an event can end early, as
        `asyncio.wait_for` makes it when it times out, read with `next_event()`.

        Raises:
            RuntimeError: The handle has already been consumed.
        """
        return _NativeEventStream(self._native.stream())

    def generation_complete(self) -> APIFuture[GenerateCompleteResponse]:
        """The full response from a generation that completed.

        A wait that times out leaves the generation going, and a later wait gets its result.
        Cancelling the task that awaits the future cancels the generation, as
        `asyncio.wait_for` does when it times out.

        Raises:
            RuntimeError: The handle has already been consumed.
        """
        return LoopFuture(self._native.generation_complete().wait)


class _NativeEventStream:
    """A generation's events, read from native code on the SDK's event loop."""

    def __init__(self, native: _native.StreamIterator) -> None:
        self._native = native
        # Kept until it has its event: a second read started before then would take the
        # event after.
        self._read: ShieldedLoopFuture[GenerateEvent | None] | None = None

    def __del__(self) -> None:
        # A read can outlive this stream and hold the native stream, so dropping this
        # stream would not end the generation by itself.
        self._native.close()

    def __aiter__(self) -> _NativeEventStream:
        return self

    def __anext__(self) -> Awaitable[GenerateEvent]:
        # The wait must not refer to this stream, which a cancelled task's traceback would
        # keep from being dropped.
        return _event_or_stop(self.next_event())

    def aclose(self) -> Awaitable[None]:
        return self._native.aclose()

    def __iter__(self) -> _NativeEventStream:
        return self

    def __next__(self) -> GenerateEvent:
        event = self.next_event().result()
        if event is None:
            raise StopIteration
        return event

    def close(self) -> None:
        self._native.close()

    def __enter__(self) -> _NativeEventStream:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    async def __aenter__(self) -> _NativeEventStream:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    def next_event(self) -> APIFuture[GenerateEvent | None]:
        read = self._read
        if read is None or read._finished():
            # The read must not refer to this stream, which it would keep from being
            # dropped while it waits.
            read = ShieldedLoopFuture(functools.partial(_next_or_end, self._native))
            self._read = read
        return read


async def _event_or_stop(read: APIFuture[GenerateEvent | None]) -> GenerateEvent:
    event = await read
    if event is None:
        raise StopAsyncIteration
    return event


async def _next_or_end(native: _native.StreamIterator) -> GenerateEvent | None:
    """The next event of `native`, or `None` after the last."""
    try:
        return await native.__anext__()
    except StopAsyncIteration:
        return None
