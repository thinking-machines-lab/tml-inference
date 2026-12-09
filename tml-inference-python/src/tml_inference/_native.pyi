"""Interface of the native extension module built from ``native/``."""

import asyncio

from ._types import GenerateCompleteResponse, GenerateEvent, GenerateInput

def set_log_loop(loop: asyncio.AbstractEventLoop, /) -> None:
    """From here on, ``loop``'s thread logs for native code.

    Native code logs to the ``tml_inference._native`` logger. A record is
    queued for ``loop`` and logged on its thread, so no native thread waits for the
    interpreter to log. Call it before anything native that logs: until then, what
    native code logs goes to stderr. Callable from any thread, and again to name
    another loop.
    """

class InferenceClient:
    """Starts generations against the API, and authenticates them with the JWT that the
    API mints for a credential."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str | None = None,
        credential_cmd: str | None = None,
        sdk_version: str,
    ) -> None:
        """The credential is `api_key`, or what running `credential_cmd` prints. Starts to
        fetch the client's dynamic config in the background, and returns at once.

        Raises:
            ValueError: Not exactly one of `api_key` and `credential_cmd` is given.
        """

    def generate(self, generate_input: GenerateInput) -> GenerateHandle:
        """Starts the generation and returns its handle at once. The generation makes its
        request in the background, with the client's JWT. What reads the handle raises a
        failure to make that request, or to get the JWT.

        Raises:
            TypeError: The input, or one of its fields, has the wrong type.
            ValueError: The input has a value the request cannot carry.
        """

    def drain_telemetry(self) -> None:
        """Blocks for a short, bounded time while the client reports the telemetry events
        it has queued, for the interpreter's exit."""

class GenerateHandle:
    """One generation. What it returns is read once: the first call to `stream` or
    `generation_complete` takes it, and a later call to either raises `RuntimeError`.
    Dropping the handle before either call stops the generation."""

    def stream(self) -> StreamIterator:
        """An iterator over the generation's events. Ending the iteration before its last
        event stops the generation."""

    def generation_complete(self) -> GenerationComplete:
        """The wait for the generation to end. Dropping it unwaited stops the generation."""

class GenerationComplete:
    """The wait for a generation to end, taken from its handle before any event loop waits
    for it."""

    def wait(self) -> asyncio.Future[GenerateCompleteResponse]:
        """Waits on the calling loop. Cancelling the future stops the generation.

        Raises:
            RuntimeError: Called a second time.
        """

class StreamIterator:
    """A native stream of a generation's events as an async iterator."""

    def __aiter__(self) -> StreamIterator: ...
    def __anext__(self) -> asyncio.Future[GenerateEvent]: ...
    def aclose(self) -> asyncio.Future[None]: ...
    def close(self) -> None: ...
