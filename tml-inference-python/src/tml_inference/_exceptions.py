from __future__ import annotations


class InferenceError(Exception):
    """Base class of the errors this SDK defines. An argument of the wrong type or value
    is a `TypeError` or a `ValueError`."""


class APIError(InferenceError):
    """A request to the API failed."""

    message: str

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class APIConnectionError(APIError):
    """The API could not be reached, or the connection was lost before the request was
    answered in full."""


class GenerateDisconnectedError(APIConnectionError):
    """The generation's stream ended, or could not be read any further, before the
    generation did: the server, or something between it and the caller, disconnected."""

    debug_id: str | None
    """What the API's logs know the generation by. Quote it when reporting a problem.
    `None` if the stream ended before the API named the generation."""

    def __init__(self, message: str, debug_id: str | None = None) -> None:
        super().__init__(message)
        self.debug_id = debug_id

    def __reduce__(self) -> tuple[object, ...]:
        # The default reduction passes the constructor only the message.
        return (type(self), (self.message, self.debug_id))


class APIStatusError(APIError):
    """The API refused the request or failed to serve it."""

    status_code: int
    """The HTTP status of the failure: 4xx when the request is at fault, 5xx when the
    server is. A generation that fails after it has started reports the status it would
    have had as an HTTP response."""

    request_id: int | None
    """The number, on its stream, of the request that failed. `None` for a failure that
    no request on a stream caused, as when the API refuses to open the stream."""

    retry_after: float | None
    """How many seconds the API asked the caller to wait before making the request again,
    in a `Retry-After` header. `None` if it did not ask."""

    debug_id: str | None
    """What the API's logs know the failure by: the generation, or the API's refusal to
    start one. Quote it when reporting a problem. `None` if the API named none."""

    def __init__(
        self,
        message: str,
        status_code: int,
        request_id: int | None = None,
        retry_after: float | None = None,
        debug_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id
        self.retry_after = retry_after
        self.debug_id = debug_id

    def __reduce__(self) -> tuple[object, ...]:
        # The default reduction passes the constructor only the message.
        return (
            type(self),
            (self.message, self.status_code, self.request_id, self.retry_after, self.debug_id),
        )


class GenerateStartError(APIStatusError):
    """The API refused to start the generation: it answered the request that opens the
    generation's stream with an error status, so nothing was generated."""


class APIResponseValidationError(APIError):
    """The API answered with something this version of the SDK cannot read."""
