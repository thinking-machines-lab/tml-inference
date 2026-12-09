The events a generation streams as it runs.

## `GenerateEvent`

```python
@dataclass(frozen=True, kw_only=True)
class GenerateEvent()
```

One event from a generation's event stream.

### `payload`

```python
payload: GenerateEventPayload
```

The payload of the event. `match` against this to handle the specific event type.
Recommended to `match` with an explicit fallthrough case so that new event types in
subsequent SDK versions are handled gracefully.

## `GenerateEventPayload`

```python
GenerateEventPayload: TypeAlias = (GenerationStartedEvent
                                   | PrefillResponseEvent
                                   | PromptUsageEvent
                                   | OutputTokenDeltaEvent
                                   | OutputEndedEvent
                                   | UnrecognizedEvent)
```

## `GenerateEventStream`

```python
class GenerateEventStream(Protocol)
```

A stream of events from a generate request. Use for streaming outputs as they arrive.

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

### `aclose`

```python
def aclose() -> Awaitable[None]
```

Ends the iteration, and cancels the generation if it has not ended, as
`contextlib.aclosing` does on the way out of its block. A read that is waiting
for an event ends without one, as it does after the last event.

### `close`

```python
def close() -> None
```

`aclose` for blocking code, as `contextlib.closing` does on the way out of its
block. It does not wait, so any thread can call it.

### `next_event`

```python
def next_event() -> APIFuture[GenerateEvent | None]
```

A future of the next event, or of `None` once the stream has ended or been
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

## `GenerationStartedEvent`

```python
@dataclass(frozen=True, kw_only=True)
class GenerationStartedEvent()
```

The API has started generating. Includes debug information for tracing the generation
in case of an issue.

### `debug_id`

```python
debug_id: str
```

Opaque identifier for tracing the generation in case of an issue. Report this
value to the Tinker team when reporting an issue.

## `OutputEndedEvent`

```python
@dataclass(frozen=True, kw_only=True)
class OutputEndedEvent()
```

The generation finished. This is the last event in the event stream.

### `stop_reason`

```python
stop_reason: StopReason
```

## `OutputTokenDeltaEvent`

```python
@dataclass(frozen=True, kw_only=True)
class OutputTokenDeltaEvent()
```

The next `n` tokens of a generation. These can be concatenated row-wise to form the full
output.

### `tokens`

```python
tokens: TensorData1D[int]
```

The output token ids: an `int32` tensor of shape `[n]`.

### `logprobs`

```python
logprobs: TensorData1D[float] | None
```

The logprob of each of the tokens, of shape `[n]`. `None` unless `output_logprobs`
asked for it.

### `topk_logprobs`

```python
topk_logprobs: TokenLogprobs | None
```

The most likely tokens at each of the positions, of shape `[n, w]`, where `w` is the
most that any of these positions has. `None` unless `OutputLogprobsOptions.topk` asked
for it, and when none of these positions has any.

## `PrefillResponseEvent`

```python
@dataclass(frozen=True, kw_only=True)
class PrefillResponseEvent()
```

The entire prefill response as soon as it is ready. Does not include billing usage
information, which is sent in the PromptUsageEvent.

### `prefill`

```python
prefill: GeneratePrefillResponse
```

## `PromptUsageEvent`

```python
@dataclass(frozen=True, kw_only=True)
class PromptUsageEvent()
```

Sent once the server has computed the billing information relevant for the prompt.

### `prompt_usage`

```python
prompt_usage: PromptUsage
```

## `UnrecognizedEvent`

```python
class UnrecognizedEvent()
```

An event this version of the SDK does not know.

If the API marks such an event as one that must not be skipped, the generation fails
with an `APIResponseValidationError` instead of yielding it.

### `__init__`

```python
def __init__(*, event_bytes: memoryview) -> None
```

Args:
    event_bytes: The serialized response message the server sent. The SDK makes
        these events, and what it makes them from may change at any time.
