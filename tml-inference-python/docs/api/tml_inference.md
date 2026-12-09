The Thinking Machines inference SDK.

## `CredentialSource`

```python
class CredentialSource()
```

Where a client gets the credential it authenticates with, made with one of its
`from_` methods.

### `__init__`

```python
def __init__(*, variant: ApiKey | CredentialCmd) -> None
```

Prefer the `from_` methods: this constructor's arguments may change at any time.

### `from_api_key`

```python
def from_api_key(key: str) -> CredentialSource
```

This API key.

### `from_command`

```python
def from_command(cmd: str) -> CredentialSource
```

What this shell command prints each time the client needs a credential, for
credentials that do not last.

## `InferenceClient`

```python
class InferenceClient()
```

Samples models through the Thinking Machines inference API.

A client keeps no state about its generations: each `generate` call names its own
model and sends its whole prompt.

Example:
```python
client = InferenceClient()
handle = client.generate(
    GenerateInput(
        model=ModelIdentifier.from_base_model(
            "thinkingmachines/Inkling-2-Small:peft:262144:serving"
        ),
        prompt=GeneratePrompt.from_token_ids(prompt_tokens),
        generation_params=GenerateParams(max_tokens=256),
    )
)
async for event in handle.event_stream():
    match event.payload:
        case OutputTokenDeltaEvent() as delta:
            print(delta.tokens.to_list())
```

### `__init__`

```python
def __init__(*,
             credential_source: CredentialSource | None = None,
             base_url: str | None = None) -> None
```

Args:
    credential_source: Where the client gets the credential it authenticates
        with. Defaults to the API key in the `TINKER_API_KEY` environment
        variable, else to the command in `TINKER_CREDENTIAL_CMD`, else to the
        default API key that `tinker auth login` stored.
    base_url: The URL of the API. Defaults to the `TINKER_BASE_URL` environment
        variable, and to the production API when that is unset. It must be an
        `https` URL, unless it names this machine.

Raises:
    InferenceError: No credential source was given and none of the defaults is
        set, or the stored credentials cannot be read.
    TypeError: The credential source is not a `CredentialSource`.
    ValueError: The base URL is not a URL, or is neither an `https` URL nor on
        this machine.

### `generate`

```python
def generate(generate_input: GenerateInput) -> GenerateHandle
```

Starts a generation and returns at once, without waiting for the server.

The returned handle gives the generation's results as they arrive. A request the
API refuses is raised from what reads the handle, not from this call.

A generation the API refuses to start with a status that can pass (408, 409, 429
or 5xx) is retried up to three times, after the delay the API asked for or a
backoff. If the API asks for a delay of more than a minute, the generation is not
retried, and the error it raises has that delay as `retry_after`. A failure that
may have generated anything, such as a timeout or a lost connection, is not
retried, so that nothing is billed twice.

Raises:
    TypeError: The input, or one of its fields, has the wrong type.
    ValueError: The input has a value the request cannot carry.
