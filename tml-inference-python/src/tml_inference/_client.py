from __future__ import annotations

import atexit
import logging
import os
import weakref
from typing import assert_never

from . import _native
from ._api_future import sdk_event_loop
from ._credentials import ApiKey, CredentialCmd, CredentialSource, resolve_credential_source
from ._generate_handle import GenerateHandle
from ._types import GenerateInput
from ._version import __version__

logger = logging.getLogger(__name__)

_BASE_URL_VARIABLE = "TINKER_BASE_URL"
_DEFAULT_BASE_URL = "https://serving.thinkingmachines.dev/prod"


class InferenceClient:
    """Samples models through the Thinking Machines inference API.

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
    """

    def __init__(
        self,
        *,
        credential_source: CredentialSource | None = None,
        base_url: str | None = None,
    ) -> None:
        """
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
        """
        # Native code logs through the SDK's loop, so the loop runs before any of it does.
        sdk_event_loop()
        base_url = _resolve_base_url(base_url)
        credential_source = resolve_credential_source(credential_source)
        self._native = _native_client(credential_source, base_url)
        # Only which kind of source: a command or a key is not to be logged.
        source_kind = type(credential_source._variant).__name__
        logger.debug("The client authenticates with a %s", source_kind)
        _LIVE_CLIENTS.add(self)

    def generate(self, generate_input: GenerateInput) -> GenerateHandle:
        """Starts a generation and returns at once, without waiting for the server.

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
        """
        return GenerateHandle(self._native.generate(generate_input))


_LIVE_CLIENTS: weakref.WeakSet[InferenceClient] = weakref.WeakSet()
"""The clients that are alive, which are those whose telemetry is waited for at exit."""


def _drain_telemetry_at_exit() -> None:
    """Gives the telemetry events of the clients that are alive a short time to be
    reported before the process ends. A process often ends right after the failure that
    its last events report."""
    for client in list(_LIVE_CLIENTS):
        client._native.drain_telemetry()


atexit.register(_drain_telemetry_at_exit)


def _native_client(credential_source: CredentialSource, base_url: str) -> _native.InferenceClient:
    """The native client that authenticates with the credential from `credential_source`."""
    if not isinstance(credential_source, CredentialSource):
        # The value is left out of the message: it is likely a key passed as it is.
        raise TypeError(
            "credential_source must be a CredentialSource, not "
            f"{type(credential_source).__name__}; make one of an API key with "
            "CredentialSource.from_api_key(...)"
        )
    variant = credential_source._variant
    match variant:
        case ApiKey(key=key):
            return _native.InferenceClient(base_url=base_url, api_key=key, sdk_version=__version__)
        case CredentialCmd(cmd=cmd):
            return _native.InferenceClient(
                base_url=base_url, credential_cmd=cmd, sdk_version=__version__
            )
        case _:
            assert_never(variant)


def _resolve_base_url(base_url: str | None) -> str:
    if base_url is not None:
        return base_url
    return os.environ.get(_BASE_URL_VARIABLE) or _DEFAULT_BASE_URL
