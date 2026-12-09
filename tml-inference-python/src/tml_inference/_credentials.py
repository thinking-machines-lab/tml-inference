from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from ._exceptions import InferenceError

_API_KEY_VARIABLE = "TINKER_API_KEY"
_CREDENTIAL_CMD_VARIABLE = "TINKER_CREDENTIAL_CMD"


class CredentialSource:
    """Where a client gets the credential it authenticates with, made with one of its
    `from_` methods."""

    def __init__(self, *, variant: ApiKey | CredentialCmd) -> None:
        """Prefer the `from_` methods: this constructor's arguments may change at any time."""
        self._variant = variant

    @classmethod
    def from_api_key(cls, key: str) -> CredentialSource:
        """This API key."""
        return cls(variant=ApiKey(key=key))

    @classmethod
    def from_command(cls, cmd: str) -> CredentialSource:
        """What this shell command prints each time the client needs a credential, for
        credentials that do not last."""
        return cls(variant=CredentialCmd(cmd=cmd))

    def __repr__(self) -> str:
        return f"CredentialSource(variant={self._variant!r})"


@dataclass(frozen=True, kw_only=True)
class ApiKey:
    """An API key."""

    key: str = field(repr=False)


@dataclass(frozen=True, kw_only=True)
class CredentialCmd:
    """A shell command that prints a credential each time it is run, for credentials that
    do not last."""

    cmd: str = field(repr=False)
    """Run through the platform shell each time the client needs a credential. The
    credential is what the command prints, without the whitespace around it."""


def resolve_credential_source(credential_source: CredentialSource | None) -> CredentialSource:
    """The source a client gets its credential from: the one it was given, else the API
    key in the `TINKER_API_KEY` environment variable, else the command in
    `TINKER_CREDENTIAL_CMD`, else the default API key stored in
    `~/.tinker/credentials.json`.

    Raises:
        InferenceError: There is no source, or the stored credentials cannot be read.
    """
    if credential_source is not None:
        return credential_source
    api_key = os.environ.get(_API_KEY_VARIABLE)
    if api_key:
        return CredentialSource.from_api_key(api_key)
    credential_cmd = os.environ.get(_CREDENTIAL_CMD_VARIABLE)
    if credential_cmd:
        return CredentialSource.from_command(credential_cmd)
    stored_api_key = _stored_api_key(_stored_credentials_path())
    if stored_api_key is not None:
        return CredentialSource.from_api_key(stored_api_key)
    raise InferenceError(
        f"No credential source: pass `credential_source`, set the {_API_KEY_VARIABLE} or "
        f"{_CREDENTIAL_CMD_VARIABLE} environment variable, or store an API key with "
        "`tinker auth login`."
    )


def _stored_credentials_path() -> Path:
    """Where `tinker auth login` stores API keys."""
    return Path("~/.tinker/credentials.json").expanduser()


def _stored_api_key(path: Path) -> str | None:
    """The default API key of the credentials file at `path`, or None if there is no such
    file or it has no default key."""
    try:
        stored = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        # Neither error's message quotes the file, which holds API keys.
        raise InferenceError(f"The credentials file {path} cannot be read: {error}") from error
    if not isinstance(stored, dict):
        raise _unknown_format(path)
    if stored.get("version", 1) != 1:
        raise _unknown_format(path)
    keys = stored.get("keys", {})
    if not isinstance(keys, dict):
        raise _unknown_format(path)
    default_key_id = stored.get("default")
    if default_key_id is None:
        return None
    if not isinstance(default_key_id, str):
        raise _unknown_format(path)
    match keys.get(default_key_id):
        case None:
            # The default names a key that is no longer stored.
            return None
        case {"key": str(key)}:
            return key
        case _:
            raise _unknown_format(path)


def _unknown_format(path: Path) -> InferenceError:
    return InferenceError(
        f"The credentials file {path} is not in the format this SDK reads (version 1)."
    )
