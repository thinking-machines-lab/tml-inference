from __future__ import annotations

import json
from pathlib import Path

import pytest
from tml_inference import CredentialSource
from tml_inference._credentials import ApiKey, CredentialCmd, resolve_credential_source
from tml_inference.errors import InferenceError


@pytest.fixture
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A home directory with no stored credentials, in an environment that names no
    credential source."""
    monkeypatch.delenv("TINKER_API_KEY", raising=False)
    monkeypatch.delenv("TINKER_CREDENTIAL_CMD", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    return tmp_path


def _store_default_key(home: Path, key: str) -> None:
    """Stores `key` as the default key, in the file `tinker auth login` writes."""
    record = {"type": "manual", "key": key, "name": "laptop"}
    stored = {"version": 1, "default": "laptop", "keys": {"laptop": record}}
    credentials_path = home / ".tinker" / "credentials.json"
    credentials_path.parent.mkdir()
    credentials_path.write_text(json.dumps(stored))


# The Tinker SDK reads the same two variables and the same file. A client here must
# authenticate as the same caller as a Tinker client in the same environment, so it has to
# choose among the three in the same order.
def test_the_api_key_in_the_environment_is_chosen_over_every_other_source(
    monkeypatch: pytest.MonkeyPatch, home: Path
) -> None:
    monkeypatch.setenv("TINKER_API_KEY", "tml-from-environment")
    monkeypatch.setenv("TINKER_CREDENTIAL_CMD", "print-credential")
    _store_default_key(home, "tml-stored")

    source = resolve_credential_source(None)

    assert source._variant == ApiKey(key="tml-from-environment")


# An organization that requires short-lived credentials has its callers set the command.
# A long-lived key that an earlier login left on disk must not be used in its place.
def test_the_credential_command_is_chosen_over_the_stored_key(
    monkeypatch: pytest.MonkeyPatch, home: Path
) -> None:
    monkeypatch.setenv("TINKER_CREDENTIAL_CMD", "print-credential")
    _store_default_key(home, "tml-stored")

    source = resolve_credential_source(None)

    assert source._variant == CredentialCmd(cmd="print-credential")


# `tinker auth login` is how a caller sets up a machine. With nothing in the environment,
# the key it stored must be found where it wrote it, in the format it wrote.
def test_the_stored_default_key_is_chosen_when_the_environment_names_no_source(
    home: Path,
) -> None:
    _store_default_key(home, "tml-stored")

    source = resolve_credential_source(None)

    assert source._variant == ApiKey(key="tml-stored")


# A command can embed a secret in its arguments, so its repr must not disclose it.
def test_a_command_source_repr_hides_the_command() -> None:
    command = "print-credential --token tml-secret"
    source = CredentialSource.from_command(command)

    assert command not in repr(source)


# A client without a credential cannot make a request. Its caller must learn that when
# the client is made, from an error that says every way to give it one.
def test_no_source_is_an_error_that_names_every_way_to_give_one(home: Path) -> None:
    with pytest.raises(InferenceError) as raised:
        resolve_credential_source(None)

    message = str(raised.value)
    assert "credential_source" in message
    assert "TINKER_API_KEY" in message
    assert "TINKER_CREDENTIAL_CMD" in message
    assert "tinker auth login" in message
