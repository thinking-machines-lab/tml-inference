from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias, TypeGuard

from ._tensor import TensorData1D, TensorData2D


@dataclass(frozen=True, kw_only=True)
class GenerateInput:
    """The input for a single "generate" call."""

    model: ModelIdentifier

    prompt: GeneratePrompt

    generation_params: GenerateParams | None = None
    """Parameters that affect the actual generation process and the sampled distribution."""

    response_options: GenerateResponseOptions | None = None
    """What to return about the prompt, and about the output tokens besides the tokens. Only
    affects what information is returned and not the underlying distribution that is
    generated. `None` returns only the sampled tokens and no other information."""


class ModelIdentifier:
    """An identifier for a specific base model or checkpoint."""

    def __init__(self, *, variant: TinkerBaseModel | TinkerWeightsPath) -> None:
        """Prefer the `from_` methods: this constructor's arguments may change at any time."""
        self._variant = variant

    @classmethod
    def from_base_model(cls, model_name: str) -> ModelIdentifier:
        """The base model of this name, sampled as it is."""
        return cls(variant=TinkerBaseModel(model_name=model_name))

    @classmethod
    def from_weights_path(cls, weights_path: str, *, base_model: str) -> ModelIdentifier:
        """The weights at a `tinker://` path, sampled on `base_model`, the name of the base
        model they are for."""
        return cls(variant=TinkerWeightsPath(weights_path=weights_path, base_model=base_model))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ModelIdentifier):
            return NotImplemented
        return self._variant == other._variant

    def __hash__(self) -> int:
        return hash(self._variant)

    def __repr__(self) -> str:
        return f"ModelIdentifier(variant={self._variant!r})"


@dataclass(frozen=True, kw_only=True)
class TinkerBaseModel:
    """The name of a specific base model, e.g. thinkingmachines/Inkling-2-Small"""

    model_name: str


@dataclass(frozen=True, kw_only=True)
class TinkerWeightsPath:
    """`tinker://` path to sampler weights checkpoint on Tinker"""

    weights_path: str

    base_model: str
    """The base model that the weights are for. Include the `:serving` suffix for production
    inference mode."""


class GeneratePrompt:
    """The prompt used for generate. Prefer the `from_` methods rather than the constructor
    for maximum forwards compatibility."""

    def __init__(self, *, variant: ChunksPrompt) -> None:
        """Prefer the `from_` methods: this constructor's arguments may change at any time."""
        self._variant = variant

    @classmethod
    def from_token_ids(cls, token_ids: Sequence[int]) -> GeneratePrompt:
        """A prompt consisting of a sequence of token ids.

        Raises:
            ValueError: A token id is not an integer that fits in `int64`.
        """
        return cls.from_chunks([PromptChunk.from_token_ids(token_ids)])

    @classmethod
    def from_chunks(cls, chunks: Sequence[PromptChunk]) -> GeneratePrompt:
        """A prompt consisting of prompt chunks. If the prompt is only text tokens, prefer
        `from_token_ids` instead."""
        return cls(variant=ChunksPrompt(chunks=chunks))

    def __repr__(self) -> str:
        return f"GeneratePrompt(variant={self._variant!r})"


@dataclass(frozen=True, kw_only=True)
class ChunksPrompt:
    """A sequence of prompt chunks that may consist of raw token ids, images, or audio."""

    chunks: Sequence[PromptChunk]


class PromptChunk:
    """One chunk of a prompt: text, an image or audio, made with one of its `from_`
    methods."""

    def __init__(self, *, variant: EncodedTextChunk | ImageChunk | DmelChunk) -> None:
        """Prefer the `from_` methods: this constructor's arguments may change at any time."""
        self._variant = variant

    @classmethod
    def from_token_ids(cls, token_ids: Sequence[int]) -> PromptChunk:
        """Text, as these token ids.

        Raises:
            ValueError: A token id is not an integer that fits in `int64`.
        """
        return cls.from_tokens(TensorData1D.from_list(token_ids, dtype="int64"))

    @classmethod
    def from_tokens(cls, tokens: TensorData1D[int]) -> PromptChunk:
        """Text, as its token ids: a dense `int32` or `int64` tensor of shape `[n]`."""
        return cls(variant=EncodedTextChunk(tokens=tokens))

    @classmethod
    def from_image(
        cls, data: bytes, *, format: ImageFormat, expected_tokens: int | None = None
    ) -> PromptChunk:
        """An image, for a model that reads images: the image file's bytes and their
        format. `expected_tokens` is how many tokens the caller expects the model to read
        the image as; the server counts them itself, and refuses the request if the two
        differ."""
        image = ImageChunk(data=data, format=format, expected_tokens=expected_tokens)
        return cls(variant=image)

    @classmethod
    def from_dmel(cls, dmel: TensorData2D[int]) -> PromptChunk:
        """Audio, for a model that reads audio, as DMel: a dense `uint8` tensor of shape
        `[T, 80]`, one row of 80 mel bins for each of the `T` tokens the model reads the
        audio as."""
        return cls(variant=DmelChunk(dmel=dmel))

    def __repr__(self) -> str:
        return f"PromptChunk(variant={self._variant!r})"


@dataclass(frozen=True, kw_only=True)
class EncodedTextChunk:
    """Text, as its tokens."""

    tokens: TensorData1D[int]
    """Token ids: a dense `int32` or `int64` tensor of shape `[n]`."""


@dataclass(frozen=True, kw_only=True)
class ImageChunk:
    """An image, for a model that reads images."""

    data: bytes
    """The image file's bytes."""

    format: ImageFormat

    expected_tokens: int | None = None
    """How many tokens the caller expects the model to read the image as. The server counts
    them itself, and refuses the request if the two differ."""

    def __repr__(self) -> str:
        return (
            f"ImageChunk(data=<{len(self.data)} bytes>, format={self.format!r}, "
            f"expected_tokens={self.expected_tokens!r})"
        )


ImageFormat: TypeAlias = Literal["png", "jpeg"]


@dataclass(frozen=True, kw_only=True)
class DmelChunk:
    """Audio, for a model that reads audio."""

    dmel: TensorData2D[int]
    """The audio as DMel: a dense `uint8` tensor of shape `[T, 80]`, one row of 80 mel bins
    for each of the `T` tokens the model reads the audio as."""


@dataclass(frozen=True, kw_only=True)
class GenerateParams:
    """How sampling behaves."""

    max_tokens: int | None = None
    """Stop after sampling this many tokens. `None` uses the server's default."""

    seed: int | None = None

    temperature: float | None = None

    top_k: int | None = None

    top_p: float | None = None

    stop: StopCondition | None = None
    """What ends the generation before `max_tokens`. `None` stops at the model's
    end-of-sequence tokens. To stop at nothing, pass `StopCondition.from_token_ids([])`."""


class StopCondition:
    """What ends a generation before `max_tokens`, made with one of its `from_` methods.

    The generation stops at any of the strings or tokens, as well as at the model's
    end-of-sequence tokens. An empty list is the exception: it stops at nothing, those
    tokens included, so the generation runs to `max_tokens`.
    """

    def __init__(self, *, variant: StopStrings | StopTokenIds) -> None:
        """Prefer the `from_` methods: this constructor's arguments may change at any time."""
        self._variant = variant

    @classmethod
    def from_strings(cls, strings: list[str]) -> StopCondition:
        """Stop at any of these strings."""
        return cls(variant=StopStrings(values=strings))

    @classmethod
    def from_token_ids(cls, token_ids: Sequence[int]) -> StopCondition:
        """Stop at any of these tokens."""
        return cls(variant=StopTokenIds(values=token_ids))

    @classmethod
    def from_stop_sequences(
        cls, stop: str | Sequence[str] | Sequence[int] | None
    ) -> StopCondition | None:
        """Stop at token ids, strings or a single string, such as a tml-renderers renderer's
        `stop()` returns. `None` returns `None`, which stops at the model's end-of-sequence
        tokens."""
        if stop is None:
            return None
        if isinstance(stop, str):
            return cls.from_strings([stop])
        values = list(stop)
        if _all_ints(values):
            return cls.from_token_ids(values)
        if _all_strs(values):
            return cls.from_strings(values)
        raise TypeError(f"stop sequences must be all token ids or all strings, got {stop!r}")

    def __repr__(self) -> str:
        return f"StopCondition(variant={self._variant!r})"


def _all_ints(values: Sequence[str | int]) -> TypeGuard[list[int]]:
    return all(isinstance(value, int) for value in values)


def _all_strs(values: Sequence[str | int]) -> TypeGuard[list[str]]:
    return all(isinstance(value, str) for value in values)


@dataclass(frozen=True, kw_only=True)
class StopStrings:
    """Stop at any of these strings."""

    values: list[str]


@dataclass(frozen=True, kw_only=True)
class StopTokenIds:
    """Stop at any of these tokens."""

    values: Sequence[int]


@dataclass(frozen=True, kw_only=True)
class GenerateResponseOptions:
    """Options to return additional information about the prompt and the output tokens. Only
    adds more information to the response, but does not affect the underlying distribution
    that is generated. A field left at its default asks for nothing."""

    prompt_logprobs: PromptLogprobsOptions | None = None
    """Return the logprob of each prompt token after the first, as these options say.
    `None` returns none."""

    prompt_target_tokens: PromptTargetTokenOptions | None = None
    """Return the logprobs of chosen token ids at the prompt's positions, as these options
    say. `None` returns none."""

    prompt_alt: PromptAltOptions | None = None
    """Draw alternative tokens at the prompt's positions, as these options say. `None`
    draws none."""

    output_logprobs: OutputLogprobsOptions | None = None
    """Return the logprob of each sampled output token, as these options say. `None`
    returns none."""


@dataclass(frozen=True, kw_only=True)
class PromptLogprobsOptions:
    """Which logprobs to return for the prompt's tokens."""

    last_n: int | None = None
    """Score only the last `n` prompt tokens, so that the prefix before them can come from
    the prefix cache. Between 1 and `len(prompt) - 1`. `None` scores every token."""

    topk: int = 0
    """In addition to the logprob of the actual prompt token, return the k most likely tokens at
    each position conditioned on the prefix along with their logprobs."""


@dataclass(frozen=True, kw_only=True)
class PromptTargetTokenOptions:
    """Which token ids to return the logprobs of at the prompt's positions."""

    target_token_ids: TensorData2D[int]
    """Token ids whose logprobs to return at each prompt position: an `int64` tensor of
    shape `[len(prompt) - 1, K]`, where cell `[i, j]` is scored at prompt position `i + 1`.
    Every stored cell must be a token id; to ask for nothing at a position, send a sparse
    tensor and leave the cell unstored. Expanding such a tensor fills its unstored cells
    with a `pad_value` that defaults to 0, which is a token id: pass `pad_value=-1` to
    tell them from the stored ones."""


@dataclass(frozen=True, kw_only=True)
class PromptAltOptions:
    """Options for drawing alternative tokens at each prompt position from the model's
    next-token distribution at every prompt position after the first."""

    alt_k: int
    """The number of alternative tokens to draw at each prompt position."""


@dataclass(frozen=True, kw_only=True)
class OutputLogprobsOptions:
    """Which logprobs to return for the sampled output tokens."""

    topk: int = 0
    """In addition to the logprob of the sampled token, return the k most likely tokens at
    each output position along with their logprobs."""
