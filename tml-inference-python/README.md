# Thinking Machines Inference Python SDK

`tml-inference` is a token-level Python SDK for Tinker Serving, with streaming token generation and logprobs.

[Documentation](https://tinker-docs.thinkingmachines.ai/tinker/serving/inference-sdk/overview/)

## Installation

```bash
pip install tml-inference
```

or with uv:

```bash
uv add tml-inference
```

## Example

```python
import asyncio

from tml_inference import InferenceClient
from tml_inference.events import (
    OutputEndedEvent,
    OutputTokenDeltaEvent,
    PrefillResponseEvent,
)
from tml_inference.framework import ModelIdentifier
from tml_inference.generate import (
    GenerateInput,
    GenerateParams,
    GeneratePrompt,
    GenerateResponseOptions,
    OutputLogprobsOptions,
    PromptLogprobsOptions,
)

prompt_token_ids = [...]  # token IDs from your tokenizer


async def main() -> None:
    client = InferenceClient()
    handle = client.generate(
        GenerateInput(
            model=ModelIdentifier.from_base_model(
                "thinkingmachines/Inkling-2-Small:peft:262144:serving"
            ),
            prompt=GeneratePrompt.from_token_ids(prompt_token_ids),
            generation_params=GenerateParams(max_tokens=32),
            response_options=GenerateResponseOptions(
                prompt_logprobs=PromptLogprobsOptions(),
                output_logprobs=OutputLogprobsOptions(),
            ),
        )
    )

    async with handle.event_stream() as events:
        async for event in events:
            match event.payload:
                case PrefillResponseEvent(prefill=prefill):
                    print("prompt logprobs", prefill.prompt_logprobs.to_list())
                case OutputTokenDeltaEvent(tokens=tokens, logprobs=logprobs):
                    print(tokens.to_list(), logprobs.to_list())
                case OutputEndedEvent(stop_reason=stop_reason):
                    print("ended", stop_reason.name())
                case _:
                    pass


asyncio.run(main())
```
