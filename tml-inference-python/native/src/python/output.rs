//! What a generation returns, as the package's dataclasses.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use pyo3::IntoPyObjectExt;

use super::types;
use crate::generate::aggregate::{CompletedGeneration, OutputResponse};
use crate::generate::event::{
    GenerateEvent, OutputTokenDelta, PrefillResponse, PromptUsage, StopReason, TokenLogprobs,
};
use crate::generate::tensor::{TensorData, TensorDtype};
use crate::shared_bytes;

impl<'py> IntoPyObject<'py> for GenerateEvent {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    /// A `GenerateEvent` that wraps the event's own dataclass.
    fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let types = Types { module: types(py)? };
        let payload = match self {
            Self::GenerationStarted(started) => types.construct(
                "GenerationStartedEvent",
                [("debug_id", started.debug_id.into_bound_py_any(py)?)],
            )?,
            Self::PrefillResponse(prefill) => types.construct(
                "PrefillResponseEvent",
                [("prefill", types.prefill_response(prefill)?)],
            )?,
            Self::PromptUsage(prompt_usage) => types.construct(
                "PromptUsageEvent",
                [("prompt_usage", types.prompt_usage(prompt_usage)?)],
            )?,
            Self::OutputTokenDelta(delta) => types.output_token_delta_event(delta)?,
            Self::OutputEnded(ended) => types.construct(
                "OutputEndedEvent",
                [("stop_reason", types.stop_reason(ended.stop_reason)?)],
            )?,
            Self::Unrecognized(event) => types.construct(
                "UnrecognizedEvent",
                [("event_bytes", shared_bytes::view(py, event.raw)?.into_any())],
            )?,
        };
        types.construct("GenerateEvent", [("payload", payload)])
    }
}

impl<'py> IntoPyObject<'py> for PrefillResponse {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Types { module: types(py)? }.prefill_response(self)
    }
}

impl<'py> IntoPyObject<'py> for PromptUsage {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Types { module: types(py)? }.prompt_usage(self)
    }
}

impl<'py> IntoPyObject<'py> for CompletedGeneration {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let types = Types { module: types(py)? };
        let prompt = types.prompt_usage(self.usage.prompt)?;
        let usage = types.construct("GenerateUsage", [("prompt", prompt)])?;
        types.construct(
            "GenerateCompleteResponse",
            [
                ("prefill", types.prefill_response(self.prefill)?),
                ("output", types.output_response(self.output)?),
                ("stop_reason", types.stop_reason(self.stop_reason)?),
                ("usage", usage),
                ("debug_id", self.debug_id.into_bound_py_any(py)?),
            ],
        )
    }
}

/// The package's class of a tensor of one dimension.
const ONE_DIMENSION: &str = "TensorData1D";

/// The package's class of a tensor of two dimensions.
const TWO_DIMENSIONS: &str = "TensorData2D";

/// The package's module of public types, to build its dataclasses from.
struct Types<'py> {
    module: Bound<'py, PyModule>,
}

impl<'py> Types<'py> {
    /// An instance of the dataclass `class` with `fields`.
    fn construct<const N: usize>(
        &self,
        class: &str,
        fields: [(&str, Bound<'py, PyAny>); N],
    ) -> PyResult<Bound<'py, PyAny>> {
        let keywords = PyDict::new(self.module.py());
        for (name, value) in fields {
            keywords.set_item(name, value)?;
        }
        self.module.getattr(class)?.call((), Some(&keywords))
    }

    fn output_token_delta_event(&self, delta: OutputTokenDelta) -> PyResult<Bound<'py, PyAny>> {
        self.construct(
            "OutputTokenDeltaEvent",
            [
                ("tokens", self.tensor(ONE_DIMENSION, delta.tokens)?),
                (
                    "logprobs",
                    self.optional_tensor(ONE_DIMENSION, delta.logprobs)?,
                ),
                (
                    "topk_logprobs",
                    self.optional_token_logprobs(delta.topk_logprobs)?,
                ),
            ],
        )
    }

    fn prefill_response(&self, prefill: PrefillResponse) -> PyResult<Bound<'py, PyAny>> {
        self.construct(
            "GeneratePrefillResponse",
            [
                (
                    "prompt_logprobs",
                    self.optional_tensor(ONE_DIMENSION, prefill.prompt_logprobs)?,
                ),
                (
                    "prompt_topk_logprobs",
                    self.optional_token_logprobs(prefill.prompt_topk_logprobs)?,
                ),
                (
                    "prompt_target_token_logprobs",
                    self.optional_tensor(TWO_DIMENSIONS, prefill.target_token_logprobs)?,
                ),
                (
                    "prompt_alt_tokens",
                    self.optional_token_logprobs(prefill.prompt_alt_tokens)?,
                ),
            ],
        )
    }

    fn output_response(&self, output: OutputResponse) -> PyResult<Bound<'py, PyAny>> {
        self.construct(
            "GenerateOutputResponse",
            [
                ("tokens", self.tensor(ONE_DIMENSION, output.tokens)?),
                (
                    "logprobs",
                    self.optional_tensor(ONE_DIMENSION, output.logprobs)?,
                ),
                (
                    "topk_logprobs",
                    self.optional_token_logprobs(output.topk_logprobs)?,
                ),
            ],
        )
    }

    fn prompt_usage(&self, prompt_usage: PromptUsage) -> PyResult<Bound<'py, PyAny>> {
        let cached_tokens = prompt_usage
            .cached_tokens
            .into_bound_py_any(self.module.py())?;
        self.construct("PromptUsage", [("cached_tokens", cached_tokens)])
    }

    /// The package's `StopReason`, which holds an instance of the class for `stop_reason`.
    fn stop_reason(&self, stop_reason: StopReason) -> PyResult<Bound<'py, PyAny>> {
        let class = match stop_reason {
            StopReason::Stop => "StopConditionStopReason",
            StopReason::Length => "LengthStopReason",
            StopReason::Unknown => "UnknownStopReason",
            StopReason::Unrecognized => "UnrecognizedStopReason",
        };
        let variant = self.construct(class, [])?;
        self.construct("StopReason", [("variant", variant)])
    }

    fn optional_token_logprobs(
        &self,
        token_logprobs: Option<TokenLogprobs>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let Some(token_logprobs) = token_logprobs else {
            return Ok(self.none());
        };
        self.construct(
            "TokenLogprobs",
            [
                (
                    "tokens",
                    self.tensor(TWO_DIMENSIONS, token_logprobs.tokens)?,
                ),
                (
                    "logprobs",
                    self.tensor(TWO_DIMENSIONS, token_logprobs.logprobs)?,
                ),
            ],
        )
    }

    fn optional_tensor(
        &self,
        class: &str,
        tensor: Option<TensorData>,
    ) -> PyResult<Bound<'py, PyAny>> {
        match tensor {
            Some(tensor) => self.tensor(class, tensor),
            None => Ok(self.none()),
        }
    }

    /// `tensor` as an instance of `class`, the package's tensor class for the number of
    /// dimensions that the field it is for has.
    fn tensor(&self, class: &str, tensor: TensorData) -> PyResult<Bound<'py, PyAny>> {
        let py = self.module.py();
        let data = shared_bytes::view(py, tensor.data)?.into_any();
        // How a tensor stores its elements is not among the package's public types.
        let encodings = Types {
            module: py.import("tml_inference._types._tensor")?,
        };
        let encoding = match tensor.sparse_csr {
            None => encodings.construct("DenseEncoding", [("data_bytes", data)])?,
            Some(indices) => encodings.construct(
                "SparseCsrEncoding",
                [
                    ("values_bytes", data),
                    ("crow_indices", self.indices(&indices.crow_indices)?),
                    ("col_indices", self.indices(&indices.col_indices)?),
                ],
            )?,
        };
        let dtype = match tensor.dtype {
            TensorDtype::Float32 => "float32",
            TensorDtype::Int64 => "int64",
            TensorDtype::Int32 => "int32",
            TensorDtype::Uint8 => "uint8",
        };
        self.construct(
            class,
            [
                ("encoding", encoding),
                ("dtype", dtype.into_bound_py_any(py)?),
                ("shape", PyTuple::new(py, &tensor.shape)?.into_any()),
            ],
        )
    }

    /// A sparse tensor's indices, which are `int64`s in `bytes`, as a list of integers.
    fn indices(&self, bytes: &[u8]) -> PyResult<Bound<'py, PyAny>> {
        let (indices, _) = bytes.as_chunks::<{ size_of::<i64>() }>();
        let indices = indices.iter().map(|index| i64::from_le_bytes(*index));
        Ok(PyList::new(self.module.py(), indices)?.into_any())
    }

    fn none(&self) -> Bound<'py, PyAny> {
        self.module.py().None().into_bound(self.module.py())
    }
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use super::super::tests::{evaluate, sparse_row};
    use super::*;
    use crate::generate::aggregate::GenerateUsage;
    use crate::generate::event::{GenerationStarted, OutputEnded};
    use crate::generate::tensor::tests::{float32, int32};

    /// This is the only place where what a generation returned becomes what a caller
    /// reads. A field dropped or misread here would change what the caller is told was
    /// sampled without any error.
    #[test]
    fn events_and_results_are_returned_as_the_package_dataclasses() {
        let prefill = PrefillResponse {
            prompt_logprobs: Some(float32(&[2], &[-0.5, -0.25])),
            prompt_topk_logprobs: None,
            target_token_logprobs: Some(sparse_row(
                TensorDtype::Float32,
                Bytes::copy_from_slice(&(-1.5f32).to_le_bytes()),
            )),
            prompt_alt_tokens: None,
        };
        let prompt_usage = PromptUsage { cached_tokens: 3 };
        let output = OutputResponse {
            tokens: int32(&[2], &[7, 8]),
            logprobs: Some(float32(&[2], &[-0.5, -1.0])),
            topk_logprobs: Some(TokenLogprobs {
                tokens: int32(&[2, 2], &[7, 9, 8, 10]),
                logprobs: float32(&[2, 2], &[-0.5, -2.0, -1.0, -3.0]),
            }),
        };
        let events = [
            GenerateEvent::GenerationStarted(GenerationStarted {
                debug_id: "gen-1".to_owned(),
            }),
            GenerateEvent::PrefillResponse(prefill.clone()),
            GenerateEvent::PromptUsage(prompt_usage),
            GenerateEvent::OutputTokenDelta(OutputTokenDelta {
                tokens: output.tokens.clone(),
                logprobs: output.logprobs.clone(),
                topk_logprobs: output.topk_logprobs.clone(),
            }),
            GenerateEvent::OutputEnded(OutputEnded {
                stop_reason: StopReason::Stop,
            }),
        ];
        let completed = CompletedGeneration {
            prefill: prefill.clone(),
            output,
            stop_reason: StopReason::Stop,
            usage: GenerateUsage {
                prompt: prompt_usage,
            },
            debug_id: "gen-1".to_owned(),
        };

        Python::initialize();
        Python::attach(|py| {
            let expected = evaluate(
                py,
                r#"
prefill = GeneratePrefillResponse(
    prompt_logprobs=float32([-0.5, -0.25]),
    prompt_topk_logprobs=None,
    prompt_target_token_logprobs=sparse_row("float32", "f", -1.5),
    prompt_alt_tokens=None,
)
prompt_usage = PromptUsage(cached_tokens=3)
output = GenerateOutputResponse(
    tokens=int32([7, 8]),
    logprobs=float32([-0.5, -1.0]),
    topk_logprobs=TokenLogprobs(
        tokens=int32([7, 9, 8, 10], shape=(2, 2)),
        logprobs=float32([-0.5, -2.0, -1.0, -3.0], shape=(2, 2)),
    ),
)
events = [
    GenerateEvent(payload=GenerationStartedEvent(debug_id="gen-1")),
    GenerateEvent(payload=PrefillResponseEvent(prefill=prefill)),
    GenerateEvent(payload=PromptUsageEvent(prompt_usage=prompt_usage)),
    GenerateEvent(
        payload=OutputTokenDeltaEvent(
            tokens=output.tokens,
            logprobs=output.logprobs,
            topk_logprobs=output.topk_logprobs,
        )
    ),
    GenerateEvent(
        payload=OutputEndedEvent(stop_reason=StopReason(variant=StopConditionStopReason()))
    ),
]
completed = GenerateCompleteResponse(
    prefill=prefill,
    output=output,
    stop_reason=StopReason(variant=StopConditionStopReason()),
    usage=GenerateUsage(prompt=prompt_usage),
    debug_id="gen-1",
)
"#,
            )
            .unwrap_or_else(|error| panic!("{error}"));
            let plain = expected.getattr("plain").unwrap();
            let assert_returned = |name: &str, returned: Bound<'_, PyAny>| {
                let expected = plain.call1((expected.getattr(name).unwrap(),)).unwrap();
                let returned = plain.call1((returned,)).unwrap();
                assert!(returned.eq(&expected).unwrap(), "{name}: {returned:?}");
            };

            let events = events.map(|event| event.into_pyobject(py).unwrap());
            assert_returned("events", PyList::new(py, events).unwrap().into_any());
            assert_returned("prefill", prefill.into_pyobject(py).unwrap());
            assert_returned("prompt_usage", prompt_usage.into_pyobject(py).unwrap());
            assert_returned("completed", completed.into_pyobject(py).unwrap());
        });
    }
}
