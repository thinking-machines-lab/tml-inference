//! What `tml_inference._native` exports to Python: the client that starts generations,
//! and the handle of each one.
//!
//! The package's public types are defined in Python, in `tml_inference._types`. Nothing
//! here is a second definition of them: [`input`] reads a `GenerateInput` by its
//! attributes into the request it asks for, [`output`] makes what a generation returns
//! out of them, and [`error`] raises the package's exceptions.

mod client;
mod error;
mod input;
mod logging;
mod output;

use std::net::IpAddr;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, USER_AGENT};

pub use client::{GenerateHandle, InferenceClient};

use crate::http::Url;

/// Tells the server which version of the SDK a request comes from.
const SDK_VERSION_HEADER: HeaderName = HeaderName::from_static("x-inference-sdk-version");

/// A header of a Cloudflare Access service token, and the environment variable its
/// value is read from.
struct CloudflareAccessHeader {
    name: HeaderName,
    variable: &'static str,
}

const CLOUDFLARE_ACCESS_HEADERS: [CloudflareAccessHeader; 2] = [
    CloudflareAccessHeader {
        name: HeaderName::from_static("cf-access-client-id"),
        variable: "CLOUDFLARE_ACCESS_CLIENT_ID",
    },
    CloudflareAccessHeader {
        name: HeaderName::from_static("cf-access-client-secret"),
        variable: "CLOUDFLARE_ACCESS_CLIENT_SECRET",
    },
];

/// Turns the client's telemetry off when set to anything but one of
/// [`TELEMETRY_ON_VALUES`].
const TELEMETRY_VARIABLE: &str = "TINKER_TELEMETRY";
const TELEMETRY_ON_VALUES: [&str; 4] = ["1", "true", "yes", "on"];

/// Adds the module's functions and classes to `module`.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(logging::set_log_loop, module)?)?;
    module.add_class::<InferenceClient>()?;
    module.add_class::<GenerateHandle>()?;
    Ok(())
}

/// The API that `base_url` names. Every request to it carries a credential, so it must
/// be reached over HTTPS, unless it is on this machine.
fn api_url(base_url: &str) -> PyResult<Url> {
    let url = Url::parse(base_url)
        .map_err(|error| PyValueError::new_err(format!("base_url is not a URL: {error}")))?;
    if url.scheme() != "https" && !names_this_machine(&url) {
        return Err(PyValueError::new_err(
            "base_url must be an https URL, unless it names this machine: the client sends \
             its credential to it",
        ));
    }
    Ok(url)
}

/// Whether `url` names this machine, which a request reaches without crossing a
/// network.
fn names_this_machine(url: &Url) -> bool {
    let Some(host) = url.host_str() else {
        return false;
    };
    if host == "localhost" {
        return true;
    }
    // An IPv6 address is written in brackets in a URL.
    let address = host.trim_start_matches('[').trim_end_matches(']');
    address
        .parse::<IpAddr>()
        .is_ok_and(|address| address.is_loopback())
}

/// The headers every request carries: which SDK, of which version, it comes from, and
/// the Cloudflare Access service token in the environment, if there is one.
fn sdk_headers(sdk_version: &str) -> PyResult<HeaderMap> {
    let unsendable = |_| PyValueError::new_err("sdk_version cannot be sent as a header value");
    let user_agent = HeaderValue::from_str(&format!("tml-inference-python/{sdk_version}"));
    let sdk_version = HeaderValue::from_str(sdk_version);
    let mut headers = HeaderMap::from_iter([
        (USER_AGENT, user_agent.map_err(unsendable)?),
        (SDK_VERSION_HEADER, sdk_version.map_err(unsendable)?),
    ]);
    headers.extend(cloudflare_access_headers()?);
    Ok(headers)
}

/// The service token that lets a request through to an API behind Cloudflare Access:
/// the client id and the client secret in the environment, each sent when it is set.
fn cloudflare_access_headers() -> PyResult<HeaderMap> {
    let mut headers = HeaderMap::new();
    for CloudflareAccessHeader { name, variable } in CLOUDFLARE_ACCESS_HEADERS {
        let value = std::env::var(variable).unwrap_or_default();
        if value.is_empty() {
            continue;
        }
        let mut value = HeaderValue::from_str(&value).map_err(|_| {
            PyValueError::new_err(format!("{variable} cannot be sent as a header value"))
        })?;
        value.set_sensitive(true);
        headers.insert(name, value);
    }
    Ok(headers)
}

/// Whether a client reports telemetry events: unless the environment turns them off.
fn telemetry_enabled() -> bool {
    let Ok(value) = std::env::var(TELEMETRY_VARIABLE) else {
        return true;
    };
    TELEMETRY_ON_VALUES.contains(&value.to_lowercase().as_str())
}

/// The module that defines the package's public types.
fn types(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import("tml_inference._types")
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;
    use std::sync::Arc;

    use bytes::Bytes;
    use pyo3::types::PyTuple;
    use reqwest::header::{HeaderMap, HeaderName, HeaderValue};

    use super::*;
    use crate::event_loop::tests::run_on_loop;
    use crate::generate::tensor::tests::int32;
    use crate::generate::tensor::{SparseCsrIndices, TensorData, TensorDtype};
    use crate::generate::testing::{
        generation_started, output_chunk, output_ended, prompt_usage, respond, FakeApi, Refusal,
        Step,
    };
    use crate::proto;
    use crate::proto::generate_response_payload::Variant as ResponseVariant;
    use crate::runtime::runtime;

    /// Shared by the tests' Python sources: a client of the API at `base_url`, and
    /// builders of the tensors and the prompt the tests send and expect.
    const PRELUDE: &str = r#"
import dataclasses
import struct

from tml_inference import _native
from tml_inference.errors import (
    APIConnectionError,
    APIStatusError,
    GenerateDisconnectedError,
    InferenceError,
)
from tml_inference._types import *
from tml_inference._types._tensor import DenseEncoding, SparseCsrEncoding


def client_of(base_url):
    return _native.InferenceClient(
        base_url=base_url, api_key="tml-test-key", sdk_version="1.2.3"
    )

def tensor(dtype, code, values, shape=None):
    shape = shape or (len(values),)
    tensor_class = TensorData1D if len(shape) == 1 else TensorData2D
    return tensor_class(
        encoding=DenseEncoding(data_bytes=struct.pack(f"<{len(values)}{code}", *values)),
        dtype=dtype,
        shape=shape,
    )

def sparse_row(dtype, code, stored):
    """A row of two cells with only the second stored, as Rust's `sparse_row` is."""
    return TensorData2D(
        encoding=SparseCsrEncoding(
            values_bytes=struct.pack(f"<{code}", stored),
            crow_indices=[0, 1],
            col_indices=[1],
        ),
        dtype=dtype,
        shape=(1, 2),
    )

def int32(values, **kwargs):
    return tensor("int32", "i", values, **kwargs)

def int64(values, **kwargs):
    return tensor("int64", "q", values, **kwargs)

def float32(values, **kwargs):
    return tensor("float32", "f", values, **kwargs)

def plain(value):
    """`value` with each tensor as what it holds, since `==` does not compare tensors by
    that."""
    if isinstance(value, TensorData):
        encoding = value._encoding
        if isinstance(encoding, SparseCsrEncoding):
            # Its stored elements and where they are: expanding a sparse tensor needs
            # PyTorch.
            stored = TensorData1D(
                encoding=DenseEncoding(data_bytes=encoding._data),
                dtype=value.dtype,
                shape=(len(encoding.col_indices),),
            )
            indices = (list(encoding.crow_indices), list(encoding.col_indices))
            return (type(value), value.dtype, value.shape, stored.to_list(), indices)
        return (type(value), value.dtype, value.shape, value.to_list(), None)
    if dataclasses.is_dataclass(value):
        fields = dataclasses.fields(value)
        return (type(value), {field.name: plain(getattr(value, field.name)) for field in fields})
    if isinstance(value, list):
        return [plain(item) for item in value]
    return value

def prompt_of(token_ids):
    return GeneratePrompt.from_chunks([PromptChunk.from_tokens(int64(token_ids))])
"#;

    /// Serves `script` on the crate's runtime, as the tests have none of their own.
    pub(super) fn serve(refusals: Vec<Refusal>, script: fn() -> Vec<Step>) -> Arc<FakeApi> {
        let runtime = runtime().unwrap().tokio();
        runtime.block_on(FakeApi::serve(refusals, script))
    }

    /// Runs the `main(base_url)` of `main_source`, which follows [`PRELUDE`], against
    /// `api`.
    pub(super) fn run_against<'py>(
        py: Python<'py>,
        api: &FakeApi,
        main_source: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        make_package_importable(py)?;
        let source = CString::new(format!("{PRELUDE}\n{main_source}")).unwrap();
        run_on_loop(py, &source, PyTuple::new(py, [&api.base_url])?)
    }

    /// The module of `source`, which follows [`PRELUDE`].
    pub(super) fn evaluate<'py>(py: Python<'py>, source: &str) -> PyResult<Bound<'py, PyModule>> {
        make_package_importable(py)?;
        let source = CString::new(format!("{PRELUDE}\n{source}")).unwrap();
        PyModule::from_code(py, &source, c"binding_test.py", c"binding_test")
    }

    /// Puts the package's source tree on the import path, with this crate's module as
    /// the package's `_native`.
    fn make_package_importable(py: Python<'_>) -> PyResult<()> {
        let sys = py.import("sys")?;
        let package_source = concat!(env!("CARGO_MANIFEST_DIR"), "/../src");
        sys.getattr("path")?
            .call_method1("insert", (0, package_source))?;
        let native = pyo3::wrap_pymodule!(crate::native)(py);
        sys.getattr("modules")?
            .set_item("tml_inference._native", native)
    }

    /// A row of target tokens with one of its two cells stored, as a caller sends it and
    /// as the logprobs for it come back.
    pub(super) fn sparse_row(dtype: TensorDtype, stored: Bytes) -> TensorData {
        let int64s = |values: &[i64]| {
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            Bytes::from(bytes)
        };
        TensorData {
            dtype,
            shape: vec![1, 2],
            data: stored,
            sparse_csr: Some(SparseCsrIndices {
                crow_indices: int64s(&[0, 1]),
                col_indices: int64s(&[1]),
            }),
        }
    }

    /// The whole path from Python: the client says which SDK its requests come from,
    /// the generation's stream is opened for the model with the JWT the API minted for
    /// the client's key, and what the server returns reaches the stream of events, or
    /// the wait for the whole generation, whichever reads it.
    #[test]
    fn a_generation_runs_from_python_with_an_exchanged_jwt() {
        let script = || {
            vec![
                generation_started(),
                output_chunk(&[7, 8]),
                prompt_usage(),
                output_ended(proto::StopReason::Stop),
            ]
        };
        let api = serve(Vec::new(), script);

        Python::initialize();
        Python::attach(|py| {
            run_against(
                py,
                &api,
                r#"
def generation(client):
    return client.generate(
        GenerateInput(
            model=ModelIdentifier.from_weights_path(
                "tinker://run/weights", base_model="a-base-model"
            ),
            prompt=prompt_of([1, 2]),
            generation_params=GenerateParams(max_tokens=8),
        )
    )

async def main(base_url):
    client = client_of(base_url)

    streamed = generation(client)
    events = [event.payload async for event in streamed.stream()]
    waited_for = generation(client)
    completed = await waited_for.generation_complete().wait()

    assert plain(events) == plain([
        GenerationStartedEvent(debug_id="gen-1"),
        OutputTokenDeltaEvent(
            tokens=int32([7, 8]), logprobs=None, topk_logprobs=None
        ),
        PromptUsageEvent(prompt_usage=PromptUsage(cached_tokens=0)),
        OutputEndedEvent(stop_reason=StopReason(variant=StopConditionStopReason())),
    ]), events
    assert plain(completed.output.tokens) == plain(int32([7, 8])), completed
    assert completed.stop_reason.name() == "stop", completed
    for read_again in (streamed.stream, streamed.generation_complete):
        try:
            read_again()
        except RuntimeError:
            pass
        else:
            raise AssertionError("a generation was read a second time")
"#,
            )
            .unwrap_or_else(|error| panic!("{error}"));
        });

        let seen = api.seen();
        let [headers, _] = &seen.stream_headers[..] else {
            panic!("{} streams were opened", seen.stream_headers.len());
        };
        assert_eq!(headers["user-agent"], "tml-inference-python/1.2.3");
        assert_eq!(headers["x-inference-sdk-version"], "1.2.3");
        assert_eq!(headers["x-api-key"], seen.minted_jwts[0]);
        assert_eq!(headers["x-tinker-base-model"], "a-base-model");
        assert_eq!(headers["x-tinker-weights-path"], "tinker://run/weights");
        assert_eq!(seen.starts.len(), 2);
    }

    /// A returned tensor reads the bytes the generation holds instead of a copy of them.
    /// That must not cost a caller what a copy gave it: the tensor still gives its bytes,
    /// a result can still be pickled, and a returned tensor sent in the next prompt.
    #[test]
    fn a_returned_tensor_can_be_read_pickled_and_sent_back() {
        let script = || {
            vec![
                generation_started(),
                output_chunk(&[7, 8]),
                prompt_usage(),
                output_ended(proto::StopReason::Stop),
            ]
        };
        let api = serve(Vec::new(), script);

        Python::initialize();
        Python::attach(|py| {
            run_against(
                py,
                &api,
                r#"
import pickle

async def generate(client, tokens):
    handle = client.generate(
        GenerateInput(
            model=ModelIdentifier.from_base_model("a-base-model"),
            prompt=GeneratePrompt.from_chunks([PromptChunk.from_tokens(tokens)]),
            generation_params=GenerateParams(),
        )
    )
    return await handle.generation_complete().wait()

async def main(base_url):
    client = client_of(base_url)
    completed = await generate(client, int64([1, 2]))

    tokens = completed.output.tokens
    assert plain(tokens) == plain(int32([7, 8])), tokens
    assert tokens.to_list() == [7, 8], tokens
    assert plain(pickle.loads(pickle.dumps(completed))) == plain(completed)

    await generate(client, tokens)
"#,
            )
            .unwrap_or_else(|error| panic!("{error}"));
        });

        let seen = api.seen();
        let [_, sent_back] = &seen.starts[..] else {
            panic!("{} generations were started", seen.starts.len());
        };
        assert_eq!(prompt_tokens(sent_back), Some(int32(&[2], &[7, 8]).into()));
    }

    /// The tokens of the first chunk of the prompt that `request` starts a generation
    /// with.
    fn prompt_tokens(request: &proto::GenerateRequest) -> Option<proto::TensorData> {
        let proto::generate_request_payload::Variant::Input(start) =
            request.payload.clone()?.variant?;
        let proto::generate_prompt::Variant::Chunks(prompt) = start.prompt?.variant?;
        match prompt.chunks.into_iter().next()?.variant? {
            proto::prompt_chunk::Variant::EncodedText(text) => text.tokens,
            _ => None,
        }
    }

    /// A caller tells a refused request from a lost connection, and a wrong argument
    /// from either, by the exception's class. A failure raised as the wrong class, or
    /// as a bare `RuntimeError`, would send it down the wrong handling path.
    #[test]
    fn failures_are_raised_as_the_package_exceptions() {
        let forbidden = Refusal {
            status: 403,
            challenge: None,
        };
        let script = || {
            vec![respond(ResponseVariant::Error(proto::GenerateError {
                variant: Some(proto::generate_error::Variant::RequestError(
                    proto::RequestError {
                        status_code: 503,
                        message: "overloaded".to_owned(),
                    },
                )),
            }))]
        };
        let api = serve(vec![forbidden], script);
        let retry_after = HeaderName::from_static("retry-after");
        api.answer_streams_with(HeaderMap::from_iter([(
            retry_after,
            HeaderValue::from_static("7"),
        )]));

        Python::initialize();
        Python::attach(|py| {
            run_against(
                py,
                &api,
                r#"
async def main(base_url):
    client = client_of(base_url)
    try:
        client.generate({"prompt": [1, 2]})
    except TypeError:
        pass
    else:
        raise AssertionError("an input that is not a GenerateInput was accepted")

    try:
        client.generate(
            GenerateInput(
                model=ModelIdentifier.from_base_model("a-base-model"),
                prompt=GeneratePrompt.from_chunks([PromptChunk.from_tokens([1, 2])]),
                generation_params=GenerateParams(),
            )
        )
    except TypeError:
        pass
    else:
        raise AssertionError("text of a list, not a TensorData, was accepted")

    handle = client.generate(
        GenerateInput(
            model=ModelIdentifier.from_base_model("a-base-model"),
            prompt=prompt_of([1, 2]),
            generation_params=GenerateParams(),
        )
    )
    try:
        await handle.generation_complete().wait()
    except APIStatusError as error:
        assert (error.status_code, error.retry_after) == (403, 7.0), error
    else:
        raise AssertionError("the refused generation completed")

    failed = client.generate(
        GenerateInput(
            model=ModelIdentifier.from_base_model("a-base-model"),
            prompt=prompt_of([1, 2]),
            generation_params=GenerateParams(),
        )
    )
    try:
        await failed.generation_complete().wait()
    except APIStatusError as error:
        assert (error.status_code, error.request_id) == (503, 1), error
    else:
        raise AssertionError("the failed generation completed")
"#,
            )
            .unwrap_or_else(|error| panic!("{error}"));
        });
    }

    /// A caller that already handles a lost connection keeps catching a cut stream as
    /// one, and can now quote the generation's debug_id and see how far it got. Raised
    /// as a plain `APIConnectionError`, or without the debug_id, nobody could find the
    /// generation in the server's logs.
    #[test]
    fn a_cut_stream_is_raised_as_a_disconnect_that_names_the_generation() {
        let script = || vec![generation_started(), Step::CutOff];
        let api = serve(Vec::new(), script);

        Python::initialize();
        Python::attach(|py| {
            run_against(
                py,
                &api,
                r#"
import pickle

async def main(base_url):
    handle = client_of(base_url).generate(
        GenerateInput(
            model=ModelIdentifier.from_base_model("a-base-model"),
            prompt=prompt_of([1, 2]),
            generation_params=GenerateParams(),
        )
    )
    try:
        await handle.generation_complete().wait()
    except APIConnectionError as error:
        assert isinstance(error, GenerateDisconnectedError), repr(error)
        assert error.debug_id == "gen-1", error.debug_id
        assert "after 1 event, the last" in error.message, error.message
        copy = pickle.loads(pickle.dumps(error))
        assert (copy.message, copy.debug_id) == (error.message, error.debug_id)
    else:
        raise AssertionError("the cut generation completed")
"#,
            )
            .unwrap_or_else(|error| panic!("{error}"));
        });
    }

    /// A script often ends on the failure of a generation, moments after the failure is
    /// queued for the API. What runs at the interpreter's exit must hold the exit until
    /// the client has reported it.
    #[test]
    fn a_failure_is_reported_before_the_interpreter_exits() {
        let forbidden = Refusal {
            status: 403,
            challenge: None,
        };
        let api = serve(vec![forbidden], Vec::new);

        Python::initialize();
        Python::attach(|py| {
            run_against(
                py,
                &api,
                r#"
from tml_inference import CredentialSource, InferenceClient, _client

async def main(base_url):
    client = InferenceClient(
        credential_source=CredentialSource.from_api_key("tml-test-key"), base_url=base_url
    )
    handle = client.generate(
        GenerateInput(
            model=ModelIdentifier.from_base_model("a-base-model"),
            prompt=prompt_of([1, 2]),
            generation_params=GenerateParams(),
        )
    )
    try:
        await handle.generation_complete()
    except APIStatusError:
        pass
    else:
        raise AssertionError("the refused generation completed")

    _client._drain_telemetry_at_exit()
"#,
            )
            .unwrap_or_else(|error| panic!("{error}"));
        });

        let seen = api.seen();
        let [batch] = &seen.telemetry_batches[..] else {
            panic!("{} batches were reported", seen.telemetry_batches.len());
        };
        let events = batch.body["events"].as_array().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["event_name"], "generate.api_status_error");
    }

    /// A caller with a wrong key learns it when the API refuses to exchange the key for
    /// a JWT. That must reach whoever reads the generation as the API's status, which
    /// is how a caller tells a bad credential from a failure to reach the API.
    #[test]
    fn a_refused_exchange_fails_the_generation_with_the_status_of_the_refusal() {
        let api = serve(Vec::new(), Vec::new);
        api.refuse_exchanges_with(401);

        Python::initialize();
        Python::attach(|py| {
            run_against(
                py,
                &api,
                r#"
async def main(base_url):
    handle = client_of(base_url).generate(
        GenerateInput(
            model=ModelIdentifier.from_base_model("a-base-model"),
            prompt=prompt_of([1, 2]),
            generation_params=GenerateParams(),
        )
    )
    try:
        await handle.generation_complete().wait()
    except APIStatusError as error:
        assert (type(error), error.status_code) == (APIStatusError, 401), error
    else:
        raise AssertionError("the generation with no JWT completed")
"#,
            )
            .unwrap_or_else(|error| panic!("{error}"));
        });

        assert!(api.seen().stream_headers.is_empty());
    }

    /// An override of the base URL must not be able to send the caller's credential
    /// in the clear. A server on this machine, as a test's is, is still reachable
    /// without TLS.
    #[test]
    fn a_base_url_without_tls_is_refused_unless_it_names_this_machine() {
        assert!(api_url("http://api.example/prod").is_err());

        let reachable = [
            "https://api.example/prod",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://[::1]:8000",
        ];
        for base_url in reachable {
            assert!(api_url(base_url).is_ok(), "{base_url}");
        }
    }
}
