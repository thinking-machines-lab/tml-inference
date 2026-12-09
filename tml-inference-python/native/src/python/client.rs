//! The classes of `tml_inference._native`.

use std::sync::Mutex;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use super::logging::python_logger;
use super::{api_url, sdk_headers, telemetry_enabled};
use crate::auth::{Credential, CredentialSource};
use crate::bridge::spawn_future;
use crate::generate::client::{self, ClientConfig, GenerateRequest};
use crate::generate::generation::Generation;
use crate::runtime::runtime;
use crate::stream::StreamIterator;

/// Starts generations against one API, and authenticates them with the JWT that the
/// API mints for the credential from one source.
#[pyclass(frozen, module = "tml_inference._native")]
pub struct InferenceClient {
    client: client::InferenceClient,
}

#[pymethods]
impl InferenceClient {
    /// Starts to fetch the client's dynamic config in the background, and returns at
    /// once. The credential comes from `api_key` or from running
    /// `credential_cmd`, whichever is given: raises `ValueError` unless exactly one is.
    #[new]
    #[pyo3(signature = (*, base_url, api_key=None, credential_cmd=None, sdk_version))]
    fn new(
        base_url: &str,
        api_key: Option<String>,
        credential_cmd: Option<String>,
        sdk_version: &str,
    ) -> PyResult<Self> {
        let config = ClientConfig {
            base_url: api_url(base_url)?,
            headers: sdk_headers(sdk_version)?,
            credential_source: credential_source(api_key, credential_cmd)?,
            logger: python_logger(),
            telemetry_enabled: telemetry_enabled(),
        };
        let client = client::InferenceClient::new(config)?;
        Ok(Self { client })
    }

    /// Starts the generation that `generate_input`, a `GenerateInput`, asks for, and
    /// returns its handle at once. The generation makes its request in the background,
    /// with the client's JWT. Raises `TypeError` or `ValueError` for an input that is
    /// not one the request can be built from.
    fn generate(&self, generate_input: &Bound<'_, PyAny>) -> PyResult<GenerateHandle> {
        let request = GenerateRequest::try_from(generate_input)?;
        let generation = self.client.generate(request)?;
        Ok(GenerateHandle {
            generation: TakenOnce::new(generation),
        })
    }

    /// Blocks for a short, bounded time while the client reports the telemetry events it
    /// has queued, for the interpreter's exit. The GIL is released meanwhile.
    fn drain_telemetry(&self, py: Python<'_>) {
        // A forked child has no runtime, and nothing that would make the report.
        let Ok(runtime) = runtime() else {
            return;
        };
        py.detach(|| runtime.tokio().block_on(self.client.drain_telemetry()));
    }
}

/// The source that the constructor's arguments name.
fn credential_source(
    api_key: Option<String>,
    credential_cmd: Option<String>,
) -> PyResult<CredentialSource> {
    match (api_key, credential_cmd) {
        (Some(api_key), None) => Ok(CredentialSource::ApiKey(Credential::from(api_key))),
        (None, Some(credential_cmd)) => {
            Ok(CredentialSource::Command(Credential::from(credential_cmd)))
        }
        (Some(_), Some(_)) | (None, None) => Err(PyValueError::new_err(
            "exactly one of api_key and credential_cmd must be given",
        )),
    }
}

/// One generation. What it returns is read once: the first call to `stream` or
/// `generation_complete` takes it, and a later call to either raises `RuntimeError`.
/// Dropping the handle before either call stops the generation.
#[pyclass(frozen, module = "tml_inference._native")]
pub struct GenerateHandle {
    generation: TakenOnce,
}

#[pymethods]
impl GenerateHandle {
    /// An async iterator over the generation's `GenerateEvent`s. Ending the iteration
    /// before its last event stops the generation.
    fn stream(&self) -> PyResult<StreamIterator> {
        let generation = self.generation.take()?;
        Ok(StreamIterator::new(generation.events()))
    }

    /// The wait for the generation to end. Dropping it unwaited stops the generation.
    fn generation_complete(&self) -> PyResult<GenerationComplete> {
        let generation = self.generation.take()?;
        Ok(GenerationComplete {
            generation: TakenOnce::new(generation),
        })
    }
}

/// The wait for a generation to end, taken from its handle before any event loop waits
/// for it: blocking code takes it on a thread that has no loop.
#[pyclass(frozen, module = "tml_inference._native")]
pub struct GenerationComplete {
    generation: TakenOnce,
}

#[pymethods]
impl GenerationComplete {
    /// An `asyncio.Future` of the calling loop for the `GenerateCompleteResponse`.
    /// Cancelling it stops the generation. Raises `RuntimeError` when called again.
    fn wait<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let generation = self.generation.take()?;
        spawn_future(py, generation.completed())
    }
}

/// A generation that Python, which cannot give a value up, reads once: reading takes
/// the generation, so the first read takes it out.
struct TakenOnce {
    /// `None` once it is taken.
    generation: Mutex<Option<Generation>>,
}

impl TakenOnce {
    fn new(generation: Generation) -> Self {
        Self {
            generation: Mutex::new(Some(generation)),
        }
    }

    /// The generation. Raises `RuntimeError` if it has been taken.
    fn take(&self) -> PyResult<Generation> {
        let generation = self.generation.lock().unwrap().take();
        generation.ok_or_else(|| {
            PyRuntimeError::new_err("the generation has already been read: it can be read once")
        })
    }
}
