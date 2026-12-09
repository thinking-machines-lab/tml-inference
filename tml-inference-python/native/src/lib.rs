//! `tml_inference._native`: the native extension module of the Thinking Machines
//! inference Python SDK.
//!
//! Built by maturin from the SDK's `pyproject.toml` and shipped inside the
//! `tml-inference` wheel; `src/tml_inference/_native.pyi` declares its Python interface.
//!
//! Native work runs on the process-wide [`runtime`] and reaches Python through the
//! [`bridge`], as `asyncio.Future` objects, through [`stream`], as async iterators, and
//! through [`shared_bytes`], as views of bytes that are not copied. What needs the
//! interpreter runs on the calling loop's own thread, through [`event_loop`].
//!
//! The inference stream carries its messages, the protobuf types in [`proto`], in the
//! frames of [`framing`]. Native code makes its requests to the API through the
//! [`http`] client, authenticated through [`auth`]. [`generate`] runs a generation on
//! such a stream, and [`python`] is what the module exports of it. The flags the server
//! sets for a client are its [`dynamic_client_config`]. A client reports how its
//! requests went through [`telemetry`].
//!
//! Native code logs to a [`logging::Logger`]. The module's own, in [`python`], logs
//! through Python's `logging`.

use pyo3::prelude::*;

pub mod auth;
pub mod bridge;
pub mod dynamic_client_config;
pub mod event_loop;
pub mod framing;
pub mod generate;
pub mod http;
pub mod logging;
pub mod proto;
pub mod python;
pub mod runtime;
pub mod shared_bytes;
pub mod stream;
pub mod telemetry;
pub mod time;

#[pymodule(name = "_native")]
fn native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    python::register(module)
}
