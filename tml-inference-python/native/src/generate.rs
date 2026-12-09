//! Generation: an [`client::InferenceClient`] starts a [`generation::Generation`] on an
//! inference stream of its own, and the generation gives its one reader what the server
//! returns for it, as [`event::GenerateEvent`]s, or what those add up to.

pub mod aggregate;
pub mod client;
pub mod connection;
mod deprecation;
pub mod error;
pub mod event;
mod failure_event;
pub mod generation;
pub mod reading;
pub mod tensor;
#[cfg(test)]
pub(crate) mod testing;
