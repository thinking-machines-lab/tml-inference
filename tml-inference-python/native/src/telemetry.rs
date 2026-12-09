//! What a client reports to the API of how its own requests went: [`TelemetryEvent`]s,
//! which wait in a [`TelemetryQueue`] to be reported. A [`TelemetryReporter`] sends them.

mod event;
mod queue;
mod reporter;

pub use event::{EventName, RequestDetails, Severity, TelemetryEvent};
pub use queue::TelemetryQueue;
pub(crate) use reporter::TelemetryReporter;

#[cfg(test)]
pub(crate) use event::tests::test_event;
