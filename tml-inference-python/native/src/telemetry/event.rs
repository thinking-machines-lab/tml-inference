//! The events a client reports to the API: [`TelemetryEvent`].

use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use uuid::Uuid;

/// How severe an event is, as the API names the levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Severity {
    Info,
    Warning,
    Error,
}

/// Something a client observed and reports to the API.
///
/// An event says which kind it is and, at most, which request it is about, the HTTP
/// status that request failed with and numbers the client measured of it. It has no
/// field for what a request or a response held, such as a prompt, a header or an error
/// message, so that no event can carry any of it: a param is a number, under a name
/// fixed in the SDK.
#[derive(Debug, Serialize)]
pub struct TelemetryEvent {
    event_id: String,
    /// When the event was observed, in seconds since the Unix epoch.
    timestamp: f64,
    severity: Severity,
    event_name: EventName,
    /// What the API's logs know the request by that the event is about.
    debug_id: Option<String>,
    /// The HTTP status the request failed with.
    status_code: Option<u16>,
    /// Numbers the client measured, such as how long the request took, by name.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    params: BTreeMap<&'static str, f64>,
}

impl TelemetryEvent {
    /// An event observed now. `request` is what the event knows of the request it is
    /// about.
    pub fn new(event_name: EventName, severity: Severity, request: RequestDetails) -> Self {
        let since_epoch = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        Self {
            event_id: Uuid::new_v4().to_string(),
            timestamp: since_epoch.as_secs_f64(),
            severity,
            event_name,
            debug_id: request.debug_id,
            status_code: request.status_code,
            params: BTreeMap::new(),
        }
    }

    /// The event with the param `name` set to `value`.
    pub fn with_param(mut self, name: &'static str, value: f64) -> Self {
        self.params.insert(name, value);
        self
    }
}

/// Which kind of event an event is. The API counts events by it, so there are only a
/// few, and only this module can name one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct EventName(&'static str);

impl EventName {
    /// A generation ran to its end.
    pub const COMPLETED: Self = Self("generate.completed");
    /// A generation's reader left before its last event.
    pub const CANCELLED: Self = Self("generate.cancelled");
    /// The server refused to start a generation.
    pub const API_STATUS_ERROR: Self = Self("generate.api_status_error");
    /// The request that opens a generation's stream could not reach the server.
    pub const CONNECTION_ERROR: Self = Self("generate.connection_error");
    /// The request that opens a generation's stream got no answer in time.
    pub const TIMEOUT_ERROR: Self = Self("generate.timeout_error");
    /// The server reported, on the stream, that the generation or the stream failed.
    pub const APPLICATION_ERROR: Self = Self("generate.application_error");
    /// A generation's response ended, or could not be read any further, before its
    /// last event.
    pub const DISCONNECTED: Self = Self("generate.disconnected");
    /// The server sent something the SDK cannot read.
    pub const INVALID_RESPONSE: Self = Self("generate.invalid_response");
}

/// What an event knows of the request it is about.
#[derive(Debug, Default)]
pub struct RequestDetails {
    /// What the server said its logs know the request by, if it gave one.
    pub debug_id: Option<String>,
    /// The HTTP status the request failed with, if it failed with one.
    pub status_code: Option<u16>,
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// An event for the tests of how events are queued and reported, which do not depend
    /// on its kind.
    pub(crate) fn test_event() -> TelemetryEvent {
        let request = RequestDetails {
            debug_id: Some("gen-1".to_owned()),
            status_code: None,
        };
        TelemetryEvent::new(EventName("test.event"), Severity::Error, request)
    }

    /// An event has no field that could hold what a request or a response held: of the
    /// request, the API is told only its debug_id, the HTTP status it failed with and
    /// numbers measured of it. A field added to an event, or one lost on the way,
    /// changes what every client sends.
    #[test]
    fn an_event_holds_its_kind_and_what_it_knows_of_the_request_and_nothing_else() {
        let request = RequestDetails {
            debug_id: Some("gen-1".to_owned()),
            status_code: Some(503),
        };
        let name = EventName("generate.api_status_error");
        let event =
            TelemetryEvent::new(name, Severity::Error, request).with_param("duration_seconds", 1.5);

        let event = serde_json::to_value(event).unwrap();

        let mut fields: Vec<_> = event.as_object().unwrap().keys().collect();
        fields.sort_unstable();
        let expected = [
            "debug_id",
            "event_id",
            "event_name",
            "params",
            "severity",
            "status_code",
            "timestamp",
        ];
        assert_eq!(fields, expected);
        assert_eq!(event["event_name"], "generate.api_status_error");
        assert_eq!(event["debug_id"], "gen-1");
        assert_eq!(event["status_code"], 503);
        assert_eq!(
            event["params"],
            serde_json::json!({"duration_seconds": 1.5})
        );
    }
}
