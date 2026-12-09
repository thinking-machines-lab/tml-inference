//! The telemetry event that reports a generation's failure to the API.

use super::error::GenerateError;
use crate::http::ApiError;
use crate::telemetry::{EventName, RequestDetails, Severity, TelemetryEvent};

/// The event that reports that a generation failed with `error`. `started_as` is the
/// debug_id the server started the generation as, if it got that far. `None` for a
/// failure that is not reported.
///
/// An event says which kind of failure it was, which request failed and the HTTP status
/// it failed with, never what the failure said: an error's message can hold the
/// server's own words, or part of what the request was made with.
pub(super) fn failure_event(
    error: &GenerateError,
    started_as: Option<&str>,
) -> Option<TelemetryEvent> {
    match error {
        // The server refused to start the generation.
        GenerateError::NotStarted {
            response, debug_id, ..
        } => {
            let status_code = response.status.as_u16();
            let severity = failure_severity(is_user_error(status_code));
            let request = RequestDetails {
                debug_id: debug_id.clone(),
                status_code: Some(status_code),
            };
            let name = EventName::API_STATUS_ERROR;
            Some(TelemetryEvent::new(name, severity, request))
        }
        // The request was never sent, so the API had no part in the failure.
        GenerateError::InvalidRequest { .. } => None,
        // What ran the generation is gone, so no request of it failed.
        GenerateError::Abandoned => None,
        // The client has no JWT, which a report needs as much as the request did.
        GenerateError::Auth(_) => None,
        // The request that opens the generation's stream got no answer.
        GenerateError::Api(error) => no_answer_event(error),
        // The server reported, on the stream, that the generation or the stream failed.
        GenerateError::Failed {
            status_code,
            debug_id,
            ..
        } => {
            // A status that is not an HTTP status says nothing of who caused the failure,
            // and the API refuses an event with one.
            let status_code = u16::try_from(*status_code)
                .ok()
                .filter(|status_code| (100..=599).contains(status_code));
            let is_user_error = status_code.is_some_and(is_user_error);
            let severity = failure_severity(is_user_error);
            let request = RequestDetails {
                debug_id: debug_id.clone(),
                status_code,
            };
            let name = EventName::APPLICATION_ERROR;
            Some(TelemetryEvent::new(name, severity, request))
        }
        // The response ended, or could not be read any further, before the generation's
        // last event.
        GenerateError::Disconnected { .. } => {
            let request = RequestDetails {
                debug_id: started_as.map(str::to_owned),
                status_code: None,
            };
            let name = EventName::DISCONNECTED;
            Some(TelemetryEvent::new(name, Severity::Error, request))
        }
        // The server sent something this SDK cannot read.
        GenerateError::InvalidResponse { .. } => {
            let request = RequestDetails {
                debug_id: started_as.map(str::to_owned),
                status_code: None,
            };
            let name = EventName::INVALID_RESPONSE;
            Some(TelemetryEvent::new(name, Severity::Error, request))
        }
    }
}

/// The event that reports that the request that opens a generation's stream got no
/// answer with `error`, so the event knows no debug_id or status of it.
fn no_answer_event(error: &ApiError) -> Option<TelemetryEvent> {
    let name = match error {
        ApiError::Connection { .. } => EventName::CONNECTION_ERROR,
        ApiError::Timeout { .. } => EventName::TIMEOUT_ERROR,
        // Never a failure of the request that opens the stream: a refusal is
        // `GenerateError::NotStarted`, and the stream's response is not a body that is
        // decoded whole.
        ApiError::Status(_) | ApiError::ResponseValidation(_) => return None,
    };
    Some(TelemetryEvent::new(
        name,
        Severity::Error,
        RequestDetails::default(),
    ))
}

/// Whether a failure with `status_code` is one the caller caused, as a request for a
/// model it may not sample is, and not one of the API. A 408 is the API's.
fn is_user_error(status_code: u16) -> bool {
    (400..500).contains(&status_code) && status_code != 408
}

/// A failure the caller caused is a warning, and one of the API an error.
fn failure_severity(is_user_error: bool) -> Severity {
    if is_user_error {
        return Severity::Warning;
    }
    Severity::Error
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;
    use crate::http::{Method, RequestLine};

    /// What the API is sent of the event that reports `error`, for a generation that
    /// the server started as `gen-1`.
    fn reported(error: &GenerateError) -> Value {
        let event = failure_event(error, Some("gen-1")).unwrap();
        serde_json::to_value(event).unwrap()
    }

    fn request_line() -> RequestLine {
        RequestLine {
            method: Method::POST,
            base_url: "https://api.test".to_owned(),
            path: "/api/v1/inference/generate".to_owned(),
        }
    }

    /// A client that cannot reach the API is the one failure the API's own logs never
    /// show, so this report is the only record of it. The error names the URL of the
    /// request and says how it failed in words this SDK did not choose, and the report
    /// must hold none of that.
    #[test]
    fn a_request_that_got_no_answer_is_reported_as_a_connection_error_and_no_more() {
        let refused = GenerateError::Api(ApiError::Connection {
            request: request_line(),
            message: "tcp connect error: Connection refused".to_owned(),
        });

        let event = reported(&refused);

        assert_eq!(event["event_name"], "generate.connection_error");
        assert_eq!(event["severity"], "ERROR");
        assert_eq!(event["debug_id"], Value::Null);
        assert_eq!(event["status_code"], Value::Null);
    }

    /// A request that reached a server too slow to answer it fails for another reason
    /// than one that reached none, and the two are fixed in different places.
    #[test]
    fn a_request_that_got_no_answer_in_time_is_reported_as_a_timeout_error() {
        let timed_out = GenerateError::Api(ApiError::Timeout {
            request: request_line(),
            message: "the stream did not open in time".to_owned(),
        });

        let event = reported(&timed_out);

        assert_eq!(event["event_name"], "generate.timeout_error");
        assert_eq!(event["severity"], "ERROR");
    }

    /// A failure on the stream never shows as an HTTP status, so the API's request
    /// metrics count its stream as a success. The report must carry the debug_id the
    /// failure is looked up by and the status it failed with, and not the server's
    /// message.
    #[test]
    fn a_failure_the_server_reports_on_the_stream_is_reported_as_an_application_error() {
        let failed = GenerateError::Failed {
            status_code: 500,
            message: "the sampler failed".to_owned(),
            request_id: Some(1),
            debug_id: Some("gen-1".to_owned()),
        };

        let event = reported(&failed);

        assert_eq!(event["event_name"], "generate.application_error");
        assert_eq!(event["severity"], "ERROR");
        assert_eq!(event["debug_id"], "gen-1");
        assert_eq!(event["status_code"], 500);
    }

    /// A response this SDK cannot read means the server and a released SDK disagree
    /// about the protocol, which the server cannot see: to it, the client just left.
    /// The report is how the API is told.
    #[test]
    fn a_response_the_sdk_cannot_read_is_reported_as_an_invalid_response() {
        let unreadable = GenerateError::InvalidResponse {
            message: "the server sent a response of an unknown kind".to_owned(),
        };

        let event = reported(&unreadable);

        assert_eq!(event["event_name"], "generate.invalid_response");
        assert_eq!(event["severity"], "ERROR");
        assert_eq!(event["debug_id"], "gen-1");
    }
}
