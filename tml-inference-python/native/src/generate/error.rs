//! Why a generation failed: [`GenerateError`].

use std::fmt;
use std::time::Duration;

use serde::Deserialize;

use crate::auth::{AuthError, AuthedRequestError};
use crate::http::{ApiError, Response};

/// Why a generation did not run to its end.
#[derive(Debug)]
pub enum GenerateError {
    /// The request cannot be sent as it is.
    InvalidRequest { message: String },
    /// The client could not get a JWT to make the request with.
    Auth(AuthError),
    /// The server refused to start the generation: it answered the request that opens
    /// the stream with an error status.
    NotStarted {
        /// The server's answer.
        response: Box<Response>,
        /// Why, in the API's words. If the answer is not the API's, as a proxy's is
        /// not, a description of the answer.
        message: String,
        /// What the API's logs know the refusal by. `None` if the answer names none.
        debug_id: Option<String>,
    },
    /// The request that opens the stream got no answer: the server could not be
    /// reached, or took too long.
    Api(ApiError),
    /// The server reported, on the stream, that the generation or the stream failed.
    Failed {
        /// The HTTP status the failure would have had as a response.
        status_code: i32,
        message: String,
        /// The number, on its stream, of the request that failed. `None` for a failure
        /// of the stream that no one request caused.
        request_id: Option<i32>,
        /// What the server's logs know the generation by. `None` if the server failed
        /// before it said.
        debug_id: Option<String>,
    },
    /// The response ended, or could not be read any further, before the generation's
    /// last response.
    Disconnected {
        /// What the server's logs know the generation by. `None` if the stream ended
        /// before the server said.
        debug_id: Option<String>,
        /// How long the stream had been open when it ended.
        open_for: Duration,
        /// How many events had arrived on the stream.
        events: u64,
        /// How long before the end the last event arrived, or the stream opened if no
        /// event had.
        idle_for: Duration,
        ending: StreamEnding,
    },
    /// The generation stopped with no event that ends it and no failure, as when what
    /// runs it is gone.
    Abandoned,
    /// The server sent something this SDK cannot read.
    InvalidResponse { message: String },
}

impl fmt::Display for GenerateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auth(error) => write!(f, "{error}"),
            Self::NotStarted {
                response,
                message,
                debug_id: _,
            } => write!(
                f,
                "the generation failed to start with status {}: {message}",
                response.status.as_u16()
            ),
            Self::Api(error) => write!(f, "{error}"),
            Self::Failed {
                status_code,
                message,
                request_id: _,
                debug_id: _,
            } => write!(
                f,
                "the generation failed with status {status_code}: {message}"
            ),
            Self::Disconnected {
                debug_id: _,
                open_for,
                events,
                idle_for,
                ending,
            } => {
                let open_for = open_for.as_secs_f64();
                write!(
                    f,
                    "the server disconnected {open_for:.1} s after the generation's stream opened, "
                )?;
                match events {
                    0 => f.write_str("after no events")?,
                    1 => f.write_str("after 1 event")?,
                    _ => write!(f, "after {events} events")?,
                }
                if *events > 0 {
                    write!(f, ", the last {:.1} s earlier", idle_for.as_secs_f64())?;
                }
                write!(f, ": {ending}")
            }
            Self::InvalidRequest { message } | Self::InvalidResponse { message } => {
                f.write_str(message)
            }
            Self::Abandoned => f.write_str("the generation was abandoned before it ended"),
        }
    }
}

impl std::error::Error for GenerateError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Auth(error) => Some(error),
            Self::Api(error) => Some(error),
            Self::InvalidRequest { .. }
            | Self::NotStarted { .. }
            | Self::Failed { .. }
            | Self::Disconnected { .. }
            | Self::Abandoned
            | Self::InvalidResponse { .. } => None,
        }
    }
}

impl From<AuthError> for GenerateError {
    fn from(error: AuthError) -> Self {
        Self::Auth(error)
    }
}

impl From<AuthedRequestError> for GenerateError {
    fn from(error: AuthedRequestError) -> Self {
        match error {
            AuthedRequestError::Auth(error) => Self::Auth(error),
            AuthedRequestError::Request(error) => Self::from(error),
        }
    }
}

impl From<ApiError> for GenerateError {
    fn from(error: ApiError) -> Self {
        match error {
            ApiError::Status(response) => not_started(response),
            ApiError::Connection { .. }
            | ApiError::Timeout { .. }
            | ApiError::ResponseValidation(_) => Self::Api(error),
        }
    }
}

/// How a generation's stream ended before the generation did.
#[derive(Debug)]
pub enum StreamEnding {
    /// The response ended where a frame could.
    Ended,
    /// The response ended inside a frame.
    EndedInsideFrame,
    /// The response could not be read any further.
    ReadFailed {
        /// Why, as the HTTP client said.
        message: String,
    },
}

impl fmt::Display for StreamEnding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ended => f.write_str("the response ended before the generation did"),
            Self::EndedInsideFrame => f.write_str("the response ended inside a frame"),
            Self::ReadFailed { message } => f.write_str(message),
        }
    }
}

/// The failure of a generation that the server refused to start with `response`.
fn not_started(response: Box<Response>) -> GenerateError {
    let Ok(refusal) = serde_json::from_slice::<Refusal>(&response.body) else {
        return GenerateError::NotStarted {
            message: ApiError::Status(response.clone()).to_string(),
            debug_id: None,
            response,
        };
    };
    GenerateError::NotStarted {
        response,
        message: refusal.detail,
        debug_id: refusal.debug_id,
    }
}

/// The body of the API's refusal to open a stream.
#[derive(Deserialize)]
struct Refusal {
    detail: String,
    debug_id: Option<String>,
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use reqwest::header::HeaderMap;
    use reqwest::StatusCode;

    use super::*;
    use crate::http::{Method, RequestLine};

    fn refused_with(body: &'static str) -> GenerateError {
        let response = Response {
            request: RequestLine {
                method: Method::POST,
                base_url: "https://api.test".to_owned(),
                path: "/api/v1/inference/generate".to_owned(),
            },
            status: StatusCode::BAD_REQUEST,
            headers: HeaderMap::new(),
            body: Bytes::from_static(body.as_bytes()),
        };
        ApiError::Status(Box::new(response)).into()
    }

    /// A caller reads why its generation did not start, and reports the refusal by its
    /// debug_id, from the API's JSON answer. An answer that is not the API's, as a
    /// proxy's is not, still has to say what it was.
    #[test]
    fn a_refusal_to_start_says_why_in_the_words_of_the_api() {
        let refused = refused_with(r#"{"detail": "No such model.", "debug_id": "refusal-1"}"#);
        let GenerateError::NotStarted {
            message, debug_id, ..
        } = refused
        else {
            panic!("{refused}");
        };
        assert_eq!(message, "No such model.");
        assert_eq!(debug_id.as_deref(), Some("refusal-1"));

        let from_a_proxy = refused_with("<html>Bad Gateway</html>");
        let GenerateError::NotStarted {
            message, debug_id, ..
        } = from_a_proxy
        else {
            panic!("{from_a_proxy}");
        };
        assert!(message.contains("<html>Bad Gateway</html>"), "{message}");
        assert_eq!(debug_id, None);
    }
}
