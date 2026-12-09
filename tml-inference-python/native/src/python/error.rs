//! A failure as the exception the package raises for it.

use std::fmt::Display;
use std::time::SystemTime;

use pyo3::import_exception;
use pyo3::prelude::*;

use crate::auth::AuthError;
use crate::generate::error::GenerateError;
use crate::http::retry::requested_delay;
use crate::http::ApiError;

import_exception!(tml_inference._exceptions, InferenceError);
import_exception!(tml_inference._exceptions, APIConnectionError);
import_exception!(tml_inference._exceptions, APIStatusError);
import_exception!(tml_inference._exceptions, GenerateStartError);
import_exception!(tml_inference._exceptions, GenerateDisconnectedError);
import_exception!(tml_inference._exceptions, APIResponseValidationError);

impl From<GenerateError> for PyErr {
    fn from(error: GenerateError) -> Self {
        match error {
            GenerateError::Auth(error) => error.into(),
            GenerateError::NotStarted {
                response,
                message,
                debug_id,
            } => {
                let retry_after = requested_delay(&response, SystemTime::now());
                let retry_after = retry_after.map(|delay| delay.as_secs_f64());
                // The stream never opened, so its request has no number on it.
                let request_id: Option<i32> = None;
                let status_code = response.status.as_u16();
                GenerateStartError::new_err((
                    message,
                    status_code,
                    request_id,
                    retry_after,
                    debug_id,
                ))
            }
            GenerateError::Api(error) => api_error(&error, error.to_string()),
            GenerateError::InvalidRequest { message } => inference_error(message),
            GenerateError::Failed {
                status_code,
                message,
                request_id,
                debug_id,
            } => APIStatusError::new_err((message, status_code, request_id, None::<f64>, debug_id)),
            GenerateError::Disconnected { ref debug_id, .. } => {
                GenerateDisconnectedError::new_err((error.to_string(), debug_id.clone()))
            }
            GenerateError::Abandoned => APIConnectionError::new_err(error.to_string()),
            GenerateError::InvalidResponse { message } => {
                APIResponseValidationError::new_err(message)
            }
        }
    }
}

impl From<AuthError> for PyErr {
    fn from(error: AuthError) -> Self {
        match error.api_error() {
            Some(request_error) => api_error(request_error, error.to_string()),
            None => inference_error(error),
        }
    }
}

/// The package's base exception, for a failure that is not the API's.
pub(super) fn inference_error(error: impl Display) -> PyErr {
    InferenceError::new_err(error.to_string())
}

/// The exception for a request that failed with `error`, which says `message`.
fn api_error(error: &ApiError, message: String) -> PyErr {
    match error {
        ApiError::Status(response) => {
            let retry_after = requested_delay(response, SystemTime::now());
            let retry_after = retry_after.map(|delay| delay.as_secs_f64());
            // The stream never opened, so its request has no number on it.
            let request_id: Option<i32> = None;
            APIStatusError::new_err((message, response.status.as_u16(), request_id, retry_after))
        }
        ApiError::Connection { .. } | ApiError::Timeout { .. } => {
            APIConnectionError::new_err(message)
        }
        ApiError::ResponseValidation(_) => APIResponseValidationError::new_err(message),
    }
}
