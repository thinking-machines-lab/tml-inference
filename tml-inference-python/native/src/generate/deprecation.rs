//! Deprecation notices: what the server tells a caller whose use of the API is going
//! away.

use reqwest::header::{HeaderMap, HeaderName};

use crate::logging::{LogLevel, Logger};

const NOTE_HEADER: HeaderName = HeaderName::from_static("x-deprecation-note");
const LEVEL_HEADER: HeaderName = HeaderName::from_static("x-deprecation-level");

/// Logs the deprecation notice that `headers`, the headers of a response, carry, if the
/// server sent one. The server chooses which callers it tells and how loudly: the
/// notice is an error if the response says so, and a warning otherwise.
pub(super) fn log_notice(logger: &dyn Logger, headers: &HeaderMap) {
    let Some(note) = headers.get(NOTE_HEADER) else {
        return;
    };
    // The server writes header values as Latin-1, where every byte is one character.
    let note: String = note.as_bytes().iter().copied().map(char::from).collect();
    let level = headers
        .get(LEVEL_HEADER)
        .map_or(LogLevel::Warning, |level| {
            match level.as_bytes().trim_ascii().eq_ignore_ascii_case(b"error") {
                true => LogLevel::Error,
                false => LogLevel::Warning,
            }
        });
    logger.log(level, format!("Deprecation notice: {note}"));
}
