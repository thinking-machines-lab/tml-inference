//! Where native code logs: a [`Logger`].

/// Takes what native code logs.
pub trait Logger: Send + Sync {
    /// Logs `message` at `level`. Native code calls this from any thread, the
    /// runtime's workers included, so it must not block.
    fn log(&self, level: LogLevel, message: String);
}

/// How severe a log record is, as Python's `logging` names its levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Debug,
    Info,
    Warning,
    Error,
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use super::*;

    /// A logger for tests that are not about what is logged.
    pub(crate) fn discard() -> Arc<dyn Logger> {
        struct Discard;

        impl Logger for Discard {
            fn log(&self, _level: LogLevel, _message: String) {}
        }

        Arc::new(Discard)
    }
}
