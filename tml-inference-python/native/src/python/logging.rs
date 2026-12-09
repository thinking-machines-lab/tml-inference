//! Logging from native code through Python's `logging`.
//!
//! Native code logs to [`python_logger`] from any thread. One Python thread does the
//! logging for all of it: the thread of the event loop that Python names once with
//! `tml_inference._native.set_log_loop`. A record is queued for that loop and logged
//! there, like a future's completion, so the native thread that logs never attaches to
//! the interpreter.

use std::sync::{Arc, LazyLock, PoisonError, RwLock};

use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict, PyTuple};

use crate::event_loop::LoopQueue;
use crate::logging::{LogLevel, Logger};

/// The Python logger that native code logs to.
const PYTHON_LOGGER: &str = "tml_inference._native";

static PYTHON_LOGGER_OF_NATIVE_CODE: LazyLock<Arc<PyLogger>> = LazyLock::new(|| {
    Arc::new(PyLogger {
        queue: RwLock::new(None),
    })
});

/// The logger of native code in the extension module: everything logs through this one.
pub(super) fn python_logger() -> Arc<PyLogger> {
    PYTHON_LOGGER_OF_NATIVE_CODE.clone()
}

/// Logs to the Python logger `tml_inference._native`, by way of the loop that logs for
/// native code.
pub(super) struct PyLogger {
    /// The queue of the loop that Python named, once that loop has taken it.
    queue: RwLock<Option<Arc<LoopQueue>>>,
}

impl Logger for PyLogger {
    /// Never blocks and never attaches to the interpreter. Before Python has named
    /// the loop that logs, the record goes to stderr rather than nowhere.
    fn log(&self, level: LogLevel, message: String) {
        let queue = {
            let queue = self.queue.read().unwrap_or_else(PoisonError::into_inner);
            queue.clone()
        };
        let Some(queue) = queue else {
            eprintln!("{PYTHON_LOGGER} {level:?}: {message}");
            return;
        };
        queue.schedule(move |py| {
            let logged = py
                .import("logging")
                .and_then(|logging| logging.call_method1("getLogger", (PYTHON_LOGGER,)))
                .and_then(|logger| logger.call_method1(method(level), ("%s", message)));
            if let Err(error) = logged {
                error.write_unraisable(py, None);
            }
        });
    }
}

impl PyLogger {
    fn set_queue(&self, queue: Arc<LoopQueue>) {
        *self.queue.write().unwrap_or_else(PoisonError::into_inner) = Some(queue);
    }
}

/// `tml_inference._native.set_log_loop(loop)`: from here on, `loop`'s thread logs for
/// native code. Callable from any thread, and again to name another loop.
#[pyfunction]
#[pyo3(signature = (event_loop, /))]
pub(super) fn set_log_loop(event_loop: &Bound<'_, PyAny>) -> PyResult<()> {
    let py = event_loop.py();
    let target = event_loop.clone().unbind();
    // A loop's queue is set up on the loop's own thread: the loop takes it there.
    let take_queue = PyCFunction::new_closure(
        py,
        None,
        None,
        move |args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>| {
            let py = args.py();
            python_logger().set_queue(LoopQueue::of(py, target.bind(py))?);
            PyResult::Ok(())
        },
    )?;
    event_loop.call_method1("call_soon_threadsafe", (take_queue,))?;
    Ok(())
}

/// The method of a Python logger that logs at `level`.
fn method(level: LogLevel) -> &'static str {
    match level {
        LogLevel::Debug => "debug",
        LogLevel::Info => "info",
        LogLevel::Warning => "warning",
        LogLevel::Error => "error",
    }
}

#[cfg(test)]
mod tests {
    use pyo3::wrap_pyfunction;

    use super::*;
    use crate::event_loop::tests::run_on_loop;

    /// Native code logs from the runtime's threads, which never hold the interpreter.
    /// A record that only reached stderr, or arrived at another level, would be lost
    /// to whoever configured Python's logging to watch the SDK.
    #[test]
    fn records_logged_on_a_native_thread_reach_the_python_logger_at_their_level() {
        Python::initialize();
        Python::attach(|py| {
            let log = PyCFunction::new_closure(
                py,
                None,
                None,
                |_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>| {
                    // A thread that never attaches to the interpreter.
                    let native = std::thread::spawn(|| {
                        let logger = python_logger();
                        logger.log(LogLevel::Warning, "logging test: careful".to_owned());
                        logger.log(LogLevel::Debug, "logging test: detail".to_owned());
                    });
                    native.join().unwrap();
                },
            )
            .unwrap();
            let logged: Vec<String> = run_on_loop(
                py,
                c"import asyncio
import logging

async def main(set_log_loop, log):
    logged = []
    both_logged = asyncio.Event()

    def emit(record):
        # Other tests of the crate log through the same logger while this one runs.
        if not record.getMessage().startswith('logging test: '):
            return
        logged.append(f'{record.name} {record.levelname} {record.getMessage()}')
        if len(logged) == 2:
            both_logged.set()

    handler = logging.Handler()
    handler.emit = emit
    logger = logging.getLogger('tml_inference._native')
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)

    set_log_loop(asyncio.get_running_loop())
    # The loop takes the queue before this coroutine runs again.
    await asyncio.sleep(0)
    log()
    # Bounded, so that a record that never arrives fails the test.
    await asyncio.wait_for(both_logged.wait(), timeout=60)
    return logged
",
                (wrap_pyfunction!(set_log_loop, py).unwrap(), log),
            )
            .unwrap()
            .extract()
            .unwrap();
            assert_eq!(
                logged,
                [
                    "tml_inference._native WARNING logging test: careful",
                    "tml_inference._native DEBUG logging test: detail"
                ]
            );
        });
    }
}
