//! Hand Rust streams to Python as async iterators via [`StreamIterator`].

use std::pin::Pin;
use std::sync::Arc;

use futures_util::{Stream, StreamExt};
use pyo3::exceptions::PyStopAsyncIteration;
use pyo3::prelude::*;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use crate::bridge::spawn_future;

/// A Rust stream as a Python async iterator, for `async for item in stream`.
///
/// Each `__anext__` returns an `asyncio.Future` of the calling loop for the stream's next
/// item. The stream is polled on the shared tokio runtime, and only while an `__anext__`
/// waits for an item, so a slow consumer holds the stream back rather than have it buffered.
///
/// The iteration is over when the stream ends, when it yields an error, which that
/// `__anext__` raises, when an `__anext__` future is cancelled, or on `aclose()`. The
/// stream is dropped at that point, and every later `__anext__` raises
/// `StopAsyncIteration`. The SDK's Python wrapper does not cancel a read when a caller's
/// wait for it ends early, so a cancelled `__anext__` is one cancelled anyway, as when its
/// loop shuts down.
#[pyclass(frozen)]
pub struct StreamIterator {
    stream: Arc<dyn AnyStream>,
}

impl StreamIterator {
    /// Needs no interpreter, so a native task can build the iterator it returns.
    pub fn new<S, T, E>(stream: S) -> Self
    where
        S: Stream<Item = Result<T, E>> + Send + 'static,
        T: for<'a> IntoPyObject<'a> + Send + 'static,
        E: Into<PyErr> + Send + 'static,
    {
        Self {
            stream: Arc::new(SharedStream {
                stream: Mutex::new(Some(Box::pin(stream))),
                closed: CancellationToken::new(),
            }),
        }
    }
}

#[pymethods]
impl StreamIterator {
    fn __aiter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __anext__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let next = self.stream.clone().next(py)?;
        let close = CloseOnCancel {
            stream: self.stream.clone(),
        };
        if let Err(error) = next.call_method1("add_done_callback", (close,)) {
            // A cancellation of this call would go unnoticed, so the iteration ends now.
            self.stream.close();
            return Err(error);
        }
        Ok(next)
    }

    /// Ends the iteration, for a consumer that stops before the stream does. Awaited like
    /// an async generator's `aclose()`, so `contextlib.aclosing` takes the iterator.
    ///
    /// An `__anext__` that is waiting for an item stops waiting and raises
    /// `StopAsyncIteration`, so the stream is dropped now and not behind its next item.
    fn aclose<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.stream.close();
        spawn_future(py, async { Ok::<(), PyErr>(()) })
    }

    /// Ends the iteration as `aclose` does, without waiting: for a caller that cannot
    /// await, such as blocking code or a callback on the event loop.
    fn close(&self) {
        self.stream.close();
    }
}

/// Callback wrapper to pass to asyncio.Future.add_done_callback to end the iteration
/// if the `__anext__` future is cancelled from Python. A backstop: the SDK's wrapper never
/// cancels a read for a caller, so this is a read cancelled anyway, as by its loop shutting
/// down.
///
/// The bridge aborts the task of a cancelled future, which drops the stream when the
/// task is still waiting for the item. A task that already has the item has put the
/// stream back, and the item is lost with the cancelled future; closing here keeps a
/// later `__anext__` from carrying on behind the lost item.
#[pyclass(frozen)]
struct CloseOnCancel {
    stream: Arc<dyn AnyStream>,
}

#[pymethods]
impl CloseOnCancel {
    fn __call__(&self, future: &Bound<'_, PyAny>) -> PyResult<()> {
        if future.call_method0("cancelled")?.is_truthy()? {
            self.stream.close();
        }
        Ok(())
    }
}

/// A stream of any item type: what lets one Python class hold every stream.
trait AnyStream: Send + Sync {
    /// The `asyncio.Future` of the stream's next item.
    fn next<'py>(self: Arc<Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>>;

    /// Ends the iteration. Never waits, so the loop's thread can call it.
    fn close(&self);
}

/// A stream shared by the iterator and the tasks of its `__anext__` calls.
struct SharedStream<S> {
    /// `None` once the iteration is over. Held while a task waits for an item, so
    /// `__anext__` calls made while another is waiting each get an item of their own.
    stream: Mutex<Option<Pin<Box<S>>>>,
    /// Cancelled by `close`, which cannot wait for a task that holds `stream`: it wakes
    /// that task, which drops the stream.
    closed: CancellationToken,
}

impl<S, T, E> AnyStream for SharedStream<S>
where
    S: Stream<Item = Result<T, E>> + Send + 'static,
    T: for<'a> IntoPyObject<'a> + Send + 'static,
    E: Into<PyErr> + Send + 'static,
{
    fn next<'py>(self: Arc<Self>, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        spawn_future(py, async move { self.next_item().await })
    }

    fn close(&self) {
        self.closed.cancel();
        self.drop_unheld_stream();
    }
}

impl<S, T, E> SharedStream<S>
where
    S: Stream<Item = Result<T, E>>,
{
    async fn next_item(&self) -> Result<T, NoItem<E>> {
        let mut shared = self.stream.lock().await;
        // Taken out and put back only behind an item, so the stream is dropped however
        // else the wait ends: the end of the stream, an error, a `close`, or this task's
        // abort.
        let mut stream = shared.take().ok_or(NoItem::Ended)?;
        let Some(next) = self.closed.run_until_cancelled(stream.next()).await else {
            return Err(NoItem::Ended);
        };
        match next {
            Some(Ok(item)) => {
                *shared = Some(stream);
                drop(shared);
                // A `close` after the item arrived found the stream held and left it to
                // this task.
                if self.closed.is_cancelled() {
                    self.drop_unheld_stream();
                }
                Ok(item)
            }
            Some(Err(error)) => Err(NoItem::Failed(error)),
            None => Err(NoItem::Ended),
        }
    }

    /// Drops the stream unless a task holds it. A task that is aborted takes the stream
    /// with it, one that `close` wakes drops it, and one that puts the stream back checks
    /// `closed` afterwards.
    fn drop_unheld_stream(&self) {
        if let Ok(mut stream) = self.stream.try_lock() {
            *stream = None;
        }
    }
}

/// Why an `__anext__` has no item to return.
enum NoItem<E> {
    /// The iteration is over.
    Ended,
    /// The stream yielded this error.
    Failed(E),
}

impl<E: Into<PyErr>> From<NoItem<E>> for PyErr {
    fn from(no_item: NoItem<E>) -> Self {
        match no_item {
            NoItem::Ended => PyStopAsyncIteration::new_err(()),
            NoItem::Failed(error) => error.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CStr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use futures_util::stream;
    use pyo3::exceptions::PyValueError;
    use tokio::sync::mpsc;

    use super::*;
    use crate::event_loop::tests::run_on_loop;

    /// What a test feeds its stream: an item, or `None` to end it.
    type Fed = Option<PyResult<i64>>;

    /// Feeds one stream from Python, so a test decides when each item arrives and how
    /// the stream ends.
    #[pyclass(frozen)]
    struct Feed {
        sender: mpsc::UnboundedSender<Fed>,
        /// Taken by the stream.
        receiver: std::sync::Mutex<Option<mpsc::UnboundedReceiver<Fed>>>,
        /// What the stream has yielded so far.
        yielded: Arc<AtomicUsize>,
        /// How many times the stream has been polled, with or without an item.
        polled: Arc<AtomicUsize>,
    }

    #[pymethods]
    impl Feed {
        #[new]
        fn new() -> Self {
            let (sender, receiver) = mpsc::unbounded_channel();
            Self {
                sender,
                receiver: std::sync::Mutex::new(Some(receiver)),
                yielded: Arc::default(),
                polled: Arc::default(),
            }
        }

        /// The iterator over what is fed.
        fn stream(&self) -> StreamIterator {
            let mut receiver = self.receiver.lock().unwrap().take().expect("one stream");
            let yielded = self.yielded.clone();
            let polled = self.polled.clone();
            StreamIterator::new(stream::poll_fn(move |context| {
                polled.fetch_add(1, Ordering::SeqCst);
                let fed = receiver.poll_recv(context);
                if fed.is_ready() {
                    yielded.fetch_add(1, Ordering::SeqCst);
                }
                fed.map(Option::flatten)
            }))
        }

        fn send(&self, value: i64) {
            self.feed(Some(Ok(value)));
        }

        fn fail(&self, message: String) {
            self.feed(Some(Err(PyValueError::new_err(message))));
        }

        fn end(&self) {
            self.feed(None);
        }

        /// Spins, holding the GIL, until the stream has yielded `count` times. The loop
        /// cannot run meanwhile, so what was yielded has not reached Python yet.
        fn wait_yielded(&self, count: usize) {
            let deadline = Instant::now() + Duration::from_secs(10);
            while self.yielded.load(Ordering::SeqCst) < count {
                assert!(Instant::now() < deadline, "the stream was not polled");
                std::thread::yield_now();
            }
        }

        /// Spins, holding the GIL, until the stream has been polled: an `__anext__` is
        /// then waiting on it.
        fn wait_polled(&self) {
            let deadline = Instant::now() + Duration::from_secs(10);
            while self.polled.load(Ordering::SeqCst) == 0 {
                assert!(Instant::now() < deadline, "the stream was not polled");
                std::thread::yield_now();
            }
        }

        /// Waits, with the GIL released, until the stream has been dropped.
        fn wait_dropped(&self, py: Python<'_>) {
            py.detach(|| {
                let deadline = Instant::now() + Duration::from_secs(10);
                while !self.sender.is_closed() {
                    assert!(Instant::now() < deadline, "the stream is still alive");
                    std::thread::yield_now();
                }
            });
        }
    }

    impl Feed {
        fn feed(&self, fed: Fed) {
            // A dropped stream takes nothing more.
            let _ = self.sender.send(fed);
        }
    }

    /// Runs `main(feed)` on a fresh loop and returns what it returns.
    fn run<'py>(py: Python<'py>, main_source: &CStr) -> PyResult<Bound<'py, PyAny>> {
        run_on_loop(py, main_source, (Feed::new(),))
    }

    /// The contract `async for` relies on: an `__anext__` made before its item exists
    /// gets that item, items keep their order, and the end of the stream stops the loop
    /// instead of leaving it waiting.
    #[test]
    fn items_arrive_in_order_until_the_stream_ends() {
        Python::initialize();
        Python::attach(|py| {
            let (first, rest, after): (i64, Vec<i64>, String) = run(
                py,
                c"import asyncio

async def main(feed):
    stream = feed.stream()
    waiting = stream.__anext__()
    assert isinstance(waiting, asyncio.Future)
    feed.send(1)
    feed.send(2)
    feed.send(3)
    feed.end()
    async with asyncio.timeout(10):
        first = await waiting
        rest = [item async for item in stream]
        feed.wait_dropped()
        return first, rest, await anext(stream, 'over')
",
            )
            .unwrap()
            .extract()
            .unwrap();
            assert_eq!((first, rest, after.as_str()), (1, vec![2, 3], "over"));
        });
    }

    /// An error must reach the caller as its own exception, once, and release the
    /// stream: an iterator that kept a failed stream would hold its resources for as
    /// long as anything referenced the iterator.
    #[test]
    fn an_error_is_raised_and_ends_the_iteration() {
        Python::initialize();
        Python::attach(|py| {
            let (seen, error, after): (Vec<i64>, String, String) = run(
                py,
                c"import asyncio

async def main(feed):
    stream = feed.stream()
    feed.send(1)
    feed.fail('boom')
    feed.send(2)
    seen = []
    async with asyncio.timeout(10):
        try:
            async for item in stream:
                seen.append(item)
        except ValueError as raised:
            error = str(raised)
        feed.wait_dropped()
        return seen, error, await anext(stream, 'over')
",
            )
            .unwrap()
            .extract()
            .unwrap();
            assert_eq!(
                (seen, error.as_str(), after.as_str()),
                (vec![1], "boom", "over")
            );
        });
    }

    /// Cancelling is how a consumer walks away (a timeout, a task group tearing down).
    /// The stream must be released then, not when the iterator is collected, which a
    /// traceback can put off indefinitely.
    #[test]
    fn cancelling_a_waiting_anext_drops_the_stream() {
        Python::initialize();
        Python::attach(|py| {
            let after: String = run(
                py,
                c"import asyncio

async def main(feed):
    stream = feed.stream()
    waiting = stream.__anext__()
    waiting.cancel()
    await asyncio.sleep(0)  # the done callbacks run on the next iteration
    feed.wait_dropped()
    feed.send(1)
    async with asyncio.timeout(10):
        return await anext(stream, 'over')
",
            )
            .unwrap()
            .extract()
            .unwrap();
            assert_eq!(after, "over");
        });
    }

    /// The item of a cancelled `__anext__` is lost when the task already had it. A later
    /// `__anext__` that returned the item behind it would hand the caller a stream with
    /// a hole in it.
    #[test]
    fn an_item_lost_to_a_cancellation_ends_the_iteration() {
        Python::initialize();
        Python::attach(|py| {
            let after: String = run(
                py,
                c"import asyncio

async def main(feed):
    stream = feed.stream()
    waiting = stream.__anext__()
    feed.send(1)
    feed.send(2)
    feed.wait_yielded(1)
    waiting.cancel()
    await asyncio.sleep(0)  # the done callbacks run on the next iteration
    async with asyncio.timeout(10):
        after = await anext(stream, 'over')
    feed.wait_dropped()
    return after
",
            )
            .unwrap()
            .extract()
            .unwrap();
            assert_eq!(after, "over");
        });
    }

    /// A consumer that leaves its loop early has no other way to release the stream
    /// before the iterator is collected.
    #[test]
    fn aclose_drops_the_stream() {
        Python::initialize();
        Python::attach(|py| {
            let (seen, after): (Vec<i64>, String) = run(
                py,
                c"import asyncio, contextlib

async def main(feed):
    feed.send(1)
    feed.send(2)
    seen = []
    async with asyncio.timeout(10):
        async with contextlib.aclosing(feed.stream()) as stream:
            async for item in stream:
                seen.append(item)
                break
        feed.wait_dropped()
        return seen, await anext(stream, 'over')
",
            )
            .unwrap()
            .extract()
            .unwrap();
            assert_eq!((seen, after.as_str()), (vec![1], "over"));
        });
    }

    /// Closing the iterator is the only way to stop a read that blocking code is waiting
    /// in, from another thread. Whatever feeds the stream has to stop at that moment: a
    /// read that kept the stream until its item arrived would keep it running for as long
    /// as no item came. `close()` must do this as `aclose()` does: it is what dropping the
    /// SDK's stream calls, and the SDK's Python tests only see fakes of it.
    #[test]
    fn aclose_ends_a_waiting_anext_and_drops_the_stream() {
        Python::initialize();
        for close in ["aclose", "close"] {
            Python::attach(|py| {
                let after: String = run_on_loop(
                    py,
                    c"import asyncio

async def main(feed, close):
    stream = feed.stream()
    waiting = stream.__anext__()
    feed.wait_polled()
    if close == 'aclose':
        await stream.aclose()
    else:
        stream.close()
    async with asyncio.timeout(10):
        try:
            await waiting
        except StopAsyncIteration:
            after = 'over'
        else:
            after = 'an item'
    feed.wait_dropped()
    return after
",
                    (Feed::new(), close),
                )
                .unwrap()
                .extract()
                .unwrap();
                assert_eq!(after, "over", "{close}");
            });
        }
    }
}
