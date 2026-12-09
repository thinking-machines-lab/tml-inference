//! Bytes that Python reads where they are, through a `memoryview`, instead of getting a
//! copy of them.

use std::ffi::{c_int, c_void};

use bytes::Bytes;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyMemoryView;

/// A read-only `memoryview` of `bytes`, which keeps them for as long as it lives.
pub fn view(py: Python<'_>, bytes: Bytes) -> PyResult<Bound<'_, PyMemoryView>> {
    let shared = Bound::new(py, SharedBytes { bytes })?;
    PyMemoryView::from(&shared)
}

/// What a `memoryview` made by [`view`] is a view of.
#[pyclass(frozen)]
struct SharedBytes {
    bytes: Bytes,
}

#[pymethods]
impl SharedBytes {
    /// # Safety
    ///
    /// For the interpreter to call, as the type's buffer slot, with a `view` to fill.
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let bytes = &slf.get().bytes;
        let start = bytes.as_ptr().cast_mut().cast::<c_void>();
        let length = bytes.len() as ffi::Py_ssize_t;
        let read_only = 1;
        // SAFETY: the view borrows `bytes`, which never change and which `slf` owns:
        // the view holds a reference to `slf` until it is released. A request for a
        // writable view is refused.
        let filled =
            unsafe { ffi::PyBuffer_FillInfo(view, slf.as_ptr(), start, length, read_only, flags) };
        if filled == -1 {
            return Err(PyErr::fetch(slf.py()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use pyo3::types::PyDict;

    use super::*;

    /// The view is all that Python has of the bytes. It must read every one of them
    /// after the Rust side has let go, and refuse a write, which would change them for
    /// every other reader.
    #[test]
    fn a_view_reads_the_bytes_and_refuses_a_write() {
        Python::initialize();
        Python::attach(|py| {
            let bytes = Bytes::from(vec![7_u8, 8, 9]);
            let locals = PyDict::new(py);
            locals.set_item("view", view(py, bytes).unwrap()).unwrap();

            py.run(
                cr#"
assert bytes(view) == b"\x07\x08\x09", bytes(view)
assert view.readonly
try:
    view[0] = 1
except TypeError:
    pass
else:
    raise AssertionError("the view was written to")
"#,
                None,
                Some(&locals),
            )
            .unwrap_or_else(|error| panic!("{error}"));
        });
    }
}
