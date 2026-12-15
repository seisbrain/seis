//! Text and file helpers of ``aseis.io`` (``aseis_core::text``): decoding
//! with one rule on every platform, and atomic writes of bytes as they are.

use std::path::PathBuf;

use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;

/// The text of a file's bytes ``data`` (``bytes`` or ``bytearray``, read
/// without a copy for ``bytes``): UTF-8 with invalid sequences replaced by
/// U+FFFD, a leading byte order mark dropped, and ``\r\n`` and lone ``\r``
/// line endings made ``\n``. The locale's encoding is never used.
#[pyfunction]
fn decode_text(py: Python<'_>, data: PyBackedBytes) -> String {
    py.detach(|| aseis_core::text::decode(&data).into_owned())
}

/// The text of the file ``path``, decoded as :func:`decode_text` does
/// (read without the GIL). ``OSError`` if it cannot be read.
#[pyfunction]
fn read_text(py: Python<'_>, path: PathBuf) -> PyResult<String> {
    Ok(py.detach(|| aseis_core::text::read_text(&path))?)
}

/// Write ``data`` (``bytes`` or ``bytearray``) to ``path`` as it is (no
/// line ending translation), atomically: a temporary file next to
/// ``path`` is written and renamed over it, so ``path`` holds the old
/// contents or the new ones, never a part. ``OSError`` if it cannot be
/// written; nothing is left behind then.
#[pyfunction]
fn write_file(py: Python<'_>, path: PathBuf, data: PyBackedBytes) -> PyResult<()> {
    Ok(py.detach(|| aseis_core::text::replace_file(&path, &data))?)
}

/// Rename the file ``source`` over ``path`` (POSIX semantics on Windows:
/// an open or memory-mapped ``path`` is replaced too), removing
/// ``source`` if that fails. For writers that write a temporary file
/// themselves.
#[pyfunction]
fn rename_over(py: Python<'_>, source: PathBuf, path: PathBuf) -> PyResult<()> {
    Ok(py.detach(|| aseis_core::text::rename_over(&source, &path))?)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::common::functions!(m; decode_text, read_text, write_file, rename_over);
    Ok(())
}
