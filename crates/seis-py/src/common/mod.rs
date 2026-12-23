//! Helpers shared by every program binding (``use crate::common::...``),
//! plus the ``seis._seis.common`` Python module.
//!
//! The binding pattern (AGENTS.md, "Bindings and zero copy"):
//!
//! * Inputs: take ``PyReadonlyArray`` arguments of any dimension and read
//!   them with [`view`] (or [`view_opt`]), which refuses unaligned arrays
//!   and strides that are not whole items instead of misreading them. Use [`array_arg`] for an argument taken as ``PyAny`` to get a
//!   ``ValueError`` (not ``TypeError``) for a wrong dtype or dimension.
//! * Arrow (the PyCapsule interface, ``__arrow_c_array__`` or
//!   ``__arrow_c_stream__``, imported through the C data interface): text
//!   columns with [`Strings`] (Arrow read as [`ArrowStrings`], ``&str``
//!   slices into the Arrow buffers, no per-string copy, UTF-8 checked; a
//!   list or numpy ``U`` array copied; [`Strings::extract_valid`] refuses
//!   nulls) and numeric columns with
//!   [`numeric_column`], which reads numpy arrays, and Arrow arrays of one
//!   chunk without nulls, without a copy.
//! * Zero-copy proof: build an [`Addresses`] from the hidden
//!   ``_debug_input_addresses`` flag, read inputs through
//!   [`Addresses::view`], [`Addresses::numeric`] or [`Addresses::strings`],
//!   and [`Addresses::attach`] the dict of data addresses to the result.
//! * Sizes: [`count`] for non-negative counts, [`limit`] and
//!   [`same_len`] before allocating per row, [`rows_checked`] for the rows
//!   of element-wise functions (limited to [`MAX_ROWS`] only when every
//!   input is broadcast, 0-d or one row), [`offsets`] for event offsets.
//!   They wrap ``seis_check``.
//! * Outputs: [`Columns`] moves owned ``Vec``/``Array`` values into numpy
//!   (``into_pyarray``, no copy) and text into pyarrow ``large_string``
//!   arrays: a [`Text`] built once in Rust without the GIL, in the
//!   reader's one release of it ([`detach_serial`] or [`detach_with`] hand
//!   the work the [`Unlocked`] token that builds it), then put with
//!   [`Columns::put_text`] ([`Columns::put_str`] for a slice of strings),
//!   exported without a copy (``pd.array(a, dtype="str")`` wraps it
//!   without a copy too).
//! * Tables passed as dicts of columns: [`Table`], typed getters by
//!   column name (``t.f64("latitude")``), errors and zero-copy addresses
//!   naming ``table['column']``, one length check ([`Table::same_len`]).
//! * Settings: one [`settings!`] list per configuration struct gives the
//!   keyword parser ([`settings::apply`], for ``**params``) and the dump
//!   for ``DEFAULTS`` ([`settings::Settings::dump`]); see [`settings`].
//! * Outputs of struct fields: [`columns!`] (``vec``, ``array`` and
//!   ``scalar`` fields of a result struct, and ``text`` columns already
//!   built, into one dict).
//! * Errors: [`value_error`] turns any ``Display`` error into
//!   ``ValueError``; use it rather than ``PyValueError::new_err``.
//! * Registration: [`functions!`] adds a list of ``#[pyfunction]``s.
//! * Parallel work: release the GIL with [`detach`], not ``py.detach``,
//!   so rayon runs on seis's own pool, which shrinks instead of panicking
//!   when threads cannot be started. Prove it in the program's Python
//!   tests with ``seis.test.assert_runs_on_seis_pool`` (Linux).
//!   Serial work that scales with the input (parsing and formatting text,
//!   file I/O, element-wise loops) also runs without the GIL, with
//!   ``py.detach`` (or [`detach_serial`], to build text columns), which is
//!   right only when nothing inside reaches rayon. Release the GIL once per
//!   call: taking it back can wait a whole switch interval (5 ms) while
//!   another Python thread runs.
//! * Files: ``decode_text``/``read_text`` decode text with one rule
//!   (``seis_core::text``: UTF-8 with replacement, no locale encoding,
//!   every line ending made ``\n``), ``write_file`` writes bytes as they
//!   are, atomically; ``seis.io`` reads and writes through them.
//! * Tests: ``seis._seis.common._testing`` holds the private test windows
//!   onto these helpers and onto ``seis_core::time``; no program uses it.

pub(crate) mod grid;
pub(crate) mod proj;
pub(crate) mod settings;
mod table;
mod text;
pub(crate) mod traces;
pub(crate) mod units;

pub(crate) use settings::settings;
pub(crate) use table::Table;

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Display;
use std::sync::atomic::{AtomicU64, Ordering};

use arrow_array::cast::AsArray;
use arrow_array::ffi::from_ffi_and_data_type;
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{Array, ArrayRef, ArrowPrimitiveType, LargeStringArray, make_array};
use arrow_buffer::{ArrowNativeType, ScalarBuffer};
use arrow_data::ffi::FFI_ArrowArray;
use arrow_schema::DataType;
use arrow_schema::ffi::FFI_ArrowSchema;
use ndarray::{ArrayView, ArrayView1, Dimension, Ix1};
use numpy::ndarray::{Array as NdArray, Array2};
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray,
    PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods, PyDict};
use rayon::prelude::*;
use seis_core::tensor::tensor_from_plane;
use seis_core::{geo, geom, time};

/// Rows of the element-wise functions of this module (outputs are
/// allocated per row, and a broadcast input takes no memory).
pub const MAX_ROWS: usize = 1 << 25;

/// Release the GIL and run `f` on seis's rayon pool.
///
/// Rayon's global pool is built on first use and, if its threads cannot be
/// spawned (``EAGAIN`` under an address-space or thread-count limit),
/// panics on that and every later parallel call, which reaches Python as
/// ``PanicException``. seis therefore runs its parallel work on its own
/// pool, built on first use with the requested number of threads
/// (as rayon would choose it; fewer under an address-space limit, see
/// [`affordable_threads`]), then half, and so on down to one. Results are identical for any thread count, so a smaller
/// pool changes only the speed. If not even one thread can be started, the
/// call raises ``RuntimeError`` and a later call tries again.
pub fn detach<T, F>(py: Python<'_>, f: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> T + Send,
{
    detach_with(py, |_| f())
}

/// The number of releases of the GIL by [`detach_with`] and
/// [`detach_serial`] (so by every helper here that releases it), which
/// the tests count per call (``_releases``): only these release it to
/// build a [`Text`], so a call cannot build its text in extra releases
/// unseen.
static RELEASES: AtomicU64 = AtomicU64::new(0);

/// [`detach`], whose work also gets the [`Unlocked`] token that builds
/// [`Text`] columns.
pub(crate) fn detach_with<T, F>(py: Python<'_>, f: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce(&Unlocked) -> T + Send,
{
    let pool = pool()?;
    RELEASES.fetch_add(1, Ordering::Relaxed);
    Ok(py.detach(|| pool.install(|| f(&Unlocked(())))))
}

/// ``py.detach`` for serial work (nothing inside reaches rayon), with the
/// [`Unlocked`] token that builds [`Text`] columns.
pub(crate) fn detach_serial<T, F>(py: Python<'_>, f: F) -> T
where
    T: Send,
    F: FnOnce(&Unlocked) -> T + Send,
{
    RELEASES.fetch_add(1, Ordering::Relaxed);
    py.detach(|| f(&Unlocked(())))
}

/// [`detach_with`] when `parallel`, else [`detach_serial`].
pub(crate) fn detach_if_with<T, F>(py: Python<'_>, parallel: bool, f: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce(&Unlocked) -> T + Send,
{
    if parallel {
        detach_with(py, f)
    } else {
        Ok(detach_serial(py, f))
    }
}

/// [`detach`] when `parallel`, else on this thread (where `f` must not use
/// rayon).
pub(crate) fn detach_if<T, F>(py: Python<'_>, parallel: bool, f: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> T + Send,
{
    detach_if_with(py, parallel, |_| f())
}

/// Below this many samples in all, a call runs on the calling thread:
/// handing the work to the thread pool would cost more than it saves. Only
/// the scheduling changes, so the results are the same.
const PARALLEL_MIN_SAMPLES: usize = 1 << 16;

/// Whether work of `samples` samples in all goes to the pool: when it is
/// large enough and the pool has more than one thread (a one-thread pool
/// would only move the work, and the data, to another core). Not from a
/// thread of a pool, which has a patch of a spool in work: waiting for
/// another pool it would take up the next patch, and the next within that.
pub(crate) fn parallel(py: Python<'_>, samples: usize) -> PyResult<bool> {
    let alone = rayon::current_thread_index().is_none();
    Ok(samples >= PARALLEL_MIN_SAMPLES && alone && pool_threads(py)? > 1)
}

/// The number of threads of seis's pool, asked once per process (a forked
/// child builds its own pool, which may have another size).
pub(crate) fn pool_threads(py: Python<'_>) -> PyResult<usize> {
    static THREADS: std::sync::Mutex<Option<(u32, usize)>> = std::sync::Mutex::new(None);
    let pid = std::process::id();
    let cached = *lock(&THREADS);
    if let Some((owner, n)) = cached
        && owner == pid
    {
        return Ok(n);
    }
    let n = detach(py, rayon::current_num_threads)?;
    *lock(&THREADS) = Some((pid, n));
    Ok(n)
}

/// seis's rayon pool (see [`detach`]).
///
/// A forked child inherits the pool but not its threads, so a pool built in
/// another process is replaced (and the inherited one leaked) rather than
/// waited on forever.
fn pool() -> PyResult<&'static rayon::ThreadPool> {
    type Slot = Option<(u32, &'static rayon::ThreadPool)>;
    static POOL: std::sync::Mutex<Slot> = std::sync::Mutex::new(None);
    let mut slot = lock(&POOL);
    let pid = std::process::id();
    if let Some((owner, pool)) = *slot
        && owner == pid
    {
        return Ok(pool);
    }
    let pool = affordable_threads(wanted_threads())
        .and_then(build_pool)
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    let pool: &'static rayon::ThreadPool = Box::leak(Box::new(pool));
    *slot = Some((pid, pool));
    Ok(pool)
}

/// The thread count rayon itself would choose: the first of
/// ``RAYON_NUM_THREADS`` and ``RAYON_RS_NUM_CPUS`` that is an integer, with
/// 0 meaning the CPU count, else the CPU count.
pub(crate) fn wanted_threads() -> usize {
    let cpus = || std::thread::available_parallelism().map_or(1, |n| n.get());
    for name in ["RAYON_NUM_THREADS", "RAYON_RS_NUM_CPUS"] {
        match std::env::var(name)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            Some(0) => return cpus(),
            Some(n) => return n,
            None => {}
        }
    }
    cpus()
}

/// Address space of the glibc malloc arena a pool worker makes on its first
/// allocation (64 MiB reserved, ``HEAP_MAX_SIZE``). With its stack (Rust's
/// default 2 MiB, or ``RUST_MIN_STACK``) a worker takes 66 MiB (measured:
/// 66.0 MiB a thread for pools of 1, 4 and 16 threads).
const ARENA_ADDRESS_SPACE: u64 = 64 << 20;

/// Address space a pool worker takes on Linux (see [`ARENA_ADDRESS_SPACE`]).
fn thread_address_space() -> u64 {
    let stack = std::env::var("RUST_MIN_STACK")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(2 << 20);
    stack.saturating_add(ARENA_ADDRESS_SPACE)
}

/// `wanted`, or fewer threads under a finite address-space limit
/// (``RLIMIT_AS``, as ``ulimit -v`` or a batch system's ``h_vmem`` set it;
/// Linux only): at most half the address space left (the limit minus the
/// process's size now) goes to workers, at [`thread_address_space`]
/// each (an arena is counted for every worker, as glibc makes one per
/// thread up to 8 per CPU), so the other half stays for the work.
/// Without the cap, the workers' arenas use up the space their work then
/// needs, and a failed allocation aborts the process (Rust does not
/// return it as an error). Fewer threads change only the speed. If not
/// even one worker fits in that half (a large ``RUST_MIN_STACK`` included),
/// an error (``RuntimeError``) says so rather than starting one anyway.
///
/// This leaves malloc alone (no ``M_ARENA_MAX``): the cap is local to
/// seis's pool, while an arena limit would change every thread of the
/// process.
fn affordable_threads(wanted: usize) -> Result<usize, String> {
    let Some(left) = address_space_left() else {
        return Ok(wanted);
    };
    let each = thread_address_space();
    let fits = usize::try_from(left / 2 / each).unwrap_or(usize::MAX);
    if fits == 0 {
        return Err(format!(
            "the address-space limit (RLIMIT_AS, e.g. ulimit -v) leaves {} MiB, \
             less than twice the {} MiB one worker thread needs (its stack, \
             RUST_MIN_STACK or 2 MiB, and a 64 MiB malloc arena; the other \
             half is kept for the work); raise the limit",
            left >> 20,
            each >> 20
        ));
    }
    Ok(wanted.min(fits))
}

/// The address space left under a finite ``RLIMIT_AS`` (bytes), read from
/// ``/proc/self``; None without a limit or off Linux.
fn address_space_left() -> Option<u64> {
    let limits = std::fs::read_to_string("/proc/self/limits").ok()?;
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    address_space_left_of(&limits, &status)
}

/// [`address_space_left`] from the texts of ``/proc/self/limits`` and
/// ``/proc/self/status``.
fn address_space_left_of(limits: &str, status: &str) -> Option<u64> {
    // "Max address space   <soft>   <hard>   bytes"
    let soft = limits
        .lines()
        .find_map(|l| l.strip_prefix("Max address space"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?; // ("unlimited" does not parse)
    // "VmSize:   <n> kB"
    let size = status
        .lines()
        .find_map(|l| l.strip_prefix("VmSize:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?
        .saturating_mul(1024);
    Some(soft.saturating_sub(size))
}

/// A pool of `wanted` threads, or of half as many each time spawning fails.
///
/// Two races make this fail on a loaded machine unless handled (both seen
/// under an address-space limit):
///
/// * A worker allocates as it starts (rayon's job queues), and Rust aborts
///   the process when an allocation fails. If workers start late, the
///   spawns after them may already have used the last address space. So
///   each worker is spawned only once the one before it has started.
/// * When a thread cannot be spawned, rayon stops the workers it already
///   started, but they exit in their own time, and their stacks keep the
///   address space (or thread count) that ran out until then. So every
///   thread of a failed attempt is joined before the next, smaller attempt.
fn build_pool(wanted: usize) -> Result<rayon::ThreadPool, String> {
    use std::sync::{Arc, Condvar, Mutex, PoisonError};
    use std::time::Duration;
    let mut n = wanted.max(1);
    loop {
        let threads = Arc::new(Mutex::new(Vec::new()));
        let started = Arc::new((Mutex::new(0usize), Condvar::new()));
        let (handles, ready, report) = (
            Arc::clone(&threads),
            Arc::clone(&started),
            Arc::clone(&started),
        );
        let built = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("seis-{i}"))
            .start_handler(move |_| {
                let (count, signal) = &*report;
                *lock(count) += 1;
                signal.notify_all();
            })
            .spawn_handler(move |thread| {
                let mut b = std::thread::Builder::new();
                if let Some(name) = thread.name() {
                    b = b.name(name.to_owned());
                }
                if let Some(size) = thread.stack_size() {
                    b = b.stack_size(size);
                }
                let before = lock(&handles).len();
                let handle = b.spawn(|| thread.run())?;
                let (count, signal) = &*ready;
                let mut count = lock(count);
                // (A worker that died starting never reports.)
                while *count <= before && !handle.is_finished() {
                    count = signal
                        .wait_timeout(count, Duration::from_millis(10))
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                }
                drop(count);
                lock(&handles).push(handle);
                Ok(())
            })
            .build();
        // The pool's own threads are detached (their handles dropped).
        let threads = std::mem::take(&mut *lock(&threads));
        match built {
            Ok(pool) => return Ok(pool),
            Err(e) => {
                for handle in threads {
                    // (A stopped worker returns; a panic in it is rayon's.)
                    let _ = handle.join();
                }
                if n == 1 {
                    return Err(format!("cannot start a worker thread: {e}"));
                }
                n /= 2;
            }
        }
    }
}

/// The value of `m`, also if another thread panicked while holding it.
fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// ``ValueError`` with the message of `e`.
pub(crate) fn value_error(e: impl Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The view of a numpy array, or ``ValueError`` if its data is unaligned
/// or its strides are not whole items (e.g. a field of a structured
/// array), which ``as_array`` would misread.
pub(crate) fn view<'a, T: Element, D: Dimension>(
    array: &'a PyReadonlyArray<'_, T, D>,
    name: &str,
) -> PyResult<ArrayView<'a, T, D>> {
    let item = std::mem::size_of::<T>() as isize;
    if !array.is_aligned() || array.strides().iter().any(|s| s % item != 0) {
        return Err(PyValueError::new_err(format!(
            "{name} is unaligned or its strides are not whole items; pass \
             np.ascontiguousarray({name})"
        )));
    }
    if array.len() == 0 && array.strides().iter().any(|step| *step < 0) {
        // (numpy's crate moves the pointer of a reversed axis by its length
        // less one, out of the data of an empty one)
        return ArrayView::from_shape(array.dims(), &[]).map_err(|e| value_error(e.to_string()));
    }
    Ok(array.as_array())
}

/// A view as a slice: borrowed when contiguous, else copied, at most
/// [`MAX_ROWS`] values (a strided or broadcast array of a few bytes cannot
/// claim terabytes).
pub(crate) fn slice<'a, T: Clone>(v: ArrayView1<'a, T>, name: &str) -> PyResult<Cow<'a, [T]>> {
    if let Some(s) = v.to_slice() {
        return Ok(Cow::Borrowed(s));
    }
    limit(&format!("the length of strided {name}"), v.len(), MAX_ROWS)?;
    Ok(Cow::Owned(v.to_vec()))
}

/// [`view`] of an optional array.
pub(crate) fn view_opt<'a, T: Element, D: Dimension>(
    array: &'a Option<PyReadonlyArray<'_, T, D>>,
    name: &str,
) -> PyResult<Option<ArrayView<'a, T, D>>> {
    array.as_ref().map(|a| view(a, name)).transpose()
}

/// A numpy array argument given as ``PyAny``, with ``ValueError`` naming
/// the expected dtype and dimension when it has another (pyo3's own
/// extraction raises ``TypeError``). The array is borrowed, not copied.
pub(crate) fn array_arg<'py, T: Element, D: Dimension>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<PyReadonlyArray<'py, T, D>> {
    let py = obj.py();
    let want = numpy::dtype::<T>(py);
    let Ok(untyped) = obj.cast::<PyUntypedArray>() else {
        return Err(PyValueError::new_err(format!(
            "{name}: must be a numpy array of {want}; pass np.ascontiguousarray({name}, \
             dtype=np.{want})"
        )));
    };
    let dtype = untyped.dtype();
    if !dtype.is_equiv_to(&want) {
        return Err(PyValueError::new_err(format!(
            "{name}: must have dtype {want}, got {dtype}; pass \
             np.ascontiguousarray({name}, dtype=np.{want})"
        )));
    }
    if let Some(ndim) = D::NDIM
        && untyped.ndim() != ndim
    {
        return Err(PyValueError::new_err(format!(
            "{name}: must have {ndim} dimension(s), got {}",
            untyped.ndim()
        )));
    }
    obj.extract::<PyReadonlyArray<'py, T, D>>()
}

/// Numeric element types that can also be read from Arrow without a copy
/// (Arrow booleans are bit-packed, so ``bool`` columns are numpy only).
pub(crate) trait ArrowNumeric: Element + ArrowNativeType {
    /// The Arrow primitive type of the same layout.
    type Arrow: ArrowPrimitiveType<Native = Self>;
    /// The value that stands for an Arrow null under [`Nulls::Nan`].
    const NAN: Option<Self>;
}

impl ArrowNumeric for f64 {
    type Arrow = Float64Type;
    const NAN: Option<Self> = Some(f64::NAN);
}

impl ArrowNumeric for i64 {
    type Arrow = Int64Type;
    const NAN: Option<Self> = None;
}

/// What to do with nulls in an Arrow numeric column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Nulls {
    /// Raise ``ValueError``.
    Reject,
    /// Copy the values with NaN for the nulls (float64 only; document it
    /// where used, since it is the one Arrow path that copies).
    Nan,
}

/// A one-dimensional numeric column read without a copy from a numpy
/// array or an Arrow array or stream; see [`numeric_column`].
pub(crate) enum NumericColumn<'py, T: ArrowNumeric> {
    /// A borrowed numpy array.
    Numpy(PyReadonlyArray1<'py, T>),
    /// The values buffer of a single-chunk Arrow array without nulls,
    /// shared (reference counted) with the exporter.
    Arrow(ScalarBuffer<T>),
    /// A copy with NaN for nulls ([`Nulls::Nan`]), or an empty stream.
    Filled(Vec<T>),
}

impl<T: ArrowNumeric> NumericColumn<'_, T> {
    /// The values (checked like [`view`] for numpy).
    pub(crate) fn view(&self, name: &str) -> PyResult<ArrayView1<'_, T>> {
        match self {
            Self::Numpy(a) => view(a, name),
            Self::Arrow(b) => Ok(ArrayView1::from(&b[..])),
            Self::Filled(v) => Ok(ArrayView1::from(&v[..])),
        }
    }
}

/// The C data interface struct in a capsule named `name`.
fn capsule_ptr<T>(capsule: &Bound<'_, PyAny>, name: &std::ffi::CStr) -> PyResult<*mut T> {
    let capsule = capsule.cast::<PyCapsule>()?;
    Ok(capsule.pointer_checked(Some(name))?.as_ptr().cast())
}

/// The C data interface's ``ArrowArray`` struct, field for field as the
/// Arrow specification lays it out (``arrow_data::ffi::FFI_ArrowArray`` is
/// the same ``repr(C)`` struct with private fields). [`check_array`] reads
/// it to refuse a malformed struct before arrow-rs imports it, since
/// arrow-rs asserts (panics) on, e.g., a buffer count that disagrees with
/// the type.
#[repr(C)]
struct RawArray {
    length: i64,
    null_count: i64,
    offset: i64,
    n_buffers: i64,
    n_children: i64,
    buffers: *const *const u8,
    children: *const *const RawArray,
    dictionary: *const RawArray,
    release: Option<unsafe extern "C" fn(*mut RawArray)>,
    private_data: *mut std::ffi::c_void,
}

const _: () = assert!(std::mem::size_of::<RawArray>() == std::mem::size_of::<FFI_ArrowArray>());

/// Largest ``length + offset`` of an imported array: arrow-rs multiplies it
/// by an item size of up to 32 bytes, which must not overflow.
const MAX_ARROW_LEN: i64 = i64::MAX >> 8;

/// The type of an Arrow schema struct if it is a flat array type (numbers,
/// times, text: no children, no dictionary), which is all seis reads.
fn flat_type(schema: &FFI_ArrowSchema) -> Result<DataType, String> {
    if schema.release().is_none() {
        return Err("its schema was already released".into());
    }
    let dt = DataType::try_from(schema).map_err(|e| e.to_string())?;
    if dt.is_nested() || matches!(dt, DataType::Dictionary(..) | DataType::RunEndEncoded(..)) {
        return Err(format!(
            "Arrow type {dt} is not supported (only flat arrays of numbers, times \
             or text)"
        ));
    }
    Ok(dt)
}

/// Why the array struct `array` cannot be imported as the flat type `dt`
/// (from [`flat_type`]), if it cannot: it is released (e.g. a capsule read
/// a second time), or its lengths, buffer count, buffer pointers, children
/// or dictionary disagree with `dt`. What remains (buffer contents and
/// sizes, offsets, UTF-8) is checked by ``validate_full`` after the import.
fn check_array(array: &FFI_ArrowArray, dt: &DataType) -> Result<(), String> {
    if array.is_released() {
        return Err("the array was already released (was its capsule read before?)".into());
    }
    // SAFETY: `FFI_ArrowArray` is the specification's `repr(C)` struct,
    // which `RawArray` mirrors field for field (same size, checked above).
    let raw = unsafe { &*std::ptr::from_ref(array).cast::<RawArray>() };
    if raw.length < 0 || raw.offset < 0 || raw.null_count < -1 || raw.n_buffers < 0 {
        return Err(format!(
            "negative length ({}), offset ({}), null count ({}) or buffer count ({})",
            raw.length, raw.offset, raw.null_count, raw.n_buffers
        ));
    }
    let Some(end) = raw
        .length
        .checked_add(raw.offset)
        .filter(|&e| e <= MAX_ARROW_LEN)
    else {
        return Err(format!(
            "length {} plus offset {} is too large",
            raw.length, raw.offset
        ));
    };
    if raw.n_children != 0 || !raw.dictionary.is_null() {
        return Err(format!(
            "it has children or a dictionary, which type {dt} does not"
        ));
    }
    let layout = arrow_data::layout(dt);
    let null_mask = usize::from(layout.can_contain_null_mask);
    // The validity bitmap, the type's buffers, and for a view type any
    // number of data buffers followed by their lengths.
    let fixed = null_mask + layout.buffers.len();
    let n = raw.n_buffers as usize;
    if (layout.variadic && n <= fixed) || (!layout.variadic && n != fixed) {
        let at_least = if layout.variadic { "at least " } else { "" };
        let want = fixed + usize::from(layout.variadic);
        return Err(format!(
            "it has {n} buffers, but type {dt} has {at_least}{want}"
        ));
    }
    if n > 0 && raw.buffers.is_null() {
        return Err("its buffer list is null".into());
    }
    // SAFETY: a non-null `buffers` holds `n_buffers` pointers.
    let buffer = |i: usize| unsafe { raw.buffers.add(i).read_unaligned() };
    let mut required: Vec<usize> = if end > 0 {
        (null_mask..fixed).collect()
    } else {
        Vec::new()
    };
    if layout.variadic && n > fixed + 1 {
        required.push(n - 1);
    }
    if let Some(i) = required.into_iter().find(|&i| buffer(i).is_null()) {
        return Err(format!("its buffer {i} is null"));
    }
    Ok(())
}

/// Import the array struct `array` as `dt` (from [`flat_type`]): checked
/// with [`check_array`] first, then validated in full (offsets, UTF-8 of
/// text) before an array is built from it, because arrow-rs imports
/// without validation and its array constructors assert. The null count
/// is counted from the validity bitmap, not taken from the producer (a
/// wrong count would let a null be read as a value). No buffer is copied.
fn import_array(mut array: FFI_ArrowArray, dt: &DataType) -> Result<ArrayRef, String> {
    // A refused `array` is dropped here, which releases it.
    check_array(&array, dt)?;
    // SAFETY: as in `check_array`; -1 is the interface's "not computed".
    unsafe { (*std::ptr::from_mut(&mut array).cast::<RawArray>()).null_count = -1 };
    // SAFETY: `array` is an unreleased struct of the C data interface
    // whose shape agrees with `dt` (checked above); it is moved in and
    // released when the last buffer referring to it is dropped.
    let data = unsafe { from_ffi_and_data_type(array, dt.clone()) }.map_err(|e| e.to_string())?;
    data.validate_full().map_err(|e| e.to_string())?;
    Ok(make_array(data))
}

/// The arrays of the C stream struct moved into `stream`.
fn import_stream(mut stream: FFI_ArrowArrayStream) -> Result<Vec<ArrayRef>, String> {
    if stream.release().is_none() {
        return Err("the stream was already released (was its capsule read before?)".into());
    }
    let (Some(get_schema), Some(get_next)) = (stream.get_schema(), stream.get_next()) else {
        return Err("the stream has no get_schema or get_next callback".into());
    };
    let mut schema = FFI_ArrowSchema::empty();
    // SAFETY: the callbacks of an unreleased stream, called on it.
    let code = unsafe { get_schema(&raw mut stream, &raw mut schema) };
    if code != 0 {
        return Err(format!("its get_schema failed with code {code}"));
    }
    let dt = flat_type(&schema)?;
    let mut chunks = Vec::new();
    loop {
        let mut array = FFI_ArrowArray::empty();
        // SAFETY: as above.
        let code = unsafe { get_next(&raw mut stream, &raw mut array) };
        if code != 0 {
            return Err(format!("its get_next failed with code {code}"));
        }
        if array.is_released() {
            // The end of the stream.
            return Ok(chunks);
        }
        chunks.push(import_array(array, &dt)?);
    }
}

/// The chunks of an Arrow array (``__arrow_c_array__``) or stream
/// (``__arrow_c_stream__``, e.g. a pandas Series or a pyarrow
/// ChunkedArray), imported through the C data interface without copying
/// any buffer and validated in full (offsets, and UTF-8 of text, so text
/// can be read as ``&str``); ``None`` for an object that is neither.
///
/// Only flat types are read (numbers, times, text). A malformed or reused
/// provider (a released capsule, a schema that disagrees with the array, a
/// wrong buffer count) raises ``ValueError``; nothing on this path panics.
pub(crate) fn arrow_chunks(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Option<Vec<ArrayRef>>> {
    let unreadable = |e: &dyn Display| {
        PyValueError::new_err(format!("{name} is not a readable Arrow array: {e}"))
    };
    if obj.hasattr("__arrow_c_array__")? {
        // The capsules stay alive until the import is done: their
        // destructors release whatever has not been moved out.
        let (schema, array): (Bound<'_, PyAny>, Bound<'_, PyAny>) = obj
            .call_method0("__arrow_c_array__")
            .and_then(|pair| pair.extract())
            .map_err(|e| unreadable(&e))?;
        let schema_ptr =
            capsule_ptr::<FFI_ArrowSchema>(&schema, c"arrow_schema").map_err(|e| unreadable(&e))?;
        let array_ptr =
            capsule_ptr::<FFI_ArrowArray>(&array, c"arrow_array").map_err(|e| unreadable(&e))?;
        // SAFETY: the capsule (alive here) holds a schema struct, as its
        // checked name says; it stays owned (and released) by the capsule.
        let dt = flat_type(unsafe { &*schema_ptr }).map_err(|e| unreadable(&e))?;
        // SAFETY: as above for the array struct; `from_raw` moves it out and
        // marks the capsule's struct released, so nothing is freed twice.
        let array = unsafe { FFI_ArrowArray::from_raw(array_ptr) };
        let chunk = import_array(array, &dt).map_err(|e| unreadable(&e))?;
        Ok(Some(vec![chunk]))
    } else if obj.hasattr("__arrow_c_stream__")? {
        let capsule = obj
            .call_method0("__arrow_c_stream__")
            .map_err(|e| unreadable(&e))?;
        let stream = capsule_ptr::<FFI_ArrowArrayStream>(&capsule, c"arrow_array_stream")
            .map_err(|e| unreadable(&e))?;
        // SAFETY: as above, for the stream struct of the live capsule.
        let stream = unsafe { FFI_ArrowArrayStream::from_raw(stream) };
        import_stream(stream).map(Some).map_err(|e| unreadable(&e))
    } else {
        Ok(None)
    }
}

/// A numeric column from a numpy array (the default path) or an Arrow
/// array or stream with zero copy.
///
/// An Arrow input must have the Arrow type of `T` (float64 or int64) and,
/// to be read without a copy, a single chunk without nulls. Several
/// chunks raise ``ValueError`` (combine them first, e.g.
/// ``ChunkedArray.combine_chunks()``, or iterate [`arrow_chunks`]); nulls
/// raise ``ValueError`` unless `nulls` is [`Nulls::Nan`], which copies.
/// Note that pandas exports a float Series' NaN as Arrow nulls, so pass
/// ``series.to_numpy()`` for numpy-backed columns.
///
/// One copy happens before this function sees the data: arrow-rs's C
/// Data Interface import realigns a buffer whose address is not a
/// multiple of the element size. pyarrow and pandas allocate 64-byte
/// aligned buffers (slices keep their buffer and add an offset), so only
/// foreign buffers at odd addresses are affected; zero-copy tests detect
/// it, because the recorded address then differs from the exporter's.
pub(crate) fn numeric_column<'py, T: ArrowNumeric>(
    obj: &Bound<'py, PyAny>,
    name: &str,
    nulls: Nulls,
) -> PyResult<NumericColumn<'py, T>> {
    if obj.is_instance_of::<PyUntypedArray>() {
        return Ok(NumericColumn::Numpy(array_arg::<T, Ix1>(obj, name)?));
    }
    let Some(chunks) = arrow_chunks(obj, name)? else {
        return Ok(NumericColumn::Numpy(array_arg::<T, Ix1>(obj, name)?));
    };
    let want = T::Arrow::DATA_TYPE;
    if let Some(c) = chunks.iter().find(|c| c.data_type() != &want) {
        return Err(PyValueError::new_err(format!(
            "{name} has Arrow type {}, not {want}",
            c.data_type()
        )));
    }
    match chunks.as_slice() {
        [] => Ok(NumericColumn::Filled(Vec::new())),
        [chunk] => {
            let a = chunk.as_primitive::<T::Arrow>();
            if a.null_count() == 0 {
                return Ok(NumericColumn::Arrow(a.values().clone()));
            }
            // Bound the size before the filled copy is allocated.
            limit(&format!("the length of {name}"), a.len(), MAX_ROWS)?;
            match (nulls, T::NAN) {
                (Nulls::Nan, Some(nan)) => Ok(NumericColumn::Filled(
                    a.iter().map(|v| v.unwrap_or(nan)).collect(),
                )),
                _ => Err(PyValueError::new_err(format!(
                    "{name} has {} null(s); fill them first",
                    a.null_count()
                ))),
            }
        }
        many => Err(PyValueError::new_err(format!(
            "{name} has {} Arrow chunks; combine them first (e.g. \
             ChunkedArray.combine_chunks())",
            many.len()
        ))),
    }
}

/// A text column read from Arrow without copying any string: the chunks
/// of a ``string``, ``large_string`` or ``string_view`` array or stream
/// (pandas ``str`` Series export ``large_string``). Iterating gives
/// ``&str`` slices into the Arrow buffers; several chunks are iterated in
/// order.
pub(crate) struct ArrowStrings {
    chunks: Vec<ArrayRef>,
}

impl ArrowStrings {
    /// The text column `obj` (an Arrow array or stream of strings),
    /// ``ValueError`` for anything else, e.g. a numpy array (convert with
    /// ``pyarrow.array(x)``, which copies) or dictionary-encoded strings.
    pub(crate) fn extract(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let Some(chunks) = arrow_chunks(obj, name)? else {
            return Err(PyValueError::new_err(format!(
                "{name}: must be an Arrow string array or a pandas str Series; \
                 convert it with pyarrow.array({name})"
            )));
        };
        if let Some(c) = chunks.iter().find(|c| {
            !matches!(
                c.data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            )
        }) {
            return Err(PyValueError::new_err(format!(
                "{name} has Arrow type {}, not a string type",
                c.data_type()
            )));
        }
        Ok(Self { chunks })
    }

    /// Number of values.
    pub(crate) fn len(&self) -> usize {
        self.chunks.iter().map(|c| c.len()).sum()
    }

    /// Number of chunks.
    pub(crate) fn n_chunks(&self) -> usize {
        self.chunks.len()
    }

    /// Number of nulls.
    pub(crate) fn null_count(&self) -> usize {
        self.chunks.iter().map(|c| c.null_count()).sum()
    }

    /// The values in order (``None`` for nulls), borrowed from the buffers.
    pub(crate) fn iter(&self) -> impl Iterator<Item = Option<&str>> + '_ {
        self.chunks
            .iter()
            .flat_map(|c| -> Box<dyn Iterator<Item = Option<&str>> + '_> {
                match c.data_type() {
                    DataType::Utf8 => Box::new(c.as_string::<i32>().iter()),
                    DataType::LargeUtf8 => Box::new(c.as_string::<i64>().iter()),
                    _ => Box::new(c.as_string_view().iter()),
                }
            })
    }

    /// Addresses of the buffers as Rust reads them, per chunk: the offsets
    /// (or views) and the character data, for zero-copy tests.
    fn addresses(&self) -> Vec<(String, usize)> {
        let mut out = Vec::new();
        for (k, c) in self.chunks.iter().enumerate() {
            match c.data_type() {
                DataType::Utf8 => {
                    let a = c.as_string::<i32>();
                    out.push((
                        format!("[{k}].offsets"),
                        a.value_offsets().as_ptr() as usize,
                    ));
                    out.push((format!("[{k}].data"), a.value_data().as_ptr() as usize));
                }
                DataType::LargeUtf8 => {
                    let a = c.as_string::<i64>();
                    out.push((
                        format!("[{k}].offsets"),
                        a.value_offsets().as_ptr() as usize,
                    ));
                    out.push((format!("[{k}].data"), a.value_data().as_ptr() as usize));
                }
                _ => {
                    let a = c.as_string_view();
                    out.push((format!("[{k}].views"), a.views().as_ptr() as usize));
                    for (j, b) in a.data_buffers().iter().enumerate() {
                        out.push((format!("[{k}].data{j}"), b.as_ptr() as usize));
                    }
                }
            }
        }
        out
    }
}

/// A text column as a binding takes it (conventions: binding text is
/// pyarrow ``large_string``, and every binding that takes text takes
/// Arrow back): an Arrow array or stream of ``string``, ``large_string``
/// or ``string_view`` (a pyarrow array, a pandas ``str`` Series; read in
/// place, see [`ArrowStrings`]), or any other sequence of ``str`` (a list,
/// a numpy ``U`` array, a tuple, a pandas categorical of ``str``; copied
/// into owned strings). ``None`` in
/// a sequence is a null, as in Arrow.
pub(crate) enum Strings {
    /// Read in place from Arrow buffers.
    Arrow(ArrowStrings),
    /// Copied from a Python sequence.
    Owned(Vec<Option<String>>),
}

impl Strings {
    /// The text column `obj`, nulls kept; ``ValueError`` naming `name` for
    /// anything else (numbers, pyarrow's dictionary-encoded strings, a
    /// single ``str``).
    pub(crate) fn extract(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        if obj.hasattr("__arrow_c_array__")? || obj.hasattr("__arrow_c_stream__")? {
            return match ArrowStrings::extract(obj, name) {
                Ok(column) => Ok(Self::Arrow(column)),
                // (a pandas categorical of str: a sequence of str whose Arrow
                // form is dictionary-encoded)
                Err(e) => obj.extract().map(Self::Owned).map_err(|_| e),
            };
        }
        obj.extract::<Vec<Option<String>>>()
            .map(Self::Owned)
            .map_err(|_| {
                PyValueError::new_err(format!(
                    "{name}: must be an Arrow string array (e.g. pyarrow \
                     large_string, a pandas str Series) or a sequence of str"
                ))
            })
    }

    /// [`Strings::extract`] without nulls: ``ValueError`` if any value is
    /// null (``None``, a pandas missing value).
    pub(crate) fn extract_valid(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let column = Self::extract(obj, name)?;
        let nulls = column.null_count();
        if nulls > 0 {
            return Err(PyValueError::new_err(format!(
                "{name}: must not hold missing values (nulls); {nulls} of {} are",
                column.len()
            )));
        }
        Ok(column)
    }

    /// [`Strings::extract_valid`] as owned strings, for crates that take
    /// `&[String]` (station and phase codes).
    pub(crate) fn extract_owned(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<String>> {
        Ok(match Self::extract_valid(obj, name)? {
            Self::Owned(v) => v.into_iter().flatten().collect(),
            arrow => arrow.iter().flatten().map(str::to_owned).collect(),
        })
    }

    /// Number of values.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Arrow(a) => a.len(),
            Self::Owned(v) => v.len(),
        }
    }

    /// Number of nulls.
    pub(crate) fn null_count(&self) -> usize {
        match self {
            Self::Arrow(a) => a.null_count(),
            Self::Owned(v) => v.iter().filter(|s| s.is_none()).count(),
        }
    }

    /// Number of Arrow chunks (0 for a copied sequence).
    pub(crate) fn n_chunks(&self) -> usize {
        match self {
            Self::Arrow(a) => a.n_chunks(),
            Self::Owned(_) => 0,
        }
    }

    /// The values in order (``None`` for nulls), borrowed.
    pub(crate) fn iter(&self) -> Box<dyn Iterator<Item = Option<&str>> + '_> {
        match self {
            Self::Arrow(a) => Box::new(a.iter()),
            Self::Owned(v) => Box::new(v.iter().map(Option::as_deref)),
        }
    }
}

/// A non-negative count from Python as ``usize``.
pub(crate) fn count(name: &str, v: i64) -> PyResult<usize> {
    usize::try_from(v)
        .map_err(|_| PyValueError::new_err(format!("{name}: must not be negative, got {v}")))
}

/// `size` if it is at most `max` ([`seis_check::check_size`]).
pub(crate) fn limit(name: &str, size: usize, max: usize) -> PyResult<usize> {
    seis_check::check_size(name, size, max).map_err(value_error)
}

/// The common length of arrays given as ``(name, length)``, at most
/// `max`; ``ValueError`` naming the first array of another length.
pub(crate) fn same_len(arrays: &[(&str, usize)], max: usize) -> PyResult<usize> {
    let Some(&(first, n)) = arrays.first() else {
        return Ok(0);
    };
    if let Some((name, len)) = arrays.iter().find(|(_, len)| *len != n) {
        return Err(PyValueError::new_err(format!(
            "{name} has {len} elements but {first} has {n}"
        )));
    }
    limit("the number of rows", n, max)
}

/// An input array as [`rows_checked`] sees it.
pub trait Rows {
    /// The number of rows (the length of the first axis); None for 0-d.
    fn n_rows(&self) -> Option<usize>;
    /// Whether the rows take memory of their own: more than one row and a
    /// first-axis stride that is not 0 (``np.broadcast_to`` gives 0).
    fn stores_rows(&self) -> bool;
}

impl<T, D: Dimension> Rows for ArrayView<'_, T, D> {
    fn n_rows(&self) -> Option<usize> {
        (self.ndim() > 0).then(|| self.len_of(ndarray::Axis(0)))
    }

    fn stores_rows(&self) -> bool {
        self.ndim() > 0 && self.len_of(ndarray::Axis(0)) > 1 && self.strides()[0] != 0
    }
}

/// The common number of rows of `arrays` (given as ``(name, view)``) for
/// an element-wise function, limited to `max` only when no input holds
/// its rows in memory: every input is 0-d, has one row, or is broadcast
/// (a first-axis stride of 0, as ``np.broadcast_to`` makes), so that it
/// can claim any length without memory behind it. An input that stores
/// its rows already bounds the per-row outputs, so the rows are then not
/// limited. 0-d inputs are scalars and take no part in the length check;
/// every other input must have the common length (one row is not
/// broadcast: the caller indexes every input by row). ``ValueError``
/// names the first input of another length, or the limit.
pub fn rows_checked(arrays: &[(&str, &dyn Rows)], max: usize) -> PyResult<usize> {
    let lens: Vec<(&str, usize)> = arrays
        .iter()
        .filter_map(|(name, a)| a.n_rows().map(|n| (*name, n)))
        .collect();
    let n = same_len(&lens, usize::MAX)?;
    if arrays.iter().any(|(_, a)| a.stores_rows()) {
        return Ok(n);
    }
    limit("the number of rows of broadcast inputs", n, max)
}

/// Number of events of `offsets` (the argument `name`) over `n_rows` rows,
/// at most `max_events` ([`seis_check::check_offsets`]).
pub(crate) fn offsets(
    name: &str,
    offsets: ArrayView1<'_, i64>,
    n_rows: usize,
    max_events: usize,
) -> PyResult<usize> {
    seis_check::check_offsets(name, offsets.iter().copied(), n_rows, max_events)
        .map_err(value_error)
}

/// Data addresses of the input arrays as Rust read them, for tests that
/// prove inputs are not copied (the hidden ``_debug_input_addresses``
/// argument). Disabled, it records nothing and costs nothing.
pub(crate) struct Addresses(Option<Vec<(String, usize)>>);

impl Addresses {
    /// A recorder that records when `enabled`.
    pub(crate) fn new(enabled: bool) -> Self {
        Self(enabled.then(Vec::new))
    }

    /// [`view`], recording the view's data address under `name`.
    pub(crate) fn view<'a, T: Element, D: Dimension>(
        &mut self,
        array: &'a PyReadonlyArray<'_, T, D>,
        name: &str,
    ) -> PyResult<ArrayView<'a, T, D>> {
        let v = view(array, name)?;
        self.record(name, v.as_ptr());
        Ok(v)
    }

    /// [`view_opt`], recording the address of a given array.
    pub(crate) fn view_opt<'a, T: Element, D: Dimension>(
        &mut self,
        array: &'a Option<PyReadonlyArray<'_, T, D>>,
        name: &str,
    ) -> PyResult<Option<ArrayView<'a, T, D>>> {
        array.as_ref().map(|a| self.view(a, name)).transpose()
    }

    /// [`numeric_column`], recording the address of the values Rust reads.
    pub(crate) fn numeric<'py, T: ArrowNumeric>(
        &mut self,
        obj: &Bound<'py, PyAny>,
        name: &str,
        nulls: Nulls,
    ) -> PyResult<NumericColumn<'py, T>> {
        let column = numeric_column(obj, name, nulls)?;
        self.record(name, column.view(name)?.as_ptr());
        Ok(column)
    }

    /// [`Strings::extract`], recording each Arrow chunk's buffer addresses
    /// as ``"<name>[<chunk>].offsets"`` and ``"<name>[<chunk>].data"`` (or
    /// ``.views`` and ``.data<j>`` for string views); nothing for a copied
    /// sequence.
    pub(crate) fn strings(&mut self, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Strings> {
        let column = Strings::extract(obj, name)?;
        if let (Some(v), Strings::Arrow(a)) = (&mut self.0, &column) {
            v.extend(
                a.addresses()
                    .into_iter()
                    .map(|(k, a)| (format!("{name}{k}"), a)),
            );
        }
        Ok(column)
    }

    /// Record the address `ptr` under `name` (e.g. of data shared through
    /// an ``Arc``).
    pub(crate) fn record<T>(&mut self, name: &str, ptr: *const T) {
        if let Some(v) = &mut self.0 {
            v.push((name.to_string(), ptr as usize));
        }
    }

    /// Put the recorded addresses into `out` as ``out["_input_addresses"]``
    /// (a dict of name to address); nothing when disabled.
    pub(crate) fn attach(self, out: &Bound<'_, PyDict>) -> PyResult<()> {
        if let Some(v) = self.0 {
            let d = PyDict::new(out.py());
            for (k, a) in v {
                d.set_item(k, a)?;
            }
            out.set_item("_input_addresses", d)?;
        }
        Ok(())
    }
}

/// A text result column, built in Rust without the GIL: the values written
/// once into the buffers of an Arrow ``large_string`` array, which
/// [`Columns::put_text`] hands to pyarrow without a copy (a clone shares
/// them). Every value is kept exactly (trailing NULs too). Only
/// [`Unlocked`] builds one.
#[derive(Clone)]
pub(crate) struct Text(LargeStringArray);

impl Text {
    /// The values in order.
    fn new<S: AsRef<str>>(values: impl IntoIterator<Item = S>) -> Self {
        Self(LargeStringArray::from_iter_values(values))
    }
}

/// Proof that the GIL is released: [`detach_serial`] and [`detach_with`]
/// lend one to their work, and nothing else makes one. It is the only way
/// to build a [`Text`], and its borrow cannot leave that work, so no text
/// column is built with the GIL held (unless the work takes the GIL back
/// with ``Python::attach``, which work in a release never does). Build a
/// call's text columns in the one release of the GIL that does its work
/// (the parse, the search), and put them once the GIL is back.
pub(crate) struct Unlocked(());

impl Unlocked {
    /// The values in order. Owned values (a ``Vec<String>``) are freed
    /// here too, without the GIL.
    pub(crate) fn text<S: AsRef<str>>(&self, values: impl IntoIterator<Item = S>) -> Text {
        Text::new(values)
    }

    /// One column per field of `rows`, each read by its ``fn(&R) -> &str``.
    pub(crate) fn fields<R, const N: usize>(
        &self,
        rows: &[R],
        fields: [fn(&R) -> &str; N],
    ) -> [Text; N] {
        fields.map(|f| Text::new(rows.iter().map(f)))
    }

    /// One column per vector of strings, each moved out (an empty one is
    /// left) and freed here, without the GIL.
    pub(crate) fn take<const N: usize>(&self, columns: [&mut Vec<String>; N]) -> [Text; N] {
        columns.map(|v| Text::new(std::mem::take(v)))
    }
}

/// A result column built without the GIL, for [`Built`].
pub(crate) enum Column {
    F64(Vec<f64>),
    I64(Vec<i64>),
    Bool(Vec<bool>),
    F64x2(Array2<f64>),
    Text(Text),
}

macro_rules! column_from {
    ($($t:ty => $v:ident),* $(,)?) => {$(
        impl From<$t> for Column {
            fn from(v: $t) -> Self {
                Self::$v(v)
            }
        }
    )*};
}
column_from!(Vec<f64> => F64, Vec<i64> => I64, Vec<bool> => Bool, Array2<f64> => F64x2, Text => Text);

/// Result columns in order, built in a call's one release of the GIL from
/// records that are freed there too, and put by [`Columns::put_built`] once
/// the GIL is back: nothing is built or freed with the GIL held.
#[derive(Default)]
pub(crate) struct Built(Vec<(String, Column)>);

impl Built {
    /// Add the column `name`.
    pub(crate) fn add(&mut self, name: impl Into<String>, column: impl Into<Column>) -> &mut Self {
        self.0.push((name.into(), column.into()));
        self
    }
}

/// A dict of result columns. Owned vectors and arrays are moved into numpy
/// without a copy; text becomes pyarrow ``large_string`` arrays (never
/// ``bytes``), built without the GIL ([`Text`]).
pub(crate) struct Columns<'py>(Bound<'py, PyDict>);

impl<'py> Columns<'py> {
    /// An empty dict.
    pub(crate) fn new(py: Python<'py>) -> Self {
        Self(PyDict::new(py))
    }

    /// Move `v` into a numpy array named `name`.
    pub(crate) fn put<T: Element>(&self, name: &str, v: Vec<T>) -> PyResult<&Self> {
        self.0.set_item(name, v.into_pyarray(self.0.py()))?;
        Ok(self)
    }

    /// Move the n-dimensional `a` into a numpy array named `name`.
    pub(crate) fn put_array<T: Element, D: Dimension>(
        &self,
        name: &str,
        a: NdArray<T, D>,
    ) -> PyResult<&Self> {
        self.0.set_item(name, a.into_pyarray(self.0.py()))?;
        Ok(self)
    }

    /// The text column `text` as a pyarrow ``large_string`` array named
    /// `name`. Only the import holds the GIL: pyarrow takes the Arrow
    /// buffers through the C data interface without a copy, and pandas 3
    /// wraps them as dtype ``str`` without a copy too
    /// (``pd.array(a, dtype="str")``, which stores ``large_string``).
    pub(crate) fn put_text(&self, name: &str, text: Text) -> PyResult<&Self> {
        let py = self.0.py();
        // The C data interface by hand (pyo3-arrow's array class would link
        // its whole compute surface, several MB, for this one export).
        let schema = FFI_ArrowSchema::try_from(&DataType::LargeUtf8).map_err(value_error)?;
        let data = FFI_ArrowArray::new(&text.0.to_data());
        let schema = PyCapsule::new_with_value(py, schema, c"arrow_schema")?;
        let data = PyCapsule::new_with_value(py, data, c"arrow_array")?;
        let out = py
            .import("pyarrow")?
            .getattr("Array")?
            .call_method1("_import_from_c_capsule", (schema, data))?;
        self.0.set_item(name, out)?;
        Ok(self)
    }

    /// Put the columns of `built`, in order, each moved without a copy.
    pub(crate) fn put_built(&self, built: Built) -> PyResult<&Self> {
        for (name, column) in built.0 {
            match column {
                Column::F64(v) => self.put(&name, v)?,
                Column::I64(v) => self.put(&name, v)?,
                Column::Bool(v) => self.put(&name, v)?,
                Column::F64x2(a) => self.put_array(&name, a)?,
                Column::Text(t) => self.put_text(&name, t)?,
            };
        }
        Ok(self)
    }

    /// The strings `v` as a pyarrow ``large_string`` array named `name`,
    /// built in a release of the GIL of its own ([`detach_serial`]), then
    /// [`Columns::put_text`]. For values that already sit in a slice where
    /// the call has no other work to release the GIL for; otherwise build
    /// the [`Text`] in that release.
    pub(crate) fn put_str<S: AsRef<str> + Sync>(&self, name: &str, v: &[S]) -> PyResult<&Self> {
        self.put_text(name, detach_serial(self.py(), |u| u.text(v)))
    }

    /// The Python token the dict belongs to.
    pub(crate) fn py(&self) -> Python<'py> {
        self.0.py()
    }

    /// Put any other value (a number, a nested dict) named `name`.
    pub(crate) fn put_value<V: IntoPyObject<'py>>(&self, name: &str, v: V) -> PyResult<&Self> {
        self.0.set_item(name, v)?;
        Ok(self)
    }

    /// The dict.
    pub(crate) fn into_dict(self) -> Bound<'py, PyDict> {
        self.0
    }
}

/// Fields of a result struct as a new [`Columns`] (or added to one with
/// ``into``), each moved without a copy:
///
/// ```ignore
/// let c = columns!(py, result; status, "x_error" => ex, array covariance, text "remark" = remark);
/// columns!(into c, result.summary; scalar n_events, scalar "rms" => rms_all);
/// ```
///
/// Kinds: none (a ``Vec``, [`Columns::put`]), ``array`` (an n-dimensional
/// ``Array``, [`Columns::put_array`]), ``scalar`` (a plain value,
/// [`Columns::put_value`]), and ``text "name" = column``, a [`Text`]
/// already built (in the call's release of the GIL, [`Unlocked`]), put in
/// its place among the fields ([`Columns::put_text`]). A bare field is
/// named as itself; ``"name" => field`` renames it. Errors propagate with
/// ``?``.
macro_rules! columns {
    (@put $c:ident, $s:expr; $(,)?) => {};
    (@put $c:ident, $s:expr; array $name:literal => $f:ident $(, $($rest:tt)*)?) => {
        $c.put_array($name, $s.$f)?;
        $crate::common::columns!(@put $c, $s; $($($rest)*)?);
    };
    (@put $c:ident, $s:expr; array $f:ident $(, $($rest:tt)*)?) => {
        $c.put_array(stringify!($f), $s.$f)?;
        $crate::common::columns!(@put $c, $s; $($($rest)*)?);
    };
    (@put $c:ident, $s:expr; text $name:literal = $t:expr $(, $($rest:tt)*)?) => {
        $c.put_text($name, $t)?;
        $crate::common::columns!(@put $c, $s; $($($rest)*)?);
    };
    (@put $c:ident, $s:expr; scalar $name:literal => $f:ident $(, $($rest:tt)*)?) => {
        $c.put_value($name, $s.$f)?;
        $crate::common::columns!(@put $c, $s; $($($rest)*)?);
    };
    (@put $c:ident, $s:expr; scalar $f:ident $(, $($rest:tt)*)?) => {
        $c.put_value(stringify!($f), $s.$f)?;
        $crate::common::columns!(@put $c, $s; $($($rest)*)?);
    };
    (@put $c:ident, $s:expr; $name:literal => $f:ident $(, $($rest:tt)*)?) => {
        $c.put($name, $s.$f)?;
        $crate::common::columns!(@put $c, $s; $($($rest)*)?);
    };
    (@put $c:ident, $s:expr; $f:ident $(, $($rest:tt)*)?) => {
        $c.put(stringify!($f), $s.$f)?;
        $crate::common::columns!(@put $c, $s; $($($rest)*)?);
    };
    (into $c:expr, $src:expr; $($rest:tt)*) => {{
        let columns = &$c;
        $crate::common::columns!(@put columns, $src; $($rest)*);
    }};
    ($py:expr, $src:expr; $($rest:tt)*) => {{
        let columns = $crate::common::Columns::new($py);
        $crate::common::columns!(@put columns, $src; $($rest)*);
        columns
    }};
}
pub(crate) use columns;

/// Add the ``#[pyfunction]``s to the module `m`:
/// ``functions!(m; locate, check_params)``.
macro_rules! functions {
    ($m:expr; $($f:ident),* $(,)?) => {
        $( $m.add_function(pyo3::wrap_pyfunction!($f, $m)?)?; )*
    };
}
pub(crate) use functions;

/// `f` of each row of arrays of one length, in parallel.
fn by_row<const N: usize, T: Send>(
    py: Python<'_>,
    inputs: [(&str, &PyReadonlyArray1<'_, f64>); N],
    f: impl Fn([f64; N]) -> T + Send + Sync,
) -> PyResult<Vec<T>> {
    let views = inputs
        .iter()
        .map(|(name, array)| view(*array, name))
        .collect::<PyResult<Vec<_>>>()?;
    let lens: [(&str, usize); N] = std::array::from_fn(|k| (inputs[k].0, views[k].len()));
    let n = same_len(&lens, MAX_ROWS)?;
    detach(py, || {
        (0..n)
            .into_par_iter()
            .map(|i| f(std::array::from_fn(|k| views[k][i])))
            .collect()
    })
}

/// Strike, dip and rake of the auxiliary planes of mechanisms.
#[pyfunction]
fn auxiliary_plane<'py>(
    py: Python<'py>,
    strike: PyReadonlyArray1<'py, f64>,
    dip: PyReadonlyArray1<'py, f64>,
    rake: PyReadonlyArray1<'py, f64>,
) -> PyResult<[Bound<'py, PyArray1<f64>>; 3]> {
    let inputs = [("strike", &strike), ("dip", &dip), ("rake", &rake)];
    let planes = by_row(py, inputs, |[s, d, r]| geom::auxiliary_plane(s, d, r))?;
    let column =
        |f: fn(&(f64, f64, f64)) -> f64| planes.iter().map(f).collect::<Vec<_>>().into_pyarray(py);
    Ok([column(|p| p.0), column(|p| p.1), column(|p| p.2)])
}

/// The T, P and N axes of mechanisms (``seis_core::geom::principal_axes``):
/// an (n, 6) array of T azimuth, T plunge, P azimuth, P plunge, N azimuth
/// and N plunge (degrees), moved into numpy without copying.
#[pyfunction]
fn principal_axes<'py>(
    py: Python<'py>,
    strike: PyReadonlyArray1<'py, f64>,
    dip: PyReadonlyArray1<'py, f64>,
    rake: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let inputs = [("strike", &strike), ("dip", &dip), ("rake", &rake)];
    let axes = by_row(py, inputs, |[s, d, r]| {
        let [t, p, b] = geom::principal_axes(s, d, r);
        [t.0, t.1, p.0, p.1, b.0, b.1]
    })?;
    Ok(Array2::from(axes).into_pyarray(py))
}

/// The moment tensors of double couples of seismic moment ``m0`` (N·m;
/// ``seis_core::tensor::tensor_from_plane``): an (n, 6) array of ``Mrr``,
/// ``Mtt``, ``Mpp``, ``Mrt``, ``Mrp`` and ``Mtp`` (N·m).
#[pyfunction]
fn double_couples<'py>(
    py: Python<'py>,
    strike: PyReadonlyArray1<'py, f64>,
    dip: PyReadonlyArray1<'py, f64>,
    rake: PyReadonlyArray1<'py, f64>,
    m0: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let inputs = [
        ("strike", &strike),
        ("dip", &dip),
        ("rake", &rake),
        ("m0", &m0),
    ];
    let tensors = by_row(py, inputs, |[s, d, r, m]| tensor_from_plane(s, d, r, m))?;
    Ok(Array2::from(tensors).into_pyarray(py))
}

/// Kagan angles (degrees) between mechanisms 1 and 2, row by row
/// (``seis_core::geom::kagan_angle``): six arrays of one length (strike,
/// dip and rake of each), NaN where an angle is not finite.
#[pyfunction]
fn kagan_angle<'py>(
    py: Python<'py>,
    strike_1: PyReadonlyArray1<'py, f64>,
    dip_1: PyReadonlyArray1<'py, f64>,
    rake_1: PyReadonlyArray1<'py, f64>,
    strike_2: PyReadonlyArray1<'py, f64>,
    dip_2: PyReadonlyArray1<'py, f64>,
    rake_2: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let inputs = [
        ("strike_1", &strike_1),
        ("dip_1", &dip_1),
        ("rake_1", &rake_1),
        ("strike_2", &strike_2),
        ("dip_2", &dip_2),
        ("rake_2", &rake_2),
    ];
    let angles = by_row(py, inputs, |[s1, d1, r1, s2, d2, r2]| {
        geom::kagan_angle((s1, d1, r1), (s2, d2, r2))
    })?;
    Ok(angles.into_pyarray(py))
}

/// Distances (m), azimuths and back azimuths (degrees) on the WGS84
/// ellipsoid between points 1 and 2 (latitude and longitude in degrees;
/// ``seis_core::geo::wgs84_inverse``, Karney's algorithm) as
/// ``obspy.geodetics.gps2dist_azimuth`` gives them; NaN where a coordinate
/// is not finite or a latitude is outside [-90, 90]. The four arrays have
/// one length (broadcast ones, with a zero stride, are read in place and
/// limited to ``MAX_ROWS`` rows).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn wgs84_inverse<'py>(
    py: Python<'py>,
    lat1: PyReadonlyArray1<'py, f64>,
    lon1: PyReadonlyArray1<'py, f64>,
    lat2: PyReadonlyArray1<'py, f64>,
    lon2: PyReadonlyArray1<'py, f64>,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let (a, b) = (view(&lat1, "lat1")?, view(&lon1, "lon1")?);
    let (c, d) = (view(&lat2, "lat2")?, view(&lon2, "lon2")?);
    let n = rows_checked(
        &[("lat1", &a), ("lon1", &b), ("lat2", &c), ("lon2", &d)],
        MAX_ROWS,
    )?;
    let (s, (az, back)): (Vec<f64>, (Vec<f64>, Vec<f64>)) = detach(py, || {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let (s, az, back) = geo::wgs84_inverse(a[i], b[i], c[i], d[i]);
                (s, (az, back))
            })
            .unzip()
    })?;
    Ok((
        s.into_pyarray(py),
        az.into_pyarray(py),
        back.into_pyarray(py),
    ))
}

/// Data address of the first element of a borrowed float64, int64 or bool
/// array of any dimension, after the alignment and stride checks of every
/// binding, for tests that check inputs are not copied.
#[pyfunction]
fn _data_address(array: &Bound<'_, PyAny>) -> PyResult<usize> {
    fn address<T: Element>(a: &PyReadonlyArrayDyn<'_, T>) -> PyResult<usize> {
        Ok(view(a, "array")?.as_ptr() as usize)
    }
    if let Ok(a) = array.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        return address(&a);
    }
    if let Ok(a) = array.extract::<PyReadonlyArrayDyn<'_, i64>>() {
        return address(&a);
    }
    if let Ok(a) = array.extract::<PyReadonlyArrayDyn<'_, bool>>() {
        return address(&a);
    }
    Err(PyValueError::new_err(
        "array: must be a numpy array of float64, int64 or bool",
    ))
}

/// Private test windows (``seis._seis.common._testing``) onto the
/// helpers above and onto ``seis_core::time``, which the programs call
/// from Rust; Python code uses ``seis.core.times``.
mod testing {
    use super::*;

    /// Private test window onto ``seis_core::time`` (the programs call it from
    /// Rust; Python callers use ``seis.core.times``).
    ///
    /// Civil date and time of epoch times (``time`` in seconds since
    /// 1970-01-01, UTC, proleptic Gregorian, no leap seconds).
    ///
    /// Returns a dict of int64 ``year``, ``month``, ``day``, ``hour``,
    /// ``minute`` and float64 ``second`` columns. ``round_seconds=d`` rounds
    /// the seconds to ``d`` decimals and carries a 60 into the minute (HypoDD's
    /// output rule); ``round_epoch=d`` rounds the time itself first (GrowClust's
    /// output rule); give at most one, 0 to 9. Times beyond +-1e15 s are
    /// clamped; NaN gives 1970-01-01 00:00 and a NaN second. ``time`` is a
    /// float64 numpy array or Arrow array (one chunk); Arrow nulls are read as
    /// NaN (a copy).
    #[pyfunction]
    #[pyo3(signature = (time, *, round_seconds=None, round_epoch=None, _debug_input_addresses=false))]
    fn _civil_times<'py>(
        py: Python<'py>,
        time: &Bound<'py, PyAny>,
        round_seconds: Option<u32>,
        round_epoch: Option<u32>,
        _debug_input_addresses: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let rule: fn(f64, u32) -> time::CivilTime = match (round_seconds, round_epoch) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "give round_seconds or round_epoch, not both",
                ));
            }
            (Some(d), None) | (None, Some(d)) if d > 9 => {
                return Err(PyValueError::new_err(format!(
                    "decimals: must be 0 to 9, got {d}"
                )));
            }
            (Some(_), None) => time::CivilTime::from_epoch_round_seconds,
            (None, Some(_)) => time::CivilTime::from_epoch_round_epoch,
            (None, None) => |t, _| time::CivilTime::from_epoch(t),
        };
        let decimals = round_seconds.or(round_epoch).unwrap_or(0);
        let mut addresses = Addresses::new(_debug_input_addresses);
        let time = addresses.numeric::<f64>(time, "time", Nulls::Nan)?;
        let t = time.view("time")?;
        limit("the number of times", t.len(), MAX_ROWS)?;
        let c: Vec<time::CivilTime> = detach(py, || {
            t.as_slice().map_or_else(
                || t.iter().map(|&x| rule(x, decimals)).collect(),
                |s| s.par_iter().map(|&x| rule(x, decimals)).collect(),
            )
        })?;
        let out = Columns::new(py);
        out.put("year", c.iter().map(|c| c.year).collect())?
            .put("month", c.iter().map(|c| c.month).collect())?
            .put("day", c.iter().map(|c| c.day).collect())?
            .put("hour", c.iter().map(|c| c.hour).collect())?
            .put("minute", c.iter().map(|c| c.minute).collect())?
            .put("second", c.iter().map(|c| c.second).collect())?;
        let out = out.into_dict();
        addresses.attach(&out)?;
        Ok(out)
    }

    /// Private test window onto ``seis_core::time::epoch_seconds`` (not
    /// ``seis.core.times.epoch_seconds``, which converts datetimes).
    ///
    /// Epoch seconds of civil times (int64 ``year``, ``month``, ``day``,
    /// ``hour``, ``minute`` and float64 ``second`` arrays of one length).
    /// Out-of-range fields carry over (month 13, minute 60, second 61.5, ...).
    #[pyfunction]
    fn _epoch_seconds<'py>(
        py: Python<'py>,
        year: PyReadonlyArray1<'py, i64>,
        month: PyReadonlyArray1<'py, i64>,
        day: PyReadonlyArray1<'py, i64>,
        hour: PyReadonlyArray1<'py, i64>,
        minute: PyReadonlyArray1<'py, i64>,
        second: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (y, mo, d) = (
            view(&year, "year")?,
            view(&month, "month")?,
            view(&day, "day")?,
        );
        let (h, mi, s) = (
            view(&hour, "hour")?,
            view(&minute, "minute")?,
            view(&second, "second")?,
        );
        let n = same_len(
            &[
                ("year", y.len()),
                ("month", mo.len()),
                ("day", d.len()),
                ("hour", h.len()),
                ("minute", mi.len()),
                ("second", s.len()),
            ],
            MAX_ROWS,
        )?;
        let out: Vec<f64> = detach(py, || {
            (0..n)
                .into_par_iter()
                .map(|i| time::epoch_seconds(y[i], mo[i], d[i], h[i], mi[i], s[i]))
                .collect()
        })?;
        Ok(out.into_pyarray(py))
    }

    /// Private test window onto [`offsets`].
    ///
    /// Number of events of ``offsets`` (int64 numpy or Arrow array without
    /// nulls, the rows of event ``i`` being
    /// ``offsets[i]:offsets[i + 1]``) over ``n_rows`` rows, checked as every
    /// binding checks offsets: ``ValueError`` unless they start at 0, never
    /// decrease, end at ``n_rows`` and describe at most ``max_events`` events.
    #[pyfunction]
    fn _check_offsets(offsets: &Bound<'_, PyAny>, n_rows: i64, max_events: i64) -> PyResult<usize> {
        let o = numeric_column::<i64>(offsets, "offsets", Nulls::Reject)?;
        let (n_rows, max_events) = (count("n_rows", n_rows)?, count("max_events", max_events)?);
        self::offsets("offsets", o.view("offsets")?, n_rows, max_events)
    }

    /// Integer codes of a text column ([`Strings`]: an Arrow string array or
    /// stream, e.g. a pandas ``str`` Series, or a sequence of str):
    /// ``codes`` (int64, -1 for nulls) numbering the distinct values in
    /// order of first appearance, and ``uniques`` (pyarrow
    /// ``large_string``). Arrow strings are read in place, without a
    /// per-string copy. ``valid`` refuses nulls
    /// ([`Strings::extract_valid`]). A test window onto [`Strings`].
    #[pyfunction]
    #[pyo3(signature = (values, *, valid=false, _debug_input_addresses=false))]
    fn _factorize_strings<'py>(
        py: Python<'py>,
        values: &Bound<'py, PyAny>,
        valid: bool,
        _debug_input_addresses: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut addresses = Addresses::new(_debug_input_addresses);
        let column = if valid {
            Strings::extract_valid(values, "values")?
        } else {
            addresses.strings(values, "values")?
        };
        limit("the number of values", column.len(), MAX_ROWS)?;
        let (codes, uniques) = detach_serial(py, |u| {
            let mut seen: HashMap<&str, i64> = HashMap::new();
            let mut uniques: Vec<&str> = Vec::new();
            let codes: Vec<i64> = column
                .iter()
                .map(|v| match v {
                    None => -1,
                    Some(s) => *seen.entry(s).or_insert_with(|| {
                        uniques.push(s);
                        uniques.len() as i64 - 1
                    }),
                })
                .collect();
            (codes, u.text(uniques))
        });
        let out = Columns::new(py);
        out.put("codes", codes)?.put_text("uniques", uniques)?;
        let out = out.into_dict();
        out.set_item("n_chunks", column.n_chunks())?;
        out.set_item("null_count", column.null_count())?;
        addresses.attach(&out)?;
        Ok(out)
    }

    /// The number of releases of the GIL so far by the helpers that lend
    /// [`Unlocked`] (see [`RELEASES`]): a test window onto the releases of
    /// a call.
    #[pyfunction]
    fn _releases() -> u64 {
        RELEASES.load(Ordering::Relaxed)
    }

    /// The strings ``values`` (a list of str, copied with the GIL held) as
    /// ``{"text": large_string array}``, built by `how`: ``"text"``,
    /// ``"fields"`` or ``"take"`` ([`Unlocked`]'s builders, in
    /// [`detach_serial`]), ``"pool"`` ([`Unlocked::text`] in
    /// [`detach_with`]), ``"put_str"`` ([`Columns::put_str`]), or
    /// ``"held"``, with the GIL held (as nothing else can: the control of
    /// the tests). Put by [`columns!`] (``"put_str"`` puts itself): a test
    /// window onto building text columns without the GIL.
    #[pyfunction]
    #[pyo3(signature = (values, *, how="text"))]
    fn _text_column<'py>(
        py: Python<'py>,
        mut values: Vec<String>,
        how: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let text = match how {
            "text" => detach_serial(py, |u| u.text(values)),
            "fields" => detach_serial(py, |u| {
                let [t] = u.fields(&values, [String::as_str]);
                t
            }),
            "take" => detach_serial(py, |u| {
                let [t] = u.take([&mut values]);
                t
            }),
            "pool" => detach_with(py, |u| u.text(values))?,
            "put_str" => {
                let out = Columns::new(py);
                out.put_str("text", &values)?;
                return Ok(out.into_dict());
            }
            "held" => Text::new(values),
            _ => return Err(value_error(format!("unknown how {how:?}"))),
        };
        Ok(columns!(py, (); text "text" = text).into_dict())
    }

    /// Test hook for the shared helpers: reads a float64 array of any
    /// dimension through [`view`] and returns its data address, and builds
    /// result columns with [`Columns`] (a float
    /// vector, a 2D array and a text column).
    #[pyfunction]
    fn _helpers_selftest<'py>(
        py: Python<'py>,
        array: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ndim = array
            .cast::<PyUntypedArray>()
            .map_err(|_| PyValueError::new_err("array: must be a numpy array"))?
            .ndim();
        let address = if ndim == 1 {
            view(&array_arg::<f64, Ix1>(array, "array")?, "array")?.as_ptr()
        } else {
            view(&array.extract::<PyReadonlyArrayDyn<'_, f64>>()?, "array")?.as_ptr()
        } as usize;
        let none: Option<PyReadonlyArray1<'_, f64>> = None;
        assert!(view_opt(&none, "none")?.is_none());
        let mut a = Addresses::new(true);
        assert!(a.view_opt(&none, "none")?.is_none());
        let [text, empty] = detach_serial(py, |u| [u.text(["A", "BC"]), u.text([""; 0])]);
        let out = Columns::new(py);
        out.put("address", vec![address as u64])?
            .put("values", vec![1.0f64, 2.0])?
            .put_array("matrix", Array2::<f64>::eye(2))?
            .put_text("text", text)?
            .put_text("empty", empty)?;
        let out = out.into_dict();
        a.attach(&out)?;
        Ok(out)
    }

    /// Private test window onto [`rows_checked`]: the rows of float64
    /// arrays of any dimension, limited to `max` as it limits them.
    #[pyfunction]
    fn _rows_checked(arrays: Vec<PyReadonlyArrayDyn<'_, f64>>, max: usize) -> PyResult<usize> {
        let views = arrays
            .iter()
            .map(|a| view(a, "array"))
            .collect::<PyResult<Vec<_>>>()?;
        let names: Vec<String> = (0..views.len()).map(|i| format!("a{i}")).collect();
        let inputs: Vec<(&str, &dyn Rows)> = names
            .iter()
            .zip(&views)
            .map(|(name, v)| (name.as_str(), v as &dyn Rows))
            .collect();
        rows_checked(&inputs, max)
    }

    /// Number of threads in seis's rayon pool, building it if needed.
    #[pyfunction]
    fn _pool_threads() -> PyResult<usize> {
        Ok(super::pool()?.current_num_threads())
    }

    /// The threads of a new pool of ``wanted`` (kept for the process's life),
    /// built as seis's pool is but without the address-space cap: for the
    /// tests of its halving when threads cannot start.
    #[pyfunction]
    fn _build_pool(wanted: usize) -> PyResult<usize> {
        let pool = super::build_pool(wanted).map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        Ok(Box::leak(Box::new(pool)).current_num_threads())
    }

    /// The address space left under ``RLIMIT_AS`` read from the given
    /// texts of ``/proc/self/limits`` and ``/proc/self/status`` (None without
    /// a limit), and the threads a pool of ``wanted`` would get now.
    #[pyfunction]
    fn _address_space(limits: &str, status: &str, wanted: usize) -> (Option<u64>, Option<usize>) {
        (
            super::address_space_left_of(limits, status),
            super::affordable_threads(wanted).ok(),
        )
    }

    /// The sum of ``0..n`` computed on rayon's global pool (``py.detach``,
    /// not [`detach`]): what a binding must not do, for the tests of
    /// ``seis.test.assert_runs_on_seis_pool``.
    #[pyfunction]
    fn _sum_on_global_pool(py: Python<'_>, n: u64) -> u64 {
        py.detach(|| (0..n).into_par_iter().sum())
    }

    pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(_address_space, m)?)?;
        m.add_function(wrap_pyfunction!(_build_pool, m)?)?;
        m.add_function(wrap_pyfunction!(_civil_times, m)?)?;
        m.add_function(wrap_pyfunction!(_epoch_seconds, m)?)?;
        m.add_function(wrap_pyfunction!(_check_offsets, m)?)?;
        m.add_function(wrap_pyfunction!(_factorize_strings, m)?)?;
        m.add_function(wrap_pyfunction!(_helpers_selftest, m)?)?;
        m.add_function(wrap_pyfunction!(_pool_threads, m)?)?;
        m.add_function(wrap_pyfunction!(_rows_checked, m)?)?;
        m.add_function(wrap_pyfunction!(_sum_on_global_pool, m)?)?;
        m.add_function(wrap_pyfunction!(_text_column, m)?)?;
        m.add_function(wrap_pyfunction!(_releases, m)?)?;
        Ok(())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(auxiliary_plane, m)?)?;
    m.add_function(wrap_pyfunction!(principal_axes, m)?)?;
    m.add_function(wrap_pyfunction!(double_couples, m)?)?;
    m.add_function(wrap_pyfunction!(kagan_angle, m)?)?;
    m.add_function(wrap_pyfunction!(wgs84_inverse, m)?)?;
    m.add_function(wrap_pyfunction!(_data_address, m)?)?;
    m.add("MAX_ROWS", MAX_ROWS)?;
    proj::register(m)?;
    grid::register(m)?;
    text::register(m)?;
    let py = m.py();
    let tests = PyModule::new(py, "_testing")?;
    testing::register(&tests)?;
    m.add_submodule(&tests)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("seis._seis.common._testing", &tests)?;
    Ok(())
}
