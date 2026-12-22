//! Values between Python and dasrust: arrays in place both ways, times,
//! attrs, and the queries of a select.

use std::any::Any;
use std::ffi::{c_int, c_void};
use std::sync::Arc;

use dasrust::{
    Attrs, Complex, Coord, DType, Data, Element, End, Error, Kind, LabelKind, Labels, Num, Patch,
    Query, Range, Region, Samples, Value,
};
use numpy::datetime::{Datetime, Timedelta, units::Nanoseconds};
use numpy::npyffi::{NpyTypes, PY_ARRAY_API, get_type_object};
use numpy::{
    PyArray1, PyArrayDescr, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{
    PyFileNotFoundError, PyIndexError, PyNotImplementedError, PyOSError, PyOverflowError,
    PyTypeError,
};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyDict, PyFloat, PyFrozenSet, PyInt, PyList, PyMappingProxy, PySet, PySlice, PyString,
    PyTuple,
};

use seis_xml::date::parse_iso;

use super::engine;
use crate::common::{Columns, detach_serial, value_error};

pyo3::import_exception!(seis.exceptions, FormatError);

/// `$body` for the numpy dtype of a patch's data, as the type `$t`; `$e`
/// for data of another.
macro_rules! typed {
    ($dtype:expr, $t:ident => $body:expr, else $e:expr) => {{
        let dtype: &DType = $dtype;
        typed!(@ dtype, $t, $body, $e;
            f64, f32, i64, i32, i16, i8, u64, u32, u16, u8, Complex<f64>, Complex<f32>)
    }};
    (@ $d:ident, $t:ident, $body:expr, $e:expr; $($x:ty),*) => {
        $( if *$d == <$x as Element>::dtype() { type $t = $x; $body } else )* { $e }
    };
}

/// An exception of the class of `why`, with another text made of its own; or
/// `why` with that text as a note, where the class is not made of one text, as
/// numpy's `MemoryError`.
pub(super) fn retold(why: PyErr, text: impl FnOnce(String) -> String) -> PyErr {
    Python::attach(|py| {
        let value = why.value(py);
        let text = text(value.to_string());
        if let Ok(told) = why.get_type(py).call1((&text,)) {
            return PyErr::from_value(told);
        }
        match value.call_method1("add_note", (text,)) {
            Ok(_) => why,
            Err(e) => e,
        }
    })
}

/// A dasrust refusal as Python raises it, with the step that met it where it
/// waited.
pub(super) fn raised(error: Error) -> PyErr {
    if let Error::Step { step, why, .. } = error {
        return retold(raised(*why), |why| format!("{step}: {why}"));
    }
    match &error {
        Error::Io(e) if e.kind() == std::io::ErrorKind::NotFound => {
            PyFileNotFoundError::new_err(e.to_string())
        }
        Error::Io(e) => PyOSError::new_err(e.to_string()),
        Error::Unsupported { .. } | Error::Declined { .. } | Error::Undecided { .. } => {
            unknown(error)
        }
        Error::NeedsDascore { .. } | Error::Unmerged { .. } => {
            PyNotImplementedError::new_err(error.to_string())
        }
        Error::Select { kind, message, .. } => refused(*kind, message),
        Error::Core(e) => engine::carried(e).unwrap_or_else(|| refused(e.kind(), &e.message())),
        _ => refused(Kind::Value, &error.to_string()),
    }
}

/// Attrs by name.
pub(super) fn attrs_in(attrs: &Bound<'_, PyDict>) -> PyResult<Attrs> {
    let mut held = Attrs::new();
    for (name, value) in attrs {
        let name: String = name.extract()?;
        held.insert(&name, value_in(&name, &value)?);
    }
    Ok(held)
}

/// What dasrust's readers refuse of a file.
pub(super) fn unknown(error: impl std::fmt::Display) -> PyErr {
    FormatError::new_err(format!(
        "{error} ObsPy may read it: seis.spool(obspy.read(path)); or DASCore: \
         seis.spool(dascore.spool(path))"
    ))
}

/// What dasrust advises and seis does not have, and what it has.
const ADVICE: [(&str, &str); 5] = [
    (
        "Use Patch.snap_coords to put the labels on a grid.",
        "Use interpolate with None for the labels to put the samples on a grid.",
    ),
    ("filter_type to False", "filter_type to None"),
    ("; write_sac takes a path", "; give the path of a file"),
    (
        "the encoding Int32 holds it, as Auto finds",
        "encoding=\"INT32\" holds it, as does no encoding",
    ),
    (
        "finish it where it can be, or keep an index elsewhere",
        "open the directory once where it can be, or give seis.spool the paths of \
         the files",
    ),
];

fn refused(kind: Kind, message: &str) -> PyErr {
    let message = ADVICE
        .into_iter()
        .fold(message.to_string(), |text, (there, here)| {
            text.replace(there, here)
        });
    match kind {
        Kind::Index => PyIndexError::new_err(message),
        Kind::Type => PyTypeError::new_err(message),
        _ => value_error(message),
    }
}

/// What keeps the memory of an array handed to numpy: its base.
#[pyclass(frozen, module = "seis._seis.patch")]
struct Owner(#[allow(dead_code)] Box<dyn Send + Sync>);

/// A read-only numpy array over memory that `owner` keeps: numpy refuses to
/// make it writable, since its base has no buffer to write.
///
/// # Safety
/// `data` points to the first of the elements `shape` and `strides` (bytes)
/// reach, all of them initialised, of the type of `dtype`, and left
/// unwritten and allocated for as long as `owner` lives.
unsafe fn array_over<'py>(
    dtype: Bound<'py, PyArrayDescr>,
    shape: &[usize],
    strides: &[isize],
    data: *const c_void,
    owner: impl Send + Sync + 'static,
) -> PyResult<Bound<'py, PyAny>> {
    let py = dtype.py();
    let mut dims: Vec<isize> = shape.iter().map(|&n| n as isize).collect();
    let mut strides = strides.to_vec();
    let base = Bound::new(py, Owner(Box::new(owner)))?;
    // SAFETY: the descriptor's reference is given to numpy, which checks
    // nothing else: the caller vouches for the memory. Flags of 0 make the
    // array read-only. The base's reference is numpy's too.
    unsafe {
        let array = PY_ARRAY_API.PyArray_NewFromDescr(
            py,
            get_type_object(py, NpyTypes::PyArray_Type),
            dtype.into_dtype_ptr(),
            dims.len() as c_int,
            dims.as_mut_ptr(),
            strides.as_mut_ptr(),
            data.cast_mut(),
            0,
            std::ptr::null_mut(),
        );
        let array = Bound::from_owned_ptr_or_err(py, array)?;
        if PY_ARRAY_API.PyArray_SetBaseObject(py, array.as_ptr().cast(), base.into_ptr()) < 0 {
            return Err(PyErr::fetch(py));
        }
        Ok(array)
    }
}

/// Another array over the same memory: what is done to the shape or dtype
/// of an array handed out (`x.resize(...)`) must not reach the one kept.
pub(super) fn viewed<'py>(array: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    array.call_method0("view")
}

/// Samples as a read-only numpy array over the memory they lie in, read or
/// computed first (without the GIL) where they are not there yet.
pub(super) fn data_out<'py>(py: Python<'py>, data: &Data) -> PyResult<Bound<'py, PyAny>> {
    fn over<'py, T: Element + numpy::Element>(
        py: Python<'py>,
        data: &Data,
    ) -> PyResult<Bound<'py, PyAny>> {
        let view = data.view::<T>().map_err(raised)?;
        let strides: Vec<isize> = (view.strides().iter())
            .map(|s| s * size_of::<T>() as isize)
            .collect();
        // SAFETY: the data hold the samples of their view until they drop.
        unsafe {
            array_over(
                numpy::dtype::<T>(py),
                view.shape(),
                &strides,
                view.as_ptr().cast(),
                data.clone(),
            )
        }
    }
    if !data.is_loaded() {
        detach_serial(py, |_| data.load()).map_err(raised)?;
    }
    typed!(&data.dtype().dtype, T => over::<T>(py, data), else {
        let held = data.dtype().name();
        Err(PyNotImplementedError::new_err(format!("data of dtype {held} are not supported")))
    })
}

/// A numpy array the caller keeps: a reference to it, and the span of
/// bytes its elements lie in when the patch is made.
struct Borrowed {
    _array: Py<PyAny>,
    start: usize,
    size: usize,
}

// SAFETY: the reference keeps the array, and so its memory, for as long as
// nobody changes that behind it. What can is out of our reach, as it is of
// every numpy view: writing the samples during a read (without the GIL),
// `resize(refcheck=False)`, or closing the file or the shared memory the
// array maps. `seis.Patch` asks the caller not to.
unsafe impl Region for Borrowed {
    fn start(&self) -> *const u8 {
        self.start as *const u8
    }

    fn size(&self) -> usize {
        self.size
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// The caller's numpy array as a patch's data: read where it lies, never
/// copied, its flags untouched.
pub(super) fn data_in(array: &Bound<'_, PyUntypedArray>) -> PyResult<Data> {
    fn lying<T: Element + numpy::Element>(array: &Bound<'_, PyUntypedArray>) -> PyResult<Data> {
        let array = array.cast::<PyArrayDyn<T>>()?;
        let item = size_of::<T>() as isize;
        let (shape, strides) = (array.shape().to_vec(), array.strides().to_vec());
        if shape.contains(&0) {
            // (its address and strides say nothing; an unpickled one's are odd)
            return Data::from_vec(Vec::<T>::new(), shape).map_err(raised);
        }
        let data = array.data() as usize;
        if !data.is_multiple_of(align_of::<T>()) || strides.iter().any(|s| s % item != 0) {
            return Err(value_error(
                "data: the array is not aligned; give a copy (array.copy())",
            ));
        }
        // the span from the first byte of the lowest element to the last
        // of the highest
        let reach = |keep: fn(isize) -> bool| -> isize {
            (shape.iter().zip(&strides))
                .filter(|(_, s)| keep(**s))
                .map(|(&n, &s)| (n as isize - 1) * s)
                .sum()
        };
        let (below, above) = (reach(|s| s < 0), reach(|s| s > 0));
        let region = Borrowed {
            _array: array.clone().into_any().unbind(),
            start: data.wrapping_add_signed(below),
            size: (above - below + item) as usize,
        };
        // SAFETY: the span was measured from the array itself. That its
        // memory stays, unwritten while it is read, is the caller's part
        // (see `Borrowed`). Elements are read as plain numbers, for which
        // any bytes are a value, so a broken promise gives wrong samples.
        unsafe { Data::in_place::<T>(Arc::new(region), below.unsigned_abs(), shape, strides) }
            .map_err(raised)
    }
    let descr = array.dtype();
    let name: String = descr.getattr("str")?.extract()?;
    let refuse = || {
        let shown = descr.to_string();
        value_error(format!(
            "data: dtype {shown} is not supported; use float32, float64, an integer type, \
             complex64 or complex128 in native byte order"
        ))
    };
    match &name[..] {
        "<f8" => lying::<f64>(array),
        "<f4" => lying::<f32>(array),
        "<i8" => lying::<i64>(array),
        "<i4" => lying::<i32>(array),
        "<i2" => lying::<i16>(array),
        "|i1" => lying::<i8>(array),
        "<u8" => lying::<u64>(array),
        "<u4" => lying::<u32>(array),
        "<u2" => lying::<u16>(array),
        "|u1" => lying::<u8>(array),
        "<c16" => lying::<Complex<f64>>(array),
        "<c8" => lying::<Complex<f32>>(array),
        _ => Err(refuse()),
    }
}

/// The labels of an array for `engine::coord`: dtype, shape and bytes in C
/// order, copied.
pub(super) fn labels_in(
    array: &Bound<'_, PyUntypedArray>,
) -> PyResult<(String, Vec<usize>, Vec<u8>)> {
    let name: String = array.dtype().getattr("str")?.extract()?;
    let shape = array.shape().to_vec();
    let bytes = array.call_method0("tobytes")?.extract::<Vec<u8>>()?;
    Ok((name, shape, bytes))
}

/// The labels of a coordinate: text a pyarrow `large_string` array, numbers
/// and times (`datetime64[ns]`, `timedelta64[ns]`) a read-only numpy array
/// over the coordinate's memory.
pub(super) fn labels_out<'py>(py: Python<'py>, coord: &Coord) -> PyResult<Bound<'py, PyAny>> {
    if let Coord::Text(text) = coord {
        let text = detach_serial(py, |unlocked| {
            let n = text.values().len();
            unlocked.text((0..n).map(|i| text.text(i)))
        });
        let columns = Columns::new(py);
        columns.put_text("text", text)?;
        return columns.into_dict().as_any().get_item("text");
    }
    let (column, delta) = detach_serial(py, |_| engine::column(coord)).map_err(raised)?;
    let (data, stride, dtype) = engine::memory(&column);
    let dtype = match (delta, dtype) {
        (Some(true), _) => numpy::dtype::<Timedelta<Nanoseconds>>(py),
        (Some(false), _) => numpy::dtype::<Datetime<Nanoseconds>>(py),
        (None, name) => PyArrayDescr::new(py, name)?,
    };
    // C-ordered labels, `stride` bytes apart
    let mut strides = vec![stride; coord.ndim()];
    for k in (1..coord.ndim()).rev() {
        strides[k - 1] = strides[k] * coord.shape()[k] as isize;
    }
    // SAFETY: the column holds its labels until it drops, and nothing
    // writes them.
    unsafe { array_over(dtype, coord.shape(), &strides, data, column) }
}

/// A number or time as Python holds it: numpy's `datetime64[ns]` and
/// `timedelta64[ns]`, else int or float.
pub(super) fn num_out<'py>(py: Python<'py>, num: Num) -> PyResult<Bound<'py, PyAny>> {
    Ok(match num {
        Num::Time(..) => {
            let ns = num
                .ns_ticks()
                .ok_or_else(|| value_error("a time out of the range of datetime64[ns]"))?;
            numpy_time(py, ns, num.is_timedelta())?
        }
        Num::Bool(b) => PyBool::new(py, b).to_owned().into_any(),
        Num::Int(i, _) | Num::PyInt(i) => i.into_pyobject(py)?.into_any(),
        Num::Float(x, _) | Num::PyFloat(x) => x.into_pyobject(py)?.into_any(),
    })
}

fn numpy_time(py: Python<'_>, ns: i64, delta: bool) -> PyResult<Bound<'_, PyAny>> {
    let class = if delta { "timedelta64" } else { "datetime64" };
    py.import("numpy")?.getattr(class)?.call1((ns, "ns"))
}

/// What a Python value is, where it is a number or a time.
pub(super) enum Scalar {
    Time(i64),
    Duration(i64),
    Int(i64),
    Float(f64),
}

impl Scalar {
    pub(super) fn num(self) -> Num {
        match self {
            Scalar::Time(ns) => engine::time(ns, false),
            Scalar::Duration(ns) => engine::time(ns, true),
            Scalar::Int(i) => Num::PyInt(i.into()),
            Scalar::Float(x) => Num::PyFloat(x),
        }
    }
}

/// `value` as a number or a time: numpy's, datetime's, pandas' and
/// ObsPy's times among them. None for anything else.
pub(super) fn scalar_in(value: &Bound<'_, PyAny>) -> PyResult<Option<Scalar>> {
    if value.is_instance_of::<PyBool>() {
        return Ok(None);
    }
    if value.is_instance_of::<PyFloat>() {
        return Ok(Some(Scalar::Float(value.extract()?)));
    }
    if value.is_instance_of::<PyInt>() {
        return Ok(Some(Scalar::Int(int(value)?)));
    }
    let py = value.py();
    let numpy = py.import("numpy")?;
    // (timedelta64 is one of numpy's integers)
    if value.is_instance(&numpy.getattr("timedelta64")?)? {
        return Ok(Some(Scalar::Duration(ticks(value, "timedelta64[ns]")?)));
    }
    if value.is_instance(&numpy.getattr("datetime64")?)? {
        return Ok(Some(Scalar::Time(ticks(value, "datetime64[ns]")?)));
    }
    if value.is_instance(&numpy.getattr("integer")?)? {
        return Ok(Some(Scalar::Int(int(value)?)));
    }
    if value.is_instance(&numpy.getattr("floating")?)? {
        return Ok(Some(Scalar::Float(value.extract()?)));
    }
    let datetime = py.import("datetime")?;
    if value.is_instance(&datetime.getattr("timedelta")?)? {
        // (a pandas one has nanoseconds too)
        let ns = match value.getattr("asm8") {
            Ok(ns) => ns,
            Err(_) => numpy.getattr("timedelta64")?.call1((value,))?,
        };
        return Ok(Some(Scalar::Duration(ticks(&ns, "timedelta64[ns]")?)));
    }
    let time = value.is_instance(&datetime.getattr("datetime")?)? || value.hasattr("ns")?;
    Ok(if time {
        Some(Scalar::Time(epoch_ns(value)?))
    } else {
        None
    })
}

/// An integer of any type, refused as a wrong value where it is too large.
fn int(value: &Bound<'_, PyAny>) -> PyResult<i64> {
    value.extract().map_err(|e: PyErr| {
        if e.is_instance_of::<PyOverflowError>(value.py()) {
            value_error(format!("{value} does not fit a 64-bit integer"))
        } else {
            e
        }
    })
}

/// The nanoseconds of a numpy time scalar.
fn ticks(value: &Bound<'_, PyAny>, dtype: &str) -> PyResult<i64> {
    let ns = (value.call_method1("astype", (dtype,)))
        .map_err(|_| value_error(format!("{value} is out of the range of {dtype}")))?;
    // (an int, as datetime has no nanoseconds; None for NaT)
    let ns: Option<i64> = ns.call_method0("item")?.extract()?;
    ns.ok_or_else(|| value_error("a time is missing (NaT)"))
}

/// Nanoseconds since the epoch of text, a `datetime` or a `UTCDateTime`,
/// as `seis.core.times` reads them. (It is asked only where it must be:
/// importing it imports ObsPy and pandas.)
pub(super) fn epoch_ns(value: &Bound<'_, PyAny>) -> PyResult<i64> {
    let py = value.py();
    // (a `UTCDateTime`'s text leaves out its nanoseconds)
    if let Some(ns) = value.getattr("ns").ok().and_then(|ns| ns.extract().ok()) {
        return Ok(ns);
    }
    let text = match value.getattr("isoformat") {
        Ok(isoformat) => isoformat.call0()?,
        Err(_) => value.clone(),
    };
    let plain = text.extract::<&str>().ok().and_then(parse_iso);
    if let Some(ns) = plain.and_then(|ns| i64::try_from(ns).ok()) {
        return Ok(ns);
    }
    let ns = (py.import("seis.core.times")?)
        .call_method1("epoch_ns", (PyList::new(py, [value])?,))?
        .get_item(0)?;
    let ns: i64 = ns.extract()?;
    if ns == i64::MIN {
        return Err(value_error("a time is missing (NaT)"));
    }
    Ok(ns)
}

/// One end of a range on a coordinate of this kind: on times, text and
/// numbers (seconds since the epoch) are times; on durations, numbers are
/// seconds.
fn end_in(value: &Bound<'_, PyAny>, kind: Option<LabelKind>) -> PyResult<End> {
    if value.is_none() || value.is(value.py().Ellipsis()) {
        return Ok(End::Open);
    }
    if value.is_instance_of::<PyString>() {
        return Ok(End::Time(epoch_ns(value)?));
    }
    let scalar = scalar_in(value)?;
    let seconds = match scalar {
        Some(Scalar::Int(s)) => s.checked_mul(1_000_000_000),
        Some(Scalar::Float(s)) if s.is_nan() => {
            return Err(value_error(
                "the end of a range is missing (NaN); None leaves it open",
            ));
        }
        Some(Scalar::Float(s)) => engine::nanoseconds(s),
        _ => None,
    };
    let seconds = || seconds.ok_or_else(|| value_error(format!("{value} s is out of range")));
    let number = matches!(scalar, Some(Scalar::Int(_) | Scalar::Float(_)));
    Ok(match scalar {
        _ if number && kind == Some(LabelKind::Time) => End::Time(seconds()?),
        _ if number && kind == Some(LabelKind::Duration) => End::Duration(seconds()?),
        Some(Scalar::Time(ns)) => End::Time(ns),
        Some(Scalar::Duration(ns)) => End::Duration(ns),
        Some(Scalar::Int(i)) => End::Int(i),
        Some(Scalar::Float(x)) => End::Float(x),
        None => {
            let name = value.get_type().name()?;
            return Err(PyTypeError::new_err(format!(
                "the end of a range is a number or a time, not {name}"
            )));
        }
    })
}

/// The two ends of a range given as a tuple, a slice without a step or,
/// with `lists`, a list of two. None for anything else.
fn ends<'py>(
    value: &Bound<'py, PyAny>,
    lists: bool,
) -> PyResult<Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    if let Ok(slice) = value.cast::<PySlice>() {
        if !slice.getattr("step")?.is_none() {
            return Err(value_error("a range given as a slice takes no step"));
        }
        return Ok(Some((slice.getattr("start")?, slice.getattr("stop")?)));
    }
    if value.is_instance_of::<PyTuple>() || (lists && value.is_instance_of::<PyList>()) {
        if value.len()? != 2 {
            return Err(value_error(
                "a range has a start and a stop; labels are listed in an array, np.array([...])",
            ));
        }
        return Ok(Some((value.get_item(0)?, value.get_item(1)?)));
    }
    Ok(None)
}

/// The labels or the mask of an array, its text as it stands; None where
/// `value` is no array.
fn array_in(name: &str, value: &Bound<'_, PyAny>) -> PyResult<Option<Labels>> {
    // (numpy's own text is both a str and an array without a dimension)
    let text = value.is_instance_of::<PyString>();
    if text || !value.hasattr("__array__")? || !value.hasattr("__len__")? {
        return Ok(None);
    }
    let array = value
        .py()
        .import("numpy")?
        .call_method1("asarray", (value,))?;
    let dtype = array.getattr("dtype")?;
    if array.getattr("ndim")?.extract::<usize>()? != 1 {
        return Err(value_error(format!(
            "{name}: an array of labels, or a mask, has one dimension"
        )));
    }
    let cast = |to: &str| {
        (array.call_method1("astype", (to,)))
            .map_err(|_| value_error(format!("{name}: labels of dtype {dtype} out of range")))
    };
    let times = |to: &str| cast(to)?.call_method1("astype", ("int64",));
    Ok(Some(match dtype.getattr("kind")?.extract::<char>()? {
        'b' => Labels::Bool(column(&array)?),
        'i' => Labels::Int(column(&cast("int64")?)?),
        'u' => Labels::Int((array.try_iter()?.map(|label| int(&label?))).collect::<PyResult<_>>()?),
        'f' => Labels::Float(column(&cast("float64")?)?),
        'M' => Labels::Time(column(&times("datetime64[ns]")?)?),
        'm' => Labels::Duration(column(&times("timedelta64[ns]")?)?),
        _ => {
            let texts = array.call_method0("tolist")?.extract();
            Labels::Text(texts.map_err(|_| {
                value_error(format!(
                    "{name}: an array of labels holds numbers, times or text, or is a mask, not \
                     {dtype}"
                ))
            })?)
        }
    }))
}

/// The values of an array of one dimension and of this type.
fn column<T: numpy::Element + Copy>(array: &Bound<'_, PyAny>) -> PyResult<Vec<T>> {
    let array = array.cast::<PyArray1<T>>()?.try_readonly()?;
    Ok(array.as_array().iter().copied().collect())
}

/// The labels `value` lists, where it is a list or a set of text.
fn texts(value: &Bound<'_, PyAny>) -> PyResult<Option<Vec<String>>> {
    let set = value.is_instance_of::<PySet>() || value.is_instance_of::<PyFrozenSet>();
    if !set && !value.is_instance_of::<PyList>() {
        return Ok(None);
    }
    let listed = value.py().get_type::<PyList>().call1((value,))?;
    let mut labels: Vec<String> = match listed.extract() {
        Ok(labels) => labels,
        Err(_) => return Ok(None),
    };
    if set {
        labels.sort();
    }
    Ok(Some(labels))
}

/// Text as a label, or as a pattern where it holds `*`, `?` or `[`.
fn text_query(text: String) -> Query {
    if text.contains(['*', '?', '[']) {
        Query::Glob(text)
    } else {
        Query::Equal(text)
    }
}

/// What `value` asks of a coordinate of text.
fn labels_query(name: &str, value: &Bound<'_, PyAny>) -> PyResult<Query> {
    if let Ok(text) = value.cast::<PyString>() {
        return Ok(text_query(text.to_str()?.to_string()));
    }
    texts(value)?.map(Query::In).ok_or_else(|| {
        value_error(format!(
            "{name}: text is selected by a label, a pattern or a list of them, or by an array of \
             labels or a mask"
        ))
    })
}

fn whole(value: &Bound<'_, PyAny>) -> bool {
    value.is_none() || value.is(value.py().Ellipsis())
}

/// The queries of a select of one patch (`kind_of` gives the kind of a
/// coordinate's labels): a (start, stop) range, text a label or a pattern,
/// a list of them, an array of labels or a mask. None and `...` ask nothing.
pub(super) fn patch_queries(
    queries: &Bound<'_, PyDict>,
    kind_of: impl Fn(&str) -> PyResult<LabelKind>,
) -> PyResult<Vec<(String, Query)>> {
    let mut out = vec![];
    for (name, value) in queries {
        let name: String = name.extract()?;
        let kind = kind_of(&name)?;
        if whole(&value) {
            continue;
        }
        let query = if let Some(labels) = array_in(&name, &value)? {
            Query::Labels(labels)
        } else if kind == LabelKind::Text {
            labels_query(&name, &value)?
        } else if let Some((start, stop)) = ends(&value, true)? {
            Range::new(end_in(&start, Some(kind))?, end_in(&stop, Some(kind))?).into()
        } else {
            return Err(value_error(format!(
                "{name}: values are selected by a range, (start, stop) or a slice, or by an array \
                 of labels or a mask"
            )));
        };
        out.push((name, query));
    }
    Ok(out)
}

/// The queries of a select of a spool: those of a patch, and an attr's
/// values. `kind_of` gives the kind of a coordinate's labels, None for an
/// attr.
pub(super) fn spool_queries(
    queries: &Bound<'_, PyDict>,
    kind_of: impl Fn(&str) -> Option<LabelKind>,
) -> PyResult<Vec<(String, Query)>> {
    let mut out = vec![];
    for (name, value) in queries {
        let name: String = name.extract()?;
        let kind = kind_of(&name);
        let query = if whole(&value) {
            match kind {
                Some(_) => Range::new(End::Open, End::Open).into(),
                None => Query::Value(Value::Null),
            }
        } else if let Some(labels) = array_in(&name, &value)? {
            Query::Labels(labels)
        } else if kind == Some(LabelKind::Text) {
            labels_query(&name, &value)?
        } else if let Ok(text) = value.cast::<PyString>() {
            text_query(text.to_str()?.to_string())
        } else if let Some((start, stop)) = ends(&value, kind.is_some())? {
            Range::new(end_in(&start, kind)?, end_in(&stop, kind)?).into()
        } else if let Some(labels) = texts(&value)? {
            Query::In(labels)
        } else {
            Query::Value(value_in(&name, &value)?)
        };
        out.push((name, query));
    }
    Ok(out)
}

/// The queries of a select by samples: an int one sample, a (start, stop)
/// range counted as Python counts a slice, an array the samples at its ints.
pub(super) fn sample_queries(queries: &Bound<'_, PyDict>) -> PyResult<Vec<(String, Samples)>> {
    let end = |v: &Bound<'_, PyAny>| -> PyResult<Option<i64>> {
        if whole(v) { Ok(None) } else { int(v).map(Some) }
    };
    let mut out = vec![];
    for (name, value) in queries {
        let name: String = name.extract()?;
        let samples = if whole(&value) {
            Samples::Range(None, None)
        } else if let Some((start, stop)) = ends(&value, true)? {
            Samples::Range(end(&start)?, end(&stop)?)
        } else if let Ok(index) = value.extract::<i64>() {
            Samples::At(index)
        } else if let Some(Labels::Int(positions)) = array_in(&name, &value)? {
            Samples::Positions(positions)
        } else {
            return Err(value_error(format!(
                "{name}: samples are an int, a (start, stop) tuple of ints or an array of ints"
            )));
        };
        out.push((name, samples));
    }
    Ok(out)
}

/// An attr's value: text, a number, a bool, a time, None, or a list of
/// them.
pub(super) fn value_in(name: &str, value: &Bound<'_, PyAny>) -> PyResult<Value> {
    if value.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(text) = value.cast::<PyString>() {
        return Ok(Value::from(text.to_str()?));
    }
    let numpy_bool = value.py().import("numpy")?.getattr("bool")?;
    if value.is_instance_of::<PyBool>() || value.is_instance(&numpy_bool)? {
        return Ok(Value::Bool(value.is_truthy()?));
    }
    if let Some(scalar) = scalar_in(value)? {
        return Ok(match scalar {
            Scalar::Time(ns) => Value::Time(ns),
            Scalar::Duration(ns) => Value::Duration(ns),
            Scalar::Int(i) => Value::Int(i),
            Scalar::Float(x) => Value::Float(x),
        });
    }
    if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
        let items = value.try_iter()?.map(|item| value_in(name, &item?));
        return Ok(Value::List(items.collect::<PyResult<_>>()?));
    }
    let held = value.get_type().name()?;
    Err(value_error(format!(
        "attrs: {name:?} holds a {held}; an attr holds text, a number, a bool, a time, None or a \
         list of them"
    )))
}

/// An attr value as Python holds it, a list as a tuple.
fn value_out<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Value::Null => py.None().into_bound(py),
        Value::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        Value::Int(i) => i.into_pyobject(py)?.into_any(),
        Value::Float(x) => x.into_pyobject(py)?.into_any(),
        Value::Str(s) => PyString::new(py, s).into_any(),
        Value::Time(ns) => numpy_time(py, *ns, false)?,
        Value::Duration(ns) => numpy_time(py, *ns, true)?,
        Value::List(items) => {
            let items: PyResult<Vec<_>> = items.iter().map(|v| value_out(py, v)).collect();
            PyTuple::new(py, items?)?.into_any()
        }
        other => {
            return Err(PyNotImplementedError::new_err(format!(
                "an attr of {other:?}"
            )));
        }
    })
}

/// A patch's attrs as a read-only mapping.
pub(super) fn attrs_out<'py>(py: Python<'py>, patch: &Patch) -> PyResult<Bound<'py, PyAny>> {
    let out = PyDict::new(py);
    for (name, value) in patch.attrs().iter() {
        out.set_item(name, value_out(py, value)?)?;
    }
    Ok(PyMappingProxy::new(py, out.as_mapping()).into_any())
}
