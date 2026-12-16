//! Bindings of the waveform processing (``seis._seis.waveform``).
//!
//! Every function takes a list of trace data arrays and processes them in
//! parallel in one call with the GIL released; results do not depend on
//! the number of threads. ``seis.waveform`` gathers the arrays from
//! ``Trace``/``Stream`` objects and builds the results.
//!
//! * Element-wise methods (detrend, taper, filter, differentiate,
//!   integrate, normalize) accept float64, float32, int64, int32 and int16
//!   arrays (native byte order). With ``inplace=True`` a writeable,
//!   C-contiguous float64 array is processed in place (no copy) and its
//!   output is ``None``; any other array is converted to float64 once, the
//!   copy is processed, and it is returned (as float32 again for a float32
//!   input when ``keep_float32``), moved into numpy without a further copy.
//! * Trim and merge keep the data type: trim copies samples as unsigned
//!   integers of the item size (pass ``data.view(np.uintN)``), merge works
//!   on float64, float32, int64, int32 and int16.
//! * Invalid parameters raise ``ValueError``; nothing panics on user input.

use numpy::ndarray::{Array2, ArrayView1};
use numpy::{
    Element, IntoPyArray, PyArray1, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray1,
    PyReadwriteArray1, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use seis_waveform::calculus;
use seis_waveform::detrend::{Detrend, detrend};
use seis_waveform::filter::{Band, Butterworth, design};
use seis_waveform::merge::{Fill, MergeSpec, MergeTrace, Sample, merge};
use seis_waveform::normalize::{normalize, normalize_into, peak, trace_max};
use seis_waveform::taper::{Side, Taper, half_length, taper, taper_into};
use seis_waveform::trim::{Bound as TrimBound, Piece, Segment, TrimSpec, trim_plan};
use seis_waveform::window::{Window, WindowParams};
use seis_waveform::{Result as WResult, for_each, par};

use crate::common::{detach, value_error, view};

/// A read-only trace array of a supported numeric type.
enum Src<'py> {
    F64(PyReadonlyArray1<'py, f64>),
    F32(PyReadonlyArray1<'py, f32>),
    I64(PyReadonlyArray1<'py, i64>),
    I32(PyReadonlyArray1<'py, i32>),
    I16(PyReadonlyArray1<'py, i16>),
}

/// A view of a [`Src`].
#[derive(Clone, Copy)]
pub(crate) enum SrcView<'a> {
    F64(ArrayView1<'a, f64>),
    F32(ArrayView1<'a, f32>),
    I64(ArrayView1<'a, i64>),
    I32(ArrayView1<'a, i32>),
    I16(ArrayView1<'a, i16>),
}

impl SrcView<'_> {
    /// The samples as float64, converted in parallel pieces for a long
    /// contiguous array ([`par::split`]).
    fn to_f64(self) -> Vec<f64> {
        fn convert<T: Copy + Sync>(
            v: ArrayView1<'_, T>,
            f: impl Fn(T) -> f64 + Sync + Send,
        ) -> Vec<f64> {
            let mut out = Vec::new();
            match v.to_slice() {
                Some(s) => par::map_into(s, &mut out, f),
                None => out.extend(v.iter().map(|&x| f(x))),
            }
            out
        }
        match self {
            Self::F64(v) => convert(v, |x| x),
            Self::F32(v) => convert(v, f64::from),
            // int64 beyond 2^53 rounds, as numpy's astype(float64).
            Self::I64(v) => convert(v, |x| x as f64),
            Self::I32(v) => convert(v, f64::from),
            Self::I16(v) => convert(v, f64::from),
        }
    }

    fn is_f32(self) -> bool {
        matches!(self, Self::F32(_))
    }

    fn ptr(self) -> usize {
        match self {
            Self::F64(v) => v.as_ptr() as usize,
            Self::F32(v) => v.as_ptr() as usize,
            Self::I64(v) => v.as_ptr() as usize,
            Self::I32(v) => v.as_ptr() as usize,
            Self::I16(v) => v.as_ptr() as usize,
        }
    }
}

fn dtype_error(name: &str, dtype: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(format!(
        "{name} has dtype {dtype}; expected float64, float32, int64, int32 or int16 in native \
         byte order"
    ))
}

pub(crate) fn untyped<'a, 'py>(
    obj: &'a Bound<'py, PyAny>,
    name: &str,
) -> PyResult<&'a Bound<'py, PyUntypedArray>> {
    let a = obj
        .cast::<PyUntypedArray>()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a numpy array")))?;
    if a.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name} must be one-dimensional, not {}-dimensional",
            a.ndim()
        )));
    }
    Ok(a)
}

fn is<T: Element>(a: &Bound<'_, PyUntypedArray>) -> bool {
    a.dtype().is_equiv_to(&numpy::dtype::<T>(a.py()))
}

impl<'py> Src<'py> {
    fn extract(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
        let a = untyped(obj, name)?;
        Ok(if is::<f64>(a) {
            Self::F64(obj.extract()?)
        } else if is::<f32>(a) {
            Self::F32(obj.extract()?)
        } else if is::<i64>(a) {
            Self::I64(obj.extract()?)
        } else if is::<i32>(a) {
            Self::I32(obj.extract()?)
        } else if is::<i16>(a) {
            Self::I16(obj.extract()?)
        } else {
            return Err(dtype_error(name, a.dtype()));
        })
    }

    fn view(&self, name: &str) -> PyResult<SrcView<'_>> {
        Ok(match self {
            Self::F64(a) => SrcView::F64(view(a, name)?),
            Self::F32(a) => SrcView::F32(view(a, name)?),
            Self::I64(a) => SrcView::I64(view(a, name)?),
            Self::I32(a) => SrcView::I32(view(a, name)?),
            Self::I16(a) => SrcView::I16(view(a, name)?),
        })
    }
}

/// An input array: borrowed for writing (processed in place) or read.
enum Input<'py> {
    Write(PyReadwriteArray1<'py, f64>),
    Read(Src<'py>),
}

fn inputs<'py>(arrays: &[Bound<'py, PyAny>], inplace: bool) -> PyResult<Vec<Input<'py>>> {
    arrays
        .iter()
        .enumerate()
        .map(|(i, obj)| {
            let name = format!("arrays[{i}]");
            let a = untyped(obj, &name)?;
            if inplace
                && is::<f64>(a)
                && a.is_c_contiguous()
                && a.is_aligned()
                && obj
                    .getattr("flags")?
                    .getattr("writeable")?
                    .extract::<bool>()?
            {
                let arr = obj.cast::<PyArray1<f64>>()?;
                return arr.try_readwrite().map(Input::Write).map_err(|_| {
                    PyValueError::new_err(format!(
                        "{name} shares memory with another trace's data; process it with \
                         inplace=False"
                    ))
                });
            }
            Src::extract(obj, &name).map(Input::Read)
        })
        .collect()
}

/// The data a kernel works on.
pub(crate) enum Work<'a> {
    InPlace(&'a mut [f64]),
    Copy(SrcView<'a>, Vec<f64>),
}

impl Work<'_> {
    /// Whether the input is a float32 array (copied to float64).
    pub(crate) fn is_f32(&self) -> bool {
        matches!(self, Self::Copy(src, _) if src.is_f32())
    }

    /// The float64 input of a copy not yet made, and the empty output, for
    /// kernels that write the processed copy in one pass.
    fn fresh(&mut self) -> Option<(&[f64], &mut Vec<f64>)> {
        match self {
            Self::Copy(SrcView::F64(v), buf) if buf.is_empty() => v.to_slice().map(|s| (s, buf)),
            _ => None,
        }
    }

    /// The data to process in place (copied first for a copy).
    pub(crate) fn data(&mut self) -> &mut [f64] {
        match self {
            Self::InPlace(s) => s,
            Self::Copy(src, buf) => {
                if buf.is_empty() {
                    *buf = src.to_f64();
                }
                buf
            }
        }
    }
}

/// Below this many samples in all, a call runs on the calling thread:
/// handing the work to the thread pool would cost more than it saves.
/// Above it, the traces are processed in parallel, and so are the pieces
/// of a long trace in element-wise kernels ([`par`]). Only the scheduling
/// changes, so the results are the same.
const PARALLEL_MIN_SAMPLES: usize = 1 << 16;

/// Whether work of `samples` samples in all goes to the pool: when it is
/// large enough and the pool has more than one thread (a one-thread pool
/// would only move the work, and the data, to another core).
pub(crate) fn parallel(py: Python<'_>, samples: usize) -> PyResult<bool> {
    Ok(samples >= PARALLEL_MIN_SAMPLES && pool_threads(py)? > 1)
}

/// The number of threads of seis's pool, asked once per process (a forked
/// child builds its own pool, which may have another size).
pub(crate) fn pool_threads(py: Python<'_>) -> PyResult<usize> {
    static THREADS: std::sync::Mutex<Option<(u32, usize)>> = std::sync::Mutex::new(None);
    let pid = std::process::id();
    let cached = *THREADS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((owner, n)) = cached
        && owner == pid
    {
        return Ok(n);
    }
    let n = detach(py, rayon::current_num_threads)?;
    *THREADS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((pid, n));
    Ok(n)
}

/// The number of threads of seis's pool (see [`pool_threads`]).
#[pyfunction]
fn threads(py: Python<'_>) -> PyResult<usize> {
    pool_threads(py)
}

/// Runs `f` with the GIL released: in seis's pool when `parallel`, else
/// on this thread (where [`par`] does not split and `f` must not use
/// rayon otherwise).
pub(crate) fn detach_if<T, F>(py: Python<'_>, parallel: bool, f: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> T + Send,
{
    if parallel {
        detach(py, f)
    } else {
        Ok(py.detach(f))
    }
}

/// A processed array to hand back.
enum Out {
    Same,
    F64(Vec<f64>),
    F32(Vec<f32>),
}

/// How [`run`] processes the arrays.
#[derive(Clone, Copy)]
pub(crate) struct Opts {
    /// Process writeable, contiguous float64 arrays in place.
    pub(crate) inplace: bool,
    /// Return float32 outputs for float32 inputs.
    pub(crate) keep_float32: bool,
    /// Report the data addresses read or written.
    pub(crate) addresses: bool,
    /// The kernel splits a long array ([`par`]).
    pub(crate) splits: bool,
}

/// Runs `op` on every array in parallel (see the module docs; `op`
/// processes [`Work::data`] in place or fills [`Work::fresh`]) and returns
/// the outputs, the per-trace results of `op` and, when `opts.addresses`, the
/// data address Rust read or wrote for each array. `check(i, len)` runs
/// for every array first and fails exactly when `op` would, so a failing
/// call changes no array, even in place.
#[allow(clippy::type_complexity)]
pub(crate) fn run<'py, R, F, K>(
    py: Python<'py>,
    arrays: &[Bound<'py, PyAny>],
    opts: Opts,
    check: K,
    op: F,
) -> PyResult<(Bound<'py, PyList>, Vec<R>, Option<Vec<usize>>)>
where
    R: Send,
    F: Fn(usize, &mut Work<'_>) -> WResult<R> + Sync,
    K: Fn(usize, usize) -> WResult<()>,
{
    let mut inputs = inputs(arrays, opts.inplace)?;
    let mut samples = 0usize;
    for (i, a) in arrays.iter().enumerate() {
        let n = a.len()?;
        check(i, n).map_err(|e| value_error(e.at(i)))?;
        samples = samples.saturating_add(n);
    }
    // One array goes to the pool only for a kernel that splits it
    // ([`par`]); otherwise that would only move it to another core.
    let in_pool = (arrays.len() > 1 || opts.splits) && parallel(py, samples)?;
    let many = in_pool && arrays.len() > 1;
    let mut work = Vec::with_capacity(inputs.len());
    for (i, input) in inputs.iter_mut().enumerate() {
        work.push(match input {
            Input::Write(a) => Work::InPlace(a.as_slice_mut().map_err(value_error)?),
            Input::Read(s) => Work::Copy(s.view(&format!("arrays[{i}]"))?, Vec::new()),
        });
    }
    let seen = opts.addresses.then(|| {
        work.iter()
            .map(|w| match w {
                Work::InPlace(s) => s.as_ptr() as usize,
                Work::Copy(src, _) => src.ptr(),
            })
            .collect::<Vec<_>>()
    });
    let results = detach_if(py, in_pool, || {
        for_each(&mut work, many, |i, w| {
            let r = op(i, w)?;
            let out = match w {
                Work::InPlace(_) => Out::Same,
                Work::Copy(src, buf) => {
                    let buf = std::mem::take(buf);
                    if opts.keep_float32 && src.is_f32() {
                        Out::F32(buf.iter().map(|&x| x as f32).collect())
                    } else {
                        Out::F64(buf)
                    }
                }
            };
            Ok((out, r))
        })
    })?
    .map_err(value_error)?;
    drop(work);
    drop(inputs);
    let list = PyList::empty(py);
    let mut rs = Vec::with_capacity(results.len());
    for (out, r) in results {
        match out {
            Out::Same => list.append(py.None())?,
            Out::F64(v) => list.append(v.into_pyarray(py))?,
            Out::F32(v) => list.append(v.into_pyarray(py))?,
        }
        rs.push(r);
    }
    Ok((list, rs, seen))
}

fn per_trace(name: &str, a: &Option<PyReadonlyArray1<'_, f64>>, n: usize) -> PyResult<Vec<f64>> {
    match a {
        None => Ok(vec![f64::NAN; n]),
        Some(a) => {
            let v = view(a, name)?;
            if v.len() != n {
                return Err(PyValueError::new_err(format!(
                    "{name} has {} values for {n} arrays",
                    v.len()
                )));
            }
            Ok(v.to_vec())
        }
    }
}

/// Masks per trace (``None`` or a bool array as long as the data).
fn check_masks<'py>(
    masks: Option<Vec<Option<PyReadonlyArray1<'py, bool>>>>,
    arrays: &[Bound<'py, PyAny>],
) -> PyResult<Vec<Option<PyReadonlyArray1<'py, bool>>>> {
    let n = arrays.len();
    let masks = masks.unwrap_or_else(|| (0..n).map(|_| None).collect());
    if masks.len() != n {
        return Err(PyValueError::new_err(format!(
            "{} masks for {n} arrays",
            masks.len()
        )));
    }
    for (i, (m, a)) in masks.iter().zip(arrays).enumerate() {
        if let Some(m) = m
            && m.len() != untyped(a, "array")?.len()
        {
            return Err(PyValueError::new_err(format!(
                "masks[{i}] and arrays[{i}] differ in length"
            )));
        }
    }
    Ok(masks)
}

fn mask_views<'a>(
    masks: &'a [Option<PyReadonlyArray1<'_, bool>>],
) -> PyResult<Vec<Option<&'a [bool]>>> {
    masks
        .iter()
        .enumerate()
        .map(|(i, m)| {
            m.as_ref()
                .map(|m| {
                    m.as_slice().map_err(|_| {
                        PyValueError::new_err(format!("masks[{i}] must be contiguous"))
                    })
                })
                .transpose()
        })
        .collect()
}

pub(crate) fn result<'py>(
    py: Python<'py>,
    arrays: Bound<'py, PyList>,
    seen: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("arrays", arrays)?;
    if let Some(seen) = seen {
        d.set_item("_input_addresses", seen)?;
    }
    Ok(d)
}

/// Detrends each array: ``method`` is ``"simple"``, ``"linear"`` (with
/// ``breakpoints``, sample indices), ``"constant"``/``"demean"`` or
/// ``"polynomial"`` (with ``order``). ``legacy_obspy`` gives ObsPy's NaN
/// for ``simple`` on one sample. Returns ``{"arrays": [...]}`` (``None``
/// for arrays processed in place).
#[pyfunction]
#[pyo3(signature = (arrays, method, *, order=None, breakpoints=None, legacy_obspy=false,
    inplace=false, keep_float32=true, _debug_input_addresses=false))]
#[allow(clippy::too_many_arguments)]
fn detrend_arrays<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    method: &str,
    order: Option<i64>,
    breakpoints: Option<Vec<i64>>,
    legacy_obspy: bool,
    inplace: bool,
    keep_float32: bool,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let m = match method {
        "simple" => Detrend::Simple,
        "linear" => Detrend::Linear {
            breakpoints: breakpoints.unwrap_or_default(),
        },
        "constant" | "demean" => Detrend::Constant,
        "polynomial" => Detrend::Polynomial {
            order: order.ok_or_else(|| PyValueError::new_err("polynomial detrend needs order"))?,
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown detrend method '{other}'"
            )));
        }
    };
    m.validate().map_err(value_error)?;
    let (list, _, seen) = run(
        py,
        &arrays,
        Opts {
            inplace,
            keep_float32,
            addresses: _debug_input_addresses,
            splits: false,
        },
        |_, n| m.check(n),
        |_, w| detrend(w.data(), &m, legacy_obspy),
    )?;
    result(py, list, seen)
}

/// Tapers each array (ObsPy's ``Trace.taper``) with the window ``window``
/// (an ObsPy taper type except ``chebwin`` and ``dpss``) and its
/// parameters; ``masks`` leave masked samples unchanged. Returns
/// ``{"arrays": [...], "shortened": bool array}``, ``shortened`` where
/// ObsPy warns that the taper is longer than the trace.
#[pyfunction]
#[pyo3(signature = (arrays, sampling_rates, *, max_percentage, window="hann", max_length=None,
    side="both", sym=true, std=None, p=None, sig=None, beta=None, halfcosine=true,
    sactaper=false, masks=None, inplace=false, keep_float32=true,
    _debug_input_addresses=false))]
#[allow(clippy::too_many_arguments)]
fn taper_arrays<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    sampling_rates: PyReadonlyArray1<'py, f64>,
    max_percentage: Option<f64>,
    window: &str,
    max_length: Option<f64>,
    side: &str,
    sym: bool,
    std: Option<f64>,
    p: Option<f64>,
    sig: Option<f64>,
    beta: Option<f64>,
    halfcosine: bool,
    sactaper: bool,
    masks: Option<Vec<Option<PyReadonlyArray1<'py, bool>>>>,
    inplace: bool,
    keep_float32: bool,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let params = WindowParams {
        std,
        p,
        sig,
        beta,
        halfcosine,
        sactaper,
    };
    let window = Window::from_name(window, &params).map_err(value_error)?;
    let side = match side {
        "both" => Side::Both,
        "left" => Side::Left,
        "right" => Side::Right,
        _ => {
            return Err(PyValueError::new_err(
                "'side' has to be one of: ['both', 'left', 'right']",
            ));
        }
    };
    let spec = Taper {
        max_percentage,
        max_length,
        window,
        sym,
        side,
    };
    let rates = per_trace("sampling_rates", &Some(sampling_rates), arrays.len())?;
    let masks = check_masks(masks, &arrays)?;
    let mviews = mask_views(&masks)?;
    let (list, shortened, seen) = run(
        py,
        &arrays,
        Opts {
            inplace,
            keep_float32,
            addresses: _debug_input_addresses,
            splits: false,
        },
        |i, n| half_length(n, rates[i], &spec).map(|_| ()),
        |i, w| {
            let outcome = match (mviews[i], w.fresh()) {
                (None, Some((src, out))) => taper_into(src, rates[i], &spec, out),
                _ => taper(w.data(), mviews[i], rates[i], &spec),
            };
            outcome.map(|o| o.shortened)
        },
    )?;
    let out = result(py, list, seen)?;
    out.set_item("shortened", shortened.into_pyarray(py))?;
    Ok(out)
}

fn band(
    kind: &str,
    freq: Option<f64>,
    freqmin: Option<f64>,
    freqmax: Option<f64>,
) -> PyResult<Band> {
    let need = |v: Option<f64>, what: &str| {
        v.ok_or_else(|| PyValueError::new_err(format!("filter '{kind}' needs {what}")))
    };
    Ok(match kind {
        "lowpass" => Band::Lowpass(need(freq, "freq")?),
        "highpass" => Band::Highpass(need(freq, "freq")?),
        "bandpass" => Band::Bandpass(need(freqmin, "freqmin")?, need(freqmax, "freqmax")?),
        "bandstop" => Band::Bandstop(need(freqmin, "freqmin")?, need(freqmax, "freqmax")?),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown Butterworth filter '{other}'"
            )));
        }
    })
}

fn corners(c: i64) -> PyResult<usize> {
    usize::try_from(c)
        .map_err(|_| PyValueError::new_err("Filter order must be a nonnegative integer"))
}

/// Filters each array with a Butterworth ``kind`` filter (``"lowpass"``,
/// ``"highpass"`` with ``freq``; ``"bandpass"``, ``"bandstop"`` with
/// ``freqmin``, ``freqmax``; Hz) of order ``corners``, designed for the
/// array's sampling rate, forwards or forwards and backwards
/// (``zerophase``). Outputs are float64. Returns ``{"arrays": [...],
/// "became_highpass": bool array}`` (a bandpass whose upper corner is at or
/// above Nyquist is a highpass, as in ObsPy, which warns).
#[pyfunction]
#[pyo3(signature = (arrays, sampling_rates, kind, *, freq=None, freqmin=None, freqmax=None,
    corners=4, zerophase=false, inplace=false, _debug_input_addresses=false))]
#[allow(clippy::too_many_arguments)]
fn filter_arrays<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    sampling_rates: PyReadonlyArray1<'py, f64>,
    kind: &str,
    freq: Option<f64>,
    freqmin: Option<f64>,
    freqmax: Option<f64>,
    corners: i64,
    zerophase: bool,
    inplace: bool,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let spec = Butterworth {
        band: band(kind, freq, freqmin, freqmax)?,
        corners: self::corners(corners)?,
        zerophase,
    };
    let rates = per_trace("sampling_rates", &Some(sampling_rates), arrays.len())?;
    // Design first, so an invalid frequency fails before any array changes.
    let designs = rates
        .iter()
        .enumerate()
        .map(|(i, &sr)| design(&spec, sr).map_err(|e| value_error(e.at(i))))
        .collect::<PyResult<Vec<_>>>()?;
    let (list, flags, seen) = run(
        py,
        &arrays,
        Opts {
            inplace,
            keep_float32: false,
            addresses: _debug_input_addresses,
            splits: false,
        },
        |_, _| Ok(()),
        |i, w| {
            seis_waveform::filter::apply(&designs[i].sos, w.data(), zerophase);
            Ok(designs[i].became_highpass)
        },
    )?;
    let out = result(py, list, seen)?;
    out.set_item("became_highpass", flags.into_pyarray(py))?;
    Ok(out)
}

/// The second-order sections ``(n, 6)`` of a Butterworth filter as
/// [`filter_arrays`] designs it, and whether a bandpass became a highpass.
#[pyfunction]
#[pyo3(signature = (kind, sampling_rate, *, freq=None, freqmin=None, freqmax=None, corners=4))]
fn butterworth_sos<'py>(
    py: Python<'py>,
    kind: &str,
    sampling_rate: f64,
    freq: Option<f64>,
    freqmin: Option<f64>,
    freqmax: Option<f64>,
    corners: i64,
) -> PyResult<(Bound<'py, numpy::PyArray2<f64>>, bool)> {
    let spec = Butterworth {
        band: band(kind, freq, freqmin, freqmax)?,
        corners: self::corners(corners)?,
        zerophase: false,
    };
    let d = design(&spec, sampling_rate).map_err(value_error)?;
    let n = d.sos.len();
    let a = Array2::from_shape_vec((n, 6), d.sos.into_flattened()).map_err(value_error)?;
    Ok((a.into_pyarray(py), d.became_highpass))
}

/// The window ``window`` of ``m`` points as ``Trace.taper`` evaluates it
/// (for comparison with ``scipy.signal.windows``).
#[pyfunction]
#[pyo3(signature = (window, m, *, sym=true, std=None, p=None, sig=None, beta=None,
    halfcosine=true, sactaper=false))]
#[allow(clippy::too_many_arguments)]
fn window_values<'py>(
    py: Python<'py>,
    window: &str,
    m: i64,
    sym: bool,
    std: Option<f64>,
    p: Option<f64>,
    sig: Option<f64>,
    beta: Option<f64>,
    halfcosine: bool,
    sactaper: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let params = WindowParams {
        std,
        p,
        sig,
        beta,
        halfcosine,
        sactaper,
    };
    let w = Window::from_name(window, &params).map_err(value_error)?;
    let m = usize::try_from(m)
        .ok()
        .filter(|&m| m <= seis_waveform::trim::MAX_SAMPLES)
        .ok_or_else(|| PyValueError::new_err("Window length M must be a non-negative integer"))?;
    Ok(w.values(m, sym).into_pyarray(py))
}

/// ``np.gradient`` (``differentiate``) or ``cumulative_trapezoid`` with
/// ``initial=0`` (``integrate``) of each array with its sample spacing.
#[pyfunction]
#[pyo3(signature = (arrays, deltas, method, *, inplace=false, keep_float32=true,
    _debug_input_addresses=false))]
#[allow(clippy::too_many_arguments)]
fn calculus_arrays<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    deltas: PyReadonlyArray1<'py, f64>,
    method: &str,
    inplace: bool,
    keep_float32: bool,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let deltas = per_trace("deltas", &Some(deltas), arrays.len())?;
    let differentiate = match method {
        "differentiate" => true,
        "integrate" => false,
        other => return Err(PyValueError::new_err(format!("unknown method '{other}'"))),
    };
    let (list, _, seen) = run(
        py,
        &arrays,
        Opts {
            inplace,
            keep_float32,
            addresses: _debug_input_addresses,
            splits: false,
        },
        |_, n| {
            if differentiate {
                calculus::check_differentiate(n)
            } else {
                Ok(())
            }
        },
        |i, w| {
            let d = w.data();
            if differentiate {
                calculus::differentiate(d, deltas[i])
            } else {
                calculus::integrate(d, deltas[i]);
                Ok(())
            }
        },
    )?;
    result(py, list, seen)
}

/// Divides each array by ``|norm|`` (``norms``, one per array) or, without
/// ``norms``, by its largest absolute sample (``Trace.max``); masked
/// samples are skipped. A zero (or fully masked) norm leaves the array as
/// it is. Returns ``{"arrays": [...], "norm": the norm used (NaN where
/// none), "skipped": bool array}``.
#[pyfunction]
#[pyo3(signature = (arrays, *, norms=None, masks=None, inplace=false, keep_float32=true,
    _debug_input_addresses=false))]
fn normalize_arrays<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    norms: Option<PyReadonlyArray1<'py, f64>>,
    masks: Option<Vec<Option<PyReadonlyArray1<'py, bool>>>>,
    inplace: bool,
    keep_float32: bool,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let given = norms.is_some();
    let norms = per_trace("norms", &norms, arrays.len())?;
    let masks = check_masks(masks, &arrays)?;
    let mviews = mask_views(&masks)?;
    let (list, used, seen) = run(
        py,
        &arrays,
        Opts {
            inplace,
            keep_float32,
            addresses: _debug_input_addresses,
            splits: true,
        },
        |_, _| Ok(()),
        |i, w| {
            let mask = mviews[i];
            if mask.is_none()
                && let Some((src, out)) = w.fresh()
            {
                // Read the input once for the norm and once for the output.
                let norm = if given { Some(norms[i]) } else { peak(src) };
                if let Some(n) = norm
                    && n != 0.0
                {
                    normalize_into(src, n, out);
                    return Ok((n, false));
                }
            }
            let d = w.data();
            let norm = match (given, mask) {
                (true, _) => Some(norms[i]),
                (false, None) => peak(d),
                (false, Some(_)) => trace_max(d, mask).map(|m| m.0),
            };
            match norm {
                Some(n) if n != 0.0 => {
                    normalize(d, mask, n);
                    Ok((n, false))
                }
                _ => Ok((norm.unwrap_or(f64::NAN), true)),
            }
        },
    )?;
    let out = result(py, list, seen)?;
    let (n, s): (Vec<f64>, Vec<bool>) = used.into_iter().unzip();
    out.set_item("norm", n.into_pyarray(py))?;
    out.set_item("skipped", s.into_pyarray(py))?;
    Ok(out)
}

/// ``Trace.max()`` of each array (masked samples skipped): the value as
/// float64 and its index (-1 when no sample is unmasked).
#[pyfunction]
#[pyo3(signature = (arrays, *, masks=None))]
#[allow(clippy::type_complexity)]
fn max_arrays<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    masks: Option<Vec<Option<PyReadonlyArray1<'py, bool>>>>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>)> {
    let masks = check_masks(masks, &arrays)?;
    let mviews = mask_views(&masks)?;
    let (_, r, _) = run(
        py,
        &arrays,
        Opts {
            inplace: false,
            keep_float32: false,
            addresses: false,
            splits: true,
        },
        |_, _| Ok(()),
        |i, w| Ok(trace_max(w.data(), mviews[i]).map_or((f64::NAN, -1), |(v, k)| (v, k as i64))),
    )?;
    let (v, k): (Vec<f64>, Vec<i64>) = r.into_iter().unzip();
    Ok((v.into_pyarray(py), k.into_pyarray(py)))
}

fn bound(kind: i64, ns: i64, seconds: f64) -> PyResult<Option<TrimBound>> {
    match kind {
        0 => Ok(None),
        1 => Ok(Some(TrimBound::At(ns))),
        2 => {
            if seconds.is_finite() {
                Ok(Some(TrimBound::Offset(seconds)))
            } else {
                Err(PyValueError::new_err("trim offsets must be finite"))
            }
        }
        _ => Err(PyValueError::new_err(
            "bound kind must be 0 (none), 1 (time) or 2 (offset)",
        )),
    }
}

/// The trim of each trace (``starts`` in ns, ``npts``, ``sampling_rates``,
/// ``masked``: the data is a masked array). Bounds: kind 0 none, 1 the
/// time ``*_ns``, 2 the offset ``*_seconds`` (after the start / before the
/// end). Returns columns ``start`` (ns), ``masked`` and the pieces:
/// ``offsets`` (n + 1), ``kind`` (0 input run ``a..b``, 1 gap of ``a``
/// samples), ``a``, ``b``.
#[pyfunction]
#[pyo3(signature = (starts, npts, sampling_rates, masked, *, start_kind=0, start_ns=0,
    start_seconds=0.0, end_kind=0, end_ns=0, end_seconds=0.0, pad=false,
    nearest_sample=true))]
#[allow(clippy::too_many_arguments)]
fn trim_plans<'py>(
    py: Python<'py>,
    starts: PyReadonlyArray1<'py, i64>,
    npts: PyReadonlyArray1<'py, i64>,
    sampling_rates: PyReadonlyArray1<'py, f64>,
    masked: PyReadonlyArray1<'py, bool>,
    start_kind: i64,
    start_ns: i64,
    start_seconds: f64,
    end_kind: i64,
    end_ns: i64,
    end_seconds: f64,
    pad: bool,
    nearest_sample: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (starts, npts) = (view(&starts, "starts")?, view(&npts, "npts")?);
    let (rates, masked) = (
        view(&sampling_rates, "sampling_rates")?,
        view(&masked, "masked")?,
    );
    let n = starts.len();
    if npts.len() != n || rates.len() != n || masked.len() != n {
        return Err(PyValueError::new_err(
            "starts, npts, sampling_rates and masked differ in length",
        ));
    }
    let spec = TrimSpec {
        start: bound(start_kind, start_ns, start_seconds)?,
        end: bound(end_kind, end_ns, end_seconds)?,
        pad,
        nearest_sample,
    };
    let mut segs = Vec::with_capacity(n);
    for i in 0..n {
        let np =
            usize::try_from(npts[i]).map_err(|_| PyValueError::new_err("npts must be >= 0"))?;
        segs.push((
            Segment {
                start: starts[i],
                npts: np,
                sampling_rate: rates[i],
            },
            masked[i],
        ));
    }
    // A plan is a few operations per trace: not worth the thread pool.
    let plans = segs
        .iter()
        .enumerate()
        .map(|(i, (s, m))| trim_plan(s, *m, &spec).map_err(|e| value_error(e.at(i))))
        .collect::<PyResult<Vec<_>>>()?;
    let (mut start, mut msk, mut offsets) =
        (Vec::with_capacity(n), Vec::with_capacity(n), vec![0i64]);
    let (mut kind, mut a, mut b) = (Vec::new(), Vec::new(), Vec::new());
    for p in &plans {
        start.push(p.start);
        msk.push(p.masked_container);
        for piece in &p.pieces {
            match piece {
                Piece::Src(r) => {
                    kind.push(0i64);
                    a.push(r.start as i64);
                    b.push(r.end as i64);
                }
                Piece::Gap(len) => {
                    kind.push(1);
                    a.push(*len as i64);
                    b.push(0);
                }
            }
        }
        offsets.push(kind.len() as i64);
    }
    let d = PyDict::new(py);
    d.set_item("start", start.into_pyarray(py))?;
    d.set_item("masked", msk.into_pyarray(py))?;
    d.set_item("offsets", offsets.into_pyarray(py))?;
    d.set_item("kind", kind.into_pyarray(py))?;
    d.set_item("a", a.into_pyarray(py))?;
    d.set_item("b", b.into_pyarray(py))?;
    Ok(d)
}

/// A trace array viewed as unsigned integers of its item size.
enum Words<'py> {
    U8(PyReadonlyArray1<'py, u8>),
    U16(PyReadonlyArray1<'py, u16>),
    U32(PyReadonlyArray1<'py, u32>),
    U64(PyReadonlyArray1<'py, u64>),
}

#[derive(Clone, Copy)]
enum WordsView<'a> {
    U8(&'a [u8]),
    U16(&'a [u16]),
    U32(&'a [u32]),
    U64(&'a [u64]),
}

enum WordsOut {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    U64(Vec<u64>),
}

/// The number of samples the pieces make.
fn pieces_len(pieces: &[Piece]) -> usize {
    pieces
        .iter()
        .map(|p| match p {
            Piece::Src(r) => r.len(),
            Piece::Gap(n) => *n,
        })
        .sum()
}

/// The trimmed data in one pass into an output of the exact length.
/// Fills `out` (empty, with room for the pieces) from the pieces.
fn assemble_words<T: Copy>(out: &mut Vec<T>, src: &[T], pieces: &[Piece], gap: T) {
    for p in pieces {
        match p {
            Piece::Src(r) => out.extend_from_slice(&src[r.clone()]),
            Piece::Gap(n) => out.extend(std::iter::repeat_n(gap, *n)),
        }
    }
}

/// Fills `out` (empty, with room for the pieces) with the mask of the pieces.
fn assemble_mask(out: &mut Vec<bool>, mask: Option<&[bool]>, pieces: &[Piece], gap_masked: bool) {
    for p in pieces {
        match p {
            Piece::Src(r) => match mask {
                Some(m) => out.extend_from_slice(&m[r.clone()]),
                None => out.extend(std::iter::repeat_n(false, r.len())),
            },
            Piece::Gap(n) => out.extend(std::iter::repeat_n(gap_masked, *n)),
        }
    }
}

/// Builds each trimmed trace from its pieces (as [`trim_plans`] returns
/// them): input runs are copied from ``arrays[i]`` (``data.view(np.uintN)``,
/// contiguous), gaps repeat ``gaps[i]`` (the gap sample's bits as an
/// unsigned integer). Where ``want_mask[i]`` a mask is built too: the input
/// mask (``masks[i]``, if any) and ``gap_masked`` for gaps. Returns
/// ``(arrays, masks)``; output arrays have the input's unsigned type.
#[pyfunction]
#[pyo3(signature = (arrays, offsets, kind, a, b, gaps, want_mask, *, masks=None, gap_masked=true))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn assemble_arrays<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    offsets: PyReadonlyArray1<'py, i64>,
    kind: PyReadonlyArray1<'py, i64>,
    a: PyReadonlyArray1<'py, i64>,
    b: PyReadonlyArray1<'py, i64>,
    gaps: Vec<u64>,
    want_mask: Vec<bool>,
    masks: Option<Vec<Option<PyReadonlyArray1<'py, bool>>>>,
    gap_masked: bool,
) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyList>)> {
    let n = arrays.len();
    let (offsets, kind) = (view(&offsets, "offsets")?, view(&kind, "kind")?);
    let (av, bv) = (view(&a, "a")?, view(&b, "b")?);
    if offsets.len() != n + 1 || gaps.len() != n || want_mask.len() != n {
        return Err(PyValueError::new_err(
            "offsets, gaps and want_mask must match the arrays",
        ));
    }
    if kind.len() != av.len() || kind.len() != bv.len() {
        return Err(PyValueError::new_err("kind, a and b differ in length"));
    }
    let words: Vec<Words<'py>> = arrays
        .iter()
        .enumerate()
        .map(|(i, obj)| {
            let name = format!("arrays[{i}]");
            let u = untyped(obj, &name)?;
            Ok(if is::<u8>(u) {
                Words::U8(obj.extract()?)
            } else if is::<u16>(u) {
                Words::U16(obj.extract()?)
            } else if is::<u32>(u) {
                Words::U32(obj.extract()?)
            } else if is::<u64>(u) {
                Words::U64(obj.extract()?)
            } else {
                return Err(PyValueError::new_err(format!(
                    "{name} must be viewed as uint8, uint16, uint32 or uint64"
                )));
            })
        })
        .collect::<PyResult<_>>()?;
    let masks = check_masks(masks, &arrays)?;
    let mviews = mask_views(&masks)?;
    let contiguous = |i: usize| PyValueError::new_err(format!("arrays[{i}] must be contiguous"));
    let mut views = Vec::with_capacity(n);
    let mut pieces = Vec::with_capacity(n);
    for (i, w) in words.iter().enumerate() {
        let v = match w {
            Words::U8(x) => WordsView::U8(x.as_slice().map_err(|_| contiguous(i))?),
            Words::U16(x) => WordsView::U16(x.as_slice().map_err(|_| contiguous(i))?),
            Words::U32(x) => WordsView::U32(x.as_slice().map_err(|_| contiguous(i))?),
            Words::U64(x) => WordsView::U64(x.as_slice().map_err(|_| contiguous(i))?),
        };
        let len = match v {
            WordsView::U8(s) => s.len(),
            WordsView::U16(s) => s.len(),
            WordsView::U32(s) => s.len(),
            WordsView::U64(s) => s.len(),
        };
        let (lo, hi) = (offsets[i], offsets[i + 1]);
        if lo < 0 || hi < lo || hi as usize > kind.len() {
            return Err(PyValueError::new_err(
                "offsets must be non-decreasing indices of the pieces",
            ));
        }
        let mut ps = Vec::with_capacity((hi - lo) as usize);
        let mut total = 0usize;
        for k in lo as usize..hi as usize {
            let piece = match kind[k] {
                0 if 0 <= av[k] && av[k] <= bv[k] && bv[k] as usize <= len => {
                    Piece::Src(av[k] as usize..bv[k] as usize)
                }
                1 if av[k] >= 0 => Piece::Gap(av[k] as usize),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "piece {k} is invalid for arrays[{i}]"
                    )));
                }
            };
            total = total.saturating_add(match &piece {
                Piece::Src(r) => r.len(),
                Piece::Gap(g) => *g,
            });
            ps.push(piece);
        }
        if total > seis_waveform::trim::MAX_SAMPLES {
            return Err(PyValueError::new_err(format!(
                "arrays[{i}] would have more than {} samples",
                seis_waveform::trim::MAX_SAMPLES
            )));
        }
        let gap = gaps[i];
        let fits = match v {
            WordsView::U8(_) => gap <= u64::from(u8::MAX),
            WordsView::U16(_) => gap <= u64::from(u16::MAX),
            WordsView::U32(_) => gap <= u64::from(u32::MAX),
            WordsView::U64(_) => true,
        };
        if !fits {
            return Err(PyValueError::new_err(format!(
                "gaps[{i}] does not fit the item size"
            )));
        }
        views.push(v);
        pieces.push(ps);
    }
    let total = pieces.iter().map(|p| pieces_len(p)).sum();
    let in_pool = n > 1 && parallel(py, total)?;
    // The outputs are allocated here, on the calling thread, and filled in
    // the pool: memory the caller frees then returns to the caller's heap,
    // where the next call finds it, not to a pool thread's, which gives
    // it back to the system (a page fault per page when used again).
    let mut outs: Vec<(WordsOut, Option<Vec<bool>>)> = views
        .iter()
        .zip(&pieces)
        .zip(&want_mask)
        .map(|((v, ps), &want)| {
            let len = pieces_len(ps);
            let data = match v {
                WordsView::U8(_) => WordsOut::U8(Vec::with_capacity(len)),
                WordsView::U16(_) => WordsOut::U16(Vec::with_capacity(len)),
                WordsView::U32(_) => WordsOut::U32(Vec::with_capacity(len)),
                WordsView::U64(_) => WordsOut::U64(Vec::with_capacity(len)),
            };
            (data, want.then(|| Vec::with_capacity(len)))
        })
        .collect();
    detach_if(py, in_pool, || {
        let one = |(i, (data, mask)): (usize, &mut (WordsOut, Option<Vec<bool>>))| {
            let (ps, g) = (&pieces[i], gaps[i]);
            match (views[i], data) {
                (WordsView::U8(s), WordsOut::U8(o)) => assemble_words(o, s, ps, g as u8),
                (WordsView::U16(s), WordsOut::U16(o)) => assemble_words(o, s, ps, g as u16),
                (WordsView::U32(s), WordsOut::U32(o)) => assemble_words(o, s, ps, g as u32),
                (WordsView::U64(s), WordsOut::U64(o)) => assemble_words(o, s, ps, g),
                _ => unreachable!("outputs are made of the inputs' word size"),
            }
            if let Some(m) = mask {
                assemble_mask(m, mviews[i], ps, gap_masked);
            }
        };
        if in_pool {
            outs.par_iter_mut().enumerate().for_each(one);
        } else {
            outs.iter_mut().enumerate().for_each(one);
        }
    })?;
    let (data, mask) = (PyList::empty(py), PyList::empty(py));
    for (d, m) in outs {
        match d {
            WordsOut::U8(v) => data.append(v.into_pyarray(py))?,
            WordsOut::U16(v) => data.append(v.into_pyarray(py))?,
            WordsOut::U32(v) => data.append(v.into_pyarray(py))?,
            WordsOut::U64(v) => data.append(v.into_pyarray(py))?,
        }
        match m {
            Some(m) => mask.append(m.into_pyarray(py))?,
            None => mask.append(py.None())?,
        }
    }
    Ok((data, mask))
}

#[allow(clippy::too_many_arguments)]
fn merge_typed<'py, T: Sample + Element + for<'a> FromPyObject<'a, 'py>>(
    py: Python<'py>,
    arrays: &[Bound<'py, PyAny>],
    masks: &[Option<&[bool]>],
    masked: &[bool],
    starts: ArrayView1<i64>,
    rates: ArrayView1<f64>,
    groups: ArrayView1<i64>,
    method: i64,
    fill_kind: &str,
    fill_value: Option<&Bound<'py, PyAny>>,
    interpolation_samples: i64,
    misalignment_threshold: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let arrs: Vec<PyReadonlyArray1<'py, T>> = arrays
        .iter()
        .enumerate()
        .map(|(i, a)| {
            a.extract().map_err(|_| {
                PyValueError::new_err(format!("arrays[{i}] differs in dtype from arrays[0]"))
            })
        })
        .collect::<PyResult<_>>()?;
    let mut slices = Vec::with_capacity(arrs.len());
    for (i, a) in arrs.iter().enumerate() {
        slices.push(
            a.as_slice()
                .map_err(|_| PyValueError::new_err(format!("arrays[{i}] must be contiguous")))?,
        );
    }
    let fill = match fill_kind {
        "masked" => Fill::Masked,
        "latest" => Fill::Latest,
        "interpolate" => Fill::Interpolate,
        "value" => Fill::Value(
            fill_value
                .ok_or_else(|| PyValueError::new_err("fill kind 'value' needs fill_value"))?
                .extract::<T>()
                .map_err(|_| PyValueError::new_err("fill_value does not have the data type"))?,
        ),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown fill kind '{other}'"
            )));
        }
    };
    let spec = MergeSpec {
        method,
        fill,
        interpolation_samples,
        misalignment_threshold,
    };
    let mut traces = Vec::with_capacity(slices.len());
    for i in 0..slices.len() {
        let group =
            usize::try_from(groups[i]).map_err(|_| PyValueError::new_err("groups must be >= 0"))?;
        traces.push(MergeTrace {
            data: slices[i],
            mask: masks[i],
            masked_container: masked[i],
            start: starts[i],
            sampling_rate: rates[i],
            group,
        });
    }
    let merged = detach(py, || merge(&traces, &spec))?.map_err(value_error)?;
    let n = merged.len();
    let (mut source, mut start, mut unchanged) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    let mut several = Vec::with_capacity(n);
    let (data, mask) = (PyList::empty(py), PyList::empty(py));
    for m in merged {
        source.push(m.source as i64);
        start.push(m.start);
        unchanged.push(m.unchanged);
        several.push(m.several);
        data.append(m.data.into_pyarray(py))?;
        match m.mask {
            Some(v) => mask.append(v.into_pyarray(py))?,
            None => mask.append(py.None())?,
        }
    }
    let d = PyDict::new(py);
    d.set_item("source", source.into_pyarray(py))?;
    d.set_item("start", start.into_pyarray(py))?;
    d.set_item("unchanged", unchanged.into_pyarray(py))?;
    d.set_item("several", several.into_pyarray(py))?;
    d.set_item("data", data)?;
    d.set_item("mask", mask)?;
    Ok(d)
}

/// ``Stream.merge`` of traces of one dtype (float64, float32, int64,
/// int32 or int16): ``arrays`` (the data), ``masks`` (``None`` or bool
/// arrays), ``masked`` (the data is a masked array), ``starts`` (ns),
/// ``sampling_rates`` and ``groups`` (rank of the trace id; traces of one
/// id must share sampling rate, dtype and calibration). ``fill_kind`` is
/// ``"masked"``, ``"latest"``, ``"interpolate"`` or ``"value"`` (with
/// ``fill_value``). Returns columns ``source`` (index of the trace whose
/// stats each output takes), ``start`` (ns), ``unchanged`` and lists
/// ``data`` and ``mask`` (``None`` where nothing is masked), in ObsPy's
/// output order.
#[pyfunction]
#[pyo3(signature = (arrays, masks, masked, starts, sampling_rates, groups, *, method=0,
    fill_kind="masked", fill_value=None, interpolation_samples=0,
    misalignment_threshold=0.01))]
#[allow(clippy::too_many_arguments)]
fn merge_arrays<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    masks: Vec<Option<PyReadonlyArray1<'py, bool>>>,
    masked: Vec<bool>,
    starts: PyReadonlyArray1<'py, i64>,
    sampling_rates: PyReadonlyArray1<'py, f64>,
    groups: PyReadonlyArray1<'py, i64>,
    method: i64,
    fill_kind: &str,
    fill_value: Option<Bound<'py, PyAny>>,
    interpolation_samples: i64,
    misalignment_threshold: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let n = arrays.len();
    let masks = check_masks(Some(masks), &arrays)?;
    let mviews = mask_views(&masks)?;
    let (starts, rates, groups) = (
        view(&starts, "starts")?,
        view(&sampling_rates, "sampling_rates")?,
        view(&groups, "groups")?,
    );
    if masked.len() != n || starts.len() != n || rates.len() != n || groups.len() != n {
        return Err(PyValueError::new_err(
            "arrays, masked, starts, sampling_rates and groups differ in length",
        ));
    }
    let Some(first) = arrays.first() else {
        let d = PyDict::new(py);
        for k in ["source", "start"] {
            d.set_item(k, Vec::<i64>::new().into_pyarray(py))?;
        }
        d.set_item("unchanged", Vec::<bool>::new().into_pyarray(py))?;
        d.set_item("several", Vec::<bool>::new().into_pyarray(py))?;
        d.set_item("data", PyList::empty(py))?;
        d.set_item("mask", PyList::empty(py))?;
        return Ok(d);
    };
    let u = untyped(first, "arrays[0]")?;
    let fv = fill_value.as_ref();
    let args = (&mviews[..], &masked[..], starts, rates, groups);
    macro_rules! go {
        ($t:ty) => {
            merge_typed::<$t>(
                py,
                &arrays,
                args.0,
                args.1,
                args.2,
                args.3,
                args.4,
                method,
                fill_kind,
                fv,
                interpolation_samples,
                misalignment_threshold,
            )
        };
    }
    if is::<f64>(u) {
        go!(f64)
    } else if is::<f32>(u) {
        go!(f32)
    } else if is::<i64>(u) {
        go!(i64)
    } else if is::<i32>(u) {
        go!(i32)
    } else if is::<i16>(u) {
        go!(i16)
    } else {
        Err(dtype_error("arrays[0]", u.dtype()))
    }
}

/// The ``seis._seis.waveform`` module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(detrend_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(taper_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(filter_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(butterworth_sos, m)?)?;
    m.add_function(wrap_pyfunction!(window_values, m)?)?;
    m.add_function(wrap_pyfunction!(calculus_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(max_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(trim_plans, m)?)?;
    m.add_function(wrap_pyfunction!(assemble_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(threads, m)?)?;
    m.add_function(wrap_pyfunction!(merge_arrays, m)?)?;
    Ok(())
}
