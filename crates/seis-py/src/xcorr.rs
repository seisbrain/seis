//! Bindings of the cross-correlation differential times
//! (``seis._seis.xcorr``, crate ``seis-xcorr``).
//!
//! Traces are a sequence of 1-D float64 numpy arrays (any lengths),
//! borrowed without a copy when contiguous (``common::traces``);
//! ``sampling_rate`` holds one rate (Hz) per trace. The rows are four
//! arrays of one shape, 1-D (one component) or 2-D (rows, components):
//! ``trace_1``/``trace_2`` (int64 trace positions, -1 for none) and
//! ``index_1``/``index_2`` (float64 pick positions in samples), all read
//! as views. Parameters are keyword arguments (``**params``); those left
//! ``None`` take the Rust defaults (``DEFAULTS``), and ``check_params``
//! checks them without data. Rows run in parallel on seis's pool; results
//! do not depend on the number of threads. Outputs are Rust vectors moved
//! into numpy.
//!
//! ``cluster`` clusters traces by similarity and walks the dendrogram
//! (``seis_xcorr::align``): the same traces and rates (one rate shared by
//! all) and their start times (float64 s on any common origin), with its
//! own parameters (``CLUSTER_DEFAULTS``, ``check_cluster_params``).
//!
//! ``subspace_statistic``, ``subspace_peaks`` and ``subspace_maxima`` are the
//! statistic of subspace detectors (``seis_xcorr::subspace``) over a record,
//! ``data`` (float64, a row per channel), and what is kept of a long one:
//! ``basis`` (float64) holds the orthonormal waveforms of all detectors
//! (waveform, channel, sample), those of detector ``i`` from ``offsets[i]``
//! (int64) to before ``offsets[i + 1]``.

use numpy::ndarray::{Array2, ArrayView2, Axis, Ix1, Ix2, Ix3, IxDyn};
use numpy::{Element, IntoPyArray, PyArray2, PyReadonlyArrayDyn};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seis_xcorr::align::{self as alignment, MAX_TRACES, PAIR_STATUS};
use seis_xcorr::linkage::Method as Linkage;
use seis_xcorr::subspace::Detectors;
use seis_xcorr::{Combine, MAX_ROWS, Params, Rows, STATUS};

use crate::common::settings::{Setting, apply, dump, expected};
use crate::common::traces::Traces;
use crate::common::{
    Addresses, array_arg, columns, count, detach, functions, settings, slice, value_error, view,
};

/// [`Combine`] by name.
struct CombineName(Combine);

impl From<Combine> for CombineName {
    fn from(c: Combine) -> Self {
        Self(c)
    }
}

impl From<CombineName> for Combine {
    fn from(c: CombineName) -> Self {
        c.0
    }
}

impl Setting for CombineName {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let text: String = value
            .extract()
            .map_err(|_| expected(name, "a str", value))?;
        Combine::from_name(&text).map(Self).map_err(value_error)
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.name().to_string().put(py)
    }
}

settings! { Params {
    pre, post, max_lag, combine as CombineName, allow_negative,
} }

/// The parameters from the keywords of `function` (``None``: the default),
/// checked.
fn params(params: Option<&Bound<'_, PyDict>>, function: &str) -> PyResult<Params> {
    let mut p = Params::default();
    apply(&mut p, params, function)?;
    p.validate().map_err(value_error)?;
    Ok(p)
}

/// Check the keyword parameters of ``measure`` without data: ``TypeError``
/// for an unknown name, ``ValueError`` for a bad value.
#[pyfunction]
#[pyo3(signature = (**params))]
fn check_params(params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    self::params(params, "check_params").map(drop)
}

/// A 1-D or 2-D array argument, read as a 2-D view (a 1-D one as one
/// column), recording its address.
fn rows_view<'a, T: Element>(
    array: &'a PyReadonlyArrayDyn<'_, T>,
    a: &mut Addresses,
    name: &str,
) -> PyResult<ArrayView2<'a, T>> {
    let v = a.view(array, name)?;
    match v.ndim() {
        1 => Ok(v
            .into_dimensionality::<Ix1>()
            .map_err(value_error)?
            .insert_axis(Axis(1))),
        2 => v.into_dimensionality::<Ix2>().map_err(value_error),
        d => Err(value_error(format!(
            "{name}: must be 1-D or 2-D, got {d}-D"
        ))),
    }
}

/// The differential times of pairs of picks measured by cross-correlation
/// (see the crate ``seis-xcorr``). Returns a dict of ``lag`` (s, the time
/// to add to pick 2 to align it with pick 1), ``dt`` (s,
/// ``travel_time_1 - travel_time_2 - lag``; travel times 0 when not
/// given), ``cc`` (the peak coefficient), ``status`` (``STATUS``),
/// ``n_components`` and ``component`` (int64), one value per row; NaN (or
/// -1) where ``status`` is not 0. With ``_debug_input_addresses``, also
/// ``_input_addresses``, the data addresses Rust read.
#[pyfunction]
#[pyo3(signature = (
    traces, sampling_rate, trace_1, index_1, trace_2, index_2,
    travel_time_1=None, travel_time_2=None, _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn measure<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    trace_1: &Bound<'py, PyAny>,
    index_1: &Bound<'py, PyAny>,
    trace_2: &Bound<'py, PyAny>,
    index_2: &Bound<'py, PyAny>,
    travel_time_1: Option<&Bound<'py, PyAny>>,
    travel_time_2: Option<&Bound<'py, PyAny>>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, "measure")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let data = t.data(&mut a, "traces")?;
    let (t1, i1, t2, i2) = (
        array_arg::<i64, IxDyn>(trace_1, "trace_1")?,
        array_arg::<f64, IxDyn>(index_1, "index_1")?,
        array_arg::<i64, IxDyn>(trace_2, "trace_2")?,
        array_arg::<f64, IxDyn>(index_2, "index_2")?,
    );
    let tt = |obj: Option<&Bound<'py, PyAny>>, name: &str| {
        obj.filter(|o| !o.is_none())
            .map(|o| array_arg::<f64, Ix1>(o, name))
            .transpose()
    };
    let (tt1, tt2) = (
        tt(travel_time_1, "travel_time_1")?,
        tt(travel_time_2, "travel_time_2")?,
    );
    let rows = Rows {
        trace_1: rows_view(&t1, &mut a, "trace_1")?,
        index_1: rows_view(&i1, &mut a, "index_1")?,
        trace_2: rows_view(&t2, &mut a, "trace_2")?,
        index_2: rows_view(&i2, &mut a, "index_2")?,
        travel_time_1: a.view_opt(&tt1, "travel_time_1")?,
        travel_time_2: a.view_opt(&tt2, "travel_time_2")?,
    };
    let rates = t.rates(&mut a)?;
    let m = detach(py, || seis_xcorr::measure(&data, rates, &rows, &p))?.map_err(value_error)?;
    let out = columns!(py, m; lag, dt, cc, status, n_components, component).into_dict();
    a.attach(&out)?;
    Ok(out)
}

/// [`Linkage`] by name.
struct LinkageName(Linkage);

impl From<Linkage> for LinkageName {
    fn from(l: Linkage) -> Self {
        Self(l)
    }
}

impl From<LinkageName> for Linkage {
    fn from(l: LinkageName) -> Self {
        l.0
    }
}

impl Setting for LinkageName {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let text: String = value
            .extract()
            .map_err(|_| expected(name, "a str", value))?;
        Linkage::from_name(&text).map(Self).map_err(value_error)
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.name().to_string().put(py)
    }
}

settings! { alignment::Params {
    max_lag, linkage as LinkageName, min_cc,
} }

/// The parameters of ``cluster`` from the keywords of `function`, checked.
fn cluster_params(
    params: Option<&Bound<'_, PyDict>>,
    function: &str,
) -> PyResult<alignment::Params> {
    let mut p = alignment::Params::default();
    apply(&mut p, params, function)?;
    p.validate().map_err(value_error)?;
    Ok(p)
}

/// Check the keyword parameters of ``cluster`` without data: ``TypeError``
/// for an unknown name, ``ValueError`` for a bad value.
#[pyfunction]
#[pyo3(signature = (**params))]
fn check_cluster_params(params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    cluster_params(params, "check_cluster_params").map(drop)
}

/// Cluster traces by similarity and walk the dendrogram (see
/// ``seis_xcorr::align``: ``cluster``, then ``align`` along it). Returns a
/// dict of ``cluster`` (int64), ``shift`` (s, to add to each start time to
/// line the traces up) and ``stack_cc``, one value per trace; ``cc``,
/// ``lag`` (s, the delay of trace j behind trace i, positive when j
/// arrives later: the sign of the differential times) and ``status``
/// (``CLUSTER_STATUS``), one per pair in SciPy's condensed order; and
/// ``linkage``, the (n - 1, 4) SciPy linkage matrix on ``1 - cc``. With
/// ``_debug_input_addresses``, also ``_input_addresses``.
#[pyfunction]
#[pyo3(signature = (traces, sampling_rate, starttime, _debug_input_addresses=false, **params))]
fn cluster<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    starttime: &Bound<'py, PyAny>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = cluster_params(params, "cluster")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let t = Traces::new(traces, sampling_rate, "data")?;
    let data = t.data(&mut a, "data")?;
    let start = array_arg::<f64, Ix1>(starttime, "starttime")?;
    let start = a.view(&start, "starttime")?;
    // (Checked before a strided array is copied: its length is bounded.)
    if start.len() != data.len() {
        return Err(value_error(format!(
            "starttime has {} values but there are {} traces",
            start.len(),
            data.len()
        )));
    }
    let (rates, start) = (
        slice(t.rates(&mut a)?, "sampling_rate")?,
        slice(start, "starttime")?,
    );
    let (clustering, out) = detach(py, || {
        let c = alignment::cluster(&data, &rates, &start, &p)?;
        let a = alignment::align(&data, &rates, &start, &c.pairs, &c.linkage, &p)?;
        Ok::<_, seis_xcorr::error::XcorrError>((c, a))
    })?
    .map_err(value_error)?;
    let rows: Vec<f64> = clustering
        .linkage
        .iter()
        .flat_map(|m| [m.a as f64, m.b as f64, m.distance, m.count as f64])
        .collect();
    let linkage =
        Array2::from_shape_vec((clustering.linkage.len(), 4), rows).map_err(value_error)?;
    let c = columns!(py, out; shift, cluster, stack_cc);
    columns!(into c, clustering.pairs; cc, lag, status);
    c.put_array("linkage", linkage)?;
    let dict = c.into_dict();
    a.attach(&dict)?;
    Ok(dict)
}

/// `work` on the detectors of `basis` and `offsets` and the record `data`,
/// without the GIL.
fn subspace<T: Send>(
    data: &Bound<'_, PyAny>,
    basis: &Bound<'_, PyAny>,
    offsets: &Bound<'_, PyAny>,
    work: impl FnOnce(&Detectors<'_>, ArrayView2<'_, f64>) -> seis_xcorr::Result<T> + Send,
) -> PyResult<T> {
    let py = data.py();
    let (data, basis, offsets) = (
        array_arg::<f64, Ix2>(data, "data")?,
        array_arg::<f64, Ix3>(basis, "basis")?,
        array_arg::<i64, Ix1>(offsets, "offsets")?,
    );
    let (data, basis, offsets) = (
        view(&data, "data")?,
        view(&basis, "basis")?,
        view(&offsets, "offsets")?,
    );
    crate::common::offsets("offsets", offsets, basis.shape()[0], MAX_ROWS)?;
    let offsets: Vec<usize> = offsets.iter().map(|&o| o as usize).collect();
    detach(py, || work(&Detectors::new(basis, &offsets)?, data))?.map_err(value_error)
}

/// The statistic of each detector (a row) with the window at each sample of
/// ``data``.
#[pyfunction]
fn subspace_statistic<'py>(
    data: &Bound<'py, PyAny>,
    basis: &Bound<'py, PyAny>,
    offsets: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let out = subspace(data, basis, offsets, |d, x| d.statistic(x))?;
    Ok(out.into_pyarray(data.py()))
}

/// The largest statistic of each detector (a row) in each ``bin`` samples.
#[pyfunction]
fn subspace_maxima<'py>(
    data: &Bound<'py, PyAny>,
    basis: &Bound<'py, PyAny>,
    offsets: &Bound<'py, PyAny>,
    bin: i64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let bin = count("bin", bin)?;
    let out = subspace(data, basis, offsets, |d, x| d.maxima(x, bin))?;
    Ok(out.into_pyarray(data.py()))
}

/// The peaks of the statistic of each detector from its value of
/// ``thresholds`` on: a dict of ``detector``, ``index`` (the first sample of
/// the window) and ``statistic``.
#[pyfunction]
fn subspace_peaks<'py>(
    data: &Bound<'py, PyAny>,
    basis: &Bound<'py, PyAny>,
    offsets: &Bound<'py, PyAny>,
    thresholds: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let thresholds = array_arg::<f64, Ix1>(thresholds, "thresholds")?;
    let thresholds = slice(view(&thresholds, "thresholds")?, "thresholds")?;
    let out = subspace(data, basis, offsets, |d, x| d.peaks(x, &thresholds))?;
    Ok(columns!(data.py(), out; detector, index, statistic).into_dict())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; measure, check_params, cluster, check_cluster_params);
    functions!(m; subspace_statistic, subspace_maxima, subspace_peaks);
    let py = m.py();
    m.add("DEFAULTS", dump(py, &Params::default())?)?;
    let status = PyDict::new(py);
    for (code, meaning) in STATUS {
        status.set_item(code as i64, meaning)?;
    }
    m.add("STATUS", status)?;
    let limits = PyDict::new(py);
    limits.set_item("max_rows", MAX_ROWS)?;
    m.add("LIMITS", limits)?;
    m.add("CLUSTER_DEFAULTS", dump(py, &alignment::Params::default())?)?;
    let status = PyDict::new(py);
    for (code, meaning) in PAIR_STATUS {
        status.set_item(code as i64, meaning)?;
    }
    m.add("CLUSTER_STATUS", status)?;
    let limits = PyDict::new(py);
    limits.set_item("max_traces", MAX_TRACES)?;
    m.add("CLUSTER_LIMITS", limits)?;
    Ok(())
}
