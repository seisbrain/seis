//! Bindings of the cross-correlation differential times
//! (``aseis._aseis.xcorr``, crate ``aseis-xcorr``).
//!
//! Traces are a sequence of 1-D float64 numpy arrays (any lengths),
//! borrowed without a copy when contiguous (``common::traces``);
//! ``sampling_rate`` holds one rate (Hz) per trace. The rows are four
//! arrays of one shape, 1-D (one component) or 2-D (rows, components):
//! ``trace_1``/``trace_2`` (int64 trace positions, -1 for none) and
//! ``index_1``/``index_2`` (float64 pick positions in samples), all read
//! as views. Parameters are keyword arguments (``**params``); those left
//! ``None`` take the Rust defaults (``DEFAULTS``), and ``check_params``
//! checks them without data. Rows run in parallel on aseis's pool; results
//! do not depend on the number of threads. Outputs are Rust vectors moved
//! into numpy.

use aseis_xcorr::{Combine, MAX_ROWS, MAX_SAMPLES, Params, Rows, STATUS};
use numpy::ndarray::{ArrayView2, Axis, Ix1, Ix2, IxDyn};
use numpy::{Element, PyReadonlyArrayDyn};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::common::settings::{Setting, apply, dump, expected};
use crate::common::traces::Traces;
use crate::common::{Addresses, array_arg, columns, detach, functions, settings, value_error};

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
        Combine::from_name(&text)
            .map(Self)
            .map_err(|e| value_error(format!("{name}: {e}")))
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.name().to_string().put(py)
    }
}

settings! { Params {
    pre, post, max_lag, freqmin, freqmax, corners, zerophase, padding,
    combine as CombineName, allow_negative,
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
        d => Err(value_error(format!("{name} must be 1-D or 2-D, not {d}-D"))),
    }
}

/// The differential times of pairs of picks measured by cross-correlation
/// (see the crate ``aseis-xcorr``). Returns a dict of ``lag`` (s, the time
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
    let rates = numpy::ndarray::ArrayView1::from(&t.rates[..]);
    let m = detach(py, || aseis_xcorr::measure(&data, rates, &rows, &p))?.map_err(value_error)?;
    let out = columns!(py, m; lag, dt, cc, status, n_components, component).into_dict();
    a.attach(&out)?;
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; measure, check_params);
    let py = m.py();
    m.add("DEFAULTS", dump(py, &Params::default())?)?;
    let status = PyDict::new(py);
    for (code, meaning) in STATUS {
        status.set_item(code as i64, meaning)?;
    }
    m.add("STATUS", status)?;
    let limits = PyDict::new(py);
    limits.set_item("max_rows", MAX_ROWS)?;
    limits.set_item("max_samples", MAX_SAMPLES)?;
    m.add("LIMITS", limits)?;
    Ok(())
}
