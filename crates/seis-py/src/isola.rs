//! Bindings of the ISOLA moment-tensor inversion (``seis._seis.isola``,
//! crate ``seis-isola``).
//!
//! ``moment_tensors`` inverts one event. The records (``data``, station x
//! 3 x time), weights (station x 3), bands (``freqmin``, ``freqmax``
//! per station), ``distance`` and ``noise`` are float64 arrays read as
//! views without a copy. ``elementary`` is either a float64 array (trial
//! source, station, 3, 6, time), also a view, or a callable
//! ``elementary(start, stop)`` returning that array for trial sources
//! ``start..stop``: the search then streams ``chunk_points`` trial
//! sources at a time and never holds them all (the callable runs with the
//! GIL, the search without). Parameters are keyword arguments
//! (``**params``); those left ``None`` take the Rust defaults
//! (``DEFAULTS``), and ``check_params(**params)`` checks them without
//! data. Trial sources run in parallel on seis's pool; results do not
//! depend on the number of threads. The outputs are Rust arrays moved
//! into numpy.

use numpy::PyReadonlyArray;
use numpy::ndarray::{Array2, ArrayView5, Ix1, Ix2, Ix3, Ix5};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seis_isola::driver::{
    CORRELATION_SAMPLES, MAX_BOOTSTRAP, MAX_CELLS, MAX_KEPT, MAX_RECORD, MAX_SAMPLES, MAX_SHIFTS,
    WINDOW_SAMPLES,
};
use seis_isola::{
    Arrays, Elementary, Inputs, IsolaError, Kind, Mode, Motion, Output, Params, Replicates, run,
};

use crate::common::settings::{Setting, apply, choice, choice_name, dump};
use crate::common::{
    Addresses, Columns, array_arg, detach, functions, settings, value_error, view,
};

macro_rules! named {
    ($wrap:ident, $ty:ty, $options:expr) => {
        #[derive(Clone)]
        struct $wrap($ty);
        impl From<$ty> for $wrap {
            fn from(v: $ty) -> Self {
                Self(v)
            }
        }
        impl From<$wrap> for $ty {
            fn from(v: $wrap) -> Self {
                v.0
            }
        }
        impl Setting for $wrap {
            fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
                choice(value, name, $options).map(Self)
            }
            fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                choice_name(&self.0, $options).to_string().put(py)
            }
        }
    };
}

const MODES: &[(&str, Mode)] = &[
    ("full", Mode::Full),
    ("deviatoric", Mode::Deviatoric),
    ("double_couple", Mode::DoubleCouple),
    ("fixed", Mode::Fixed),
];
const MOTIONS: &[(&str, Motion)] = &[
    ("displacement", Motion::Displacement),
    ("velocity", Motion::Velocity),
];
const COVARIANCES: &[(&str, Kind)] = &[
    ("none", Kind::None),
    ("exponential", Kind::Exponential),
    ("toeplitz", Kind::Toeplitz),
    ("nonstationary", Kind::Nonstationary),
    ("noise", Kind::Noise),
];

named!(ModeName, Mode, MODES);
named!(MotionName, Motion, MOTIONS);
named!(CovarianceName, Kind, COVARIANCES);

settings! { Params {
    mode as ModeName, mechanism, motion as MotionName,
    time_shift_min, time_shift_max, time_shift_step,
    covariance as CovarianceName, data_variance, correlation_time, moving_window,
    regularization, covariance_iterations, n_samples, n_bootstrap, n_best, jackknife, seed,
    legacy_isola,
} }

/// The parameters from the keywords, validated.
fn params(params: Option<&Bound<'_, PyDict>>, function: &str) -> PyResult<Params> {
    let mut p = Params::default();
    apply(&mut p, params, function)?;
    p.validate().map_err(value_error)?;
    Ok(p)
}

/// Check the keyword parameters without data: ``TypeError`` for an
/// unknown name, ``ValueError`` for a bad value.
#[pyfunction]
#[pyo3(signature = (**params))]
fn check_params(params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    self::params(params, "check_params").map(drop)
}

/// Trial sources from a Python callable ``f(start, stop)``.
struct Callable {
    f: Py<PyAny>,
    n: usize,
    chunk: usize,
    addresses: Option<Vec<usize>>,
}

impl Elementary for Callable {
    fn n_points(&self) -> usize {
        self.n
    }
    fn chunk_points(&self) -> usize {
        self.chunk
    }
    fn chunk(
        &mut self,
        start: usize,
        stop: usize,
        f: &mut (dyn FnMut(ArrayView5<'_, f64>) -> seis_isola::Result<()> + Send),
    ) -> seis_isola::Result<()> {
        Python::attach(|py| {
            let fail =
                |e: PyErr| IsolaError::invalid(format!("elementary({start}, {stop}) failed: {e}"));
            let obj = self.f.bind(py).call1((start, stop)).map_err(fail)?;
            let arr: PyReadonlyArray<'_, f64, Ix5> =
                array_arg(&obj, "the elementary seismograms").map_err(fail)?;
            let v = view(&arr, "the elementary seismograms").map_err(fail)?;
            if let Some(a) = &mut self.addresses {
                a.push(v.as_ptr() as usize);
            }
            py.detach(|| f(v))
        })
    }
}

fn replicates<'py>(py: Python<'py>, r: Replicates, first: &str) -> PyResult<Bound<'py, PyDict>> {
    let n = r.tensor.len();
    let tensor = Array2::from_shape_vec((n, 6), r.tensor.into_iter().flatten().collect())
        .map_err(value_error)?;
    let as_i64 = |v: Vec<usize>| v.into_iter().map(|x| x as i64).collect::<Vec<i64>>();
    let cols = Columns::new(py);
    cols.put(first, as_i64(r.replicate))?
        .put("point", as_i64(r.point))?
        .put("shift", as_i64(r.shift))?
        .put_array("tensor", tensor)?
        .put("correlation", r.correlation)?
        .put("variance_reduction", r.variance_reduction)?;
    Ok(cols.into_dict())
}

fn output<'py>(py: Python<'py>, o: Output) -> PyResult<Bound<'py, PyDict>> {
    let cols = Columns::new(py);
    cols.put("shifts", o.shifts)?
        .put_array("coefficients", o.coefficients)?
        .put_array("tensor", o.tensor)?
        .put_array("correlation", o.correlation)?
        .put_array("variance_reduction", o.variance_reduction)?
        .put_array("condition_number", o.condition_number)?
        .put_array("constrained", o.constrained)?
        .put_array("probability", o.probability)?
        .put(
            "point_shift",
            o.point_shift
                .into_iter()
                .map(|x| x as i64)
                .collect::<Vec<i64>>(),
        )?
        .put_value("best_point", o.best_point)?
        .put_value("best_shift", o.best_shift)?
        .put_value("variance_reduction_cd", o.variance_reduction_cd)?
        .put_array("model_covariance", o.model_covariance)?
        .put_array("data", o.data)?
        .put_array("synthetic", o.synthetic)?
        .put_array("station_variance_reduction", o.station_variance_reduction)?
        .put_value("data_variance", o.data_variance)?
        .put_array("noise_variance", o.noise_variance)?
        .put_value("passes", o.passes)?
        .put_value("samples", replicates(py, o.samples, "replicate")?)?
        .put_value("bootstrap", replicates(py, o.bootstrap, "replicate")?)?
        .put_value("jackknife", replicates(py, o.jackknife, "station")?)?;
    Ok(cols.into_dict())
}

/// Invert one event: returns a dict of the space-time grid (``shifts``
/// s; ``coefficients``, ``tensor`` per trial source, shift and 6;
/// ``correlation``, ``variance_reduction``, ``condition_number``,
/// ``constrained``, ``probability`` per trial source and shift;
/// ``point_shift`` per trial source), the best solution (``best_point``,
/// ``best_shift``, ``variance_reduction_cd``, ``model_covariance``,
/// ``data``, ``synthetic``, ``station_variance_reduction``,
/// ``data_variance``, ``noise_variance``, ``passes``) and dicts of
/// ``samples``, ``bootstrap`` and ``jackknife`` solutions.
#[pyfunction]
#[pyo3(signature = (
    data, elementary, weights, freqmin, freqmax, sampling_rate, *, distance=None,
    noise=None, n_points=None, chunk_points=None, _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn moment_tensors<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    elementary: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    freqmin: &Bound<'py, PyAny>,
    freqmax: &Bound<'py, PyAny>,
    sampling_rate: f64,
    distance: Option<&Bound<'py, PyAny>>,
    noise: Option<&Bound<'py, PyAny>>,
    n_points: Option<usize>,
    chunk_points: Option<usize>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, "moment_tensors")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let data: PyReadonlyArray<'_, f64, Ix3> = array_arg(data, "data")?;
    let weights: PyReadonlyArray<'_, f64, Ix2> = array_arg(weights, "weights")?;
    let fmin: PyReadonlyArray<'_, f64, Ix1> = array_arg(freqmin, "freqmin")?;
    let fmax: PyReadonlyArray<'_, f64, Ix1> = array_arg(freqmax, "freqmax")?;
    let distance: Option<PyReadonlyArray<'_, f64, Ix1>> =
        distance.map(|d| array_arg(d, "distance")).transpose()?;
    let noise: Option<PyReadonlyArray<'_, f64, Ix3>> =
        noise.map(|z| array_arg(z, "noise")).transpose()?;
    let inputs = Inputs {
        data: a.view(&data, "data")?,
        weights: a.view(&weights, "weights")?,
        freq_min: a.view(&fmin, "freqmin")?,
        freq_max: a.view(&fmax, "freqmax")?,
        distance: a.view_opt(&distance, "distance")?,
        noise: a.view_opt(&noise, "noise")?,
        sampling_rate,
    };
    let out = if elementary.is_callable() {
        let n = n_points
            .ok_or_else(|| value_error("n_points is needed when elementary is a callable"))?;
        let mut source = Callable {
            f: elementary.clone().unbind(),
            n,
            chunk: chunk_points.unwrap_or(n).max(1),
            addresses: _debug_input_addresses.then(Vec::new),
        };
        let out = detach(py, || run(&inputs, &mut source, &p))?;
        if let Some(addrs) = source.addresses {
            for (i, x) in addrs.into_iter().enumerate() {
                a.record(&format!("elementary[{i}]"), x as *const f64);
            }
        }
        out
    } else {
        let g: PyReadonlyArray<'_, f64, Ix5> = array_arg(elementary, "elementary")?;
        let gv = a.view(&g, "elementary")?;
        detach(py, || run(&inputs, &mut Arrays(gv), &p))?
    }
    .map_err(value_error)?;
    let dict = output(py, out)?;
    a.attach(&dict)?;
    Ok(dict)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; moment_tensors, check_params);
    let py = m.py();
    m.add("DEFAULTS", dump(py, &Params::default())?)?;
    let limits = PyDict::new(py);
    limits.set_item("max_cells", MAX_CELLS)?;
    limits.set_item("max_shifts", MAX_SHIFTS)?;
    limits.set_item("max_samples", MAX_SAMPLES)?;
    limits.set_item("max_bootstrap", MAX_BOOTSTRAP)?;
    limits.set_item("max_kept", MAX_KEPT)?;
    limits.set_item("max_record", MAX_RECORD)?;
    m.add("LIMITS", limits)?;
    m.add("CORRELATION_SAMPLES", CORRELATION_SAMPLES)?;
    m.add("WINDOW_SAMPLES", WINDOW_SAMPLES)?;
    Ok(())
}
