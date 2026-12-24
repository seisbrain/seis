//! Bindings of the ISOLA moment-tensor inversion (``seis._seis.isola``,
//! crate ``seis-isola``).
//!
//! ``moment_tensors`` inverts one event. The records (``data``, station x
//! 3 x time), weights (station x 3), bands (``freqmin``, ``freqmax``
//! per station), ``distance`` and ``noise`` are float64 arrays read as
//! views without a copy. ``elementary`` is a callable
//! ``elementary(start, stop)`` returning a float64 array (trial source,
//! station, 3, 6, time), also read as a view, for trial sources
//! ``start..stop``: the search streams ``chunk_points`` of the ``n_points``
//! at a time and never holds them all (the callable runs with the GIL, the
//! search without). Parameters are keyword arguments (``**params``); those
//! left ``None`` take the Rust defaults (``DEFAULTS``), and
//! ``check_params(**params)`` checks them without data, with those that only
//! the Python layer uses. Trial sources
//! run in parallel on seis's pool; results do not depend on the number of
//! threads. The outputs are Rust arrays moved into numpy.

use numpy::PyReadonlyArray;
use numpy::ndarray::{Array2, ArrayView5, Ix1, Ix2, Ix3, Ix5};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seis_check::{finite, positive};
use seis_isola::{
    Elementary, Inputs, IsolaError, Kind, Mode, Motion, Output, Params, Solutions, run,
};

use crate::common::settings::{
    Setting, Settings, apply, apply_with, choice, choice_name, dump, skip_none, unexpected_keyword,
};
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
    mode as ModeName, mechanism, time_shift, time_shift_step,
    covariance as CovarianceName, data_variance, correlation_time, moving_window,
    regularization, covariance_iterations, n_samples, n_bootstrap, seed,
    motion as MotionName, legacy_isola,
} }

/// The settings that are not in ``DEFAULTS``: the records say the first,
/// and ``legacy`` alone sets the second.
const HIDDEN: [&str; 2] = ["motion", "legacy_isola"];

/// The source time function of the elementary seismograms.
const SHAPES: &[(&str, Shape)] = &[
    ("step", Shape::Step),
    ("triangle", Shape::Triangle),
    ("boxcar", Shape::Boxcar),
];

#[derive(Debug, Clone, Copy, PartialEq)]
enum Shape {
    Step,
    Triangle,
    Boxcar,
}

named!(ShapeName, Shape, SHAPES);

/// The parameters of what Python prepares: the trial positions, the noise
/// and the elementary seismograms.
struct Prepared {
    /// m between the trial positions.
    horizontal_spacing: f64,
    /// s before the origin time; four windows if `None`.
    noise_length: Option<f64>,
    source_time_function: Shape,
    /// s, of a triangle or boxcar.
    source_duration: Option<f64>,
    /// The elevation (m) of the model's top; each station's ground if `None`.
    datum: Option<f64>,
    /// m below the model's top; each sensor's if `None`.
    receiver_depth: Option<f64>,
}

settings! { Prepared {
    horizontal_spacing, noise_length, source_time_function as ShapeName, source_duration,
    datum, receiver_depth,
} }

const PREPARED: Prepared = Prepared {
    horizontal_spacing: 1000.0,
    noise_length: None,
    source_time_function: Shape::Step,
    source_duration: None,
    datum: None,
    receiver_depth: None,
};

impl Prepared {
    fn validate(&self) -> PyResult<()> {
        positive("horizontal_spacing", self.horizontal_spacing).map_err(value_error)?;
        if let Some(v) = self.noise_length {
            positive("noise_length", v).map_err(value_error)?;
        }
        if let Some(d) = self.source_duration {
            positive("source_duration", d).map_err(value_error)?;
        }
        if (self.source_time_function == Shape::Step) != self.source_duration.is_none() {
            return Err(value_error(
                "source_duration: a triangle or boxcar needs one, a step has none",
            ));
        }
        for (name, value) in [
            ("datum", self.datum),
            ("receiver_depth", self.receiver_depth),
        ] {
            if let Some(v) = value {
                finite(name, v).map_err(value_error)?;
            }
        }
        Ok(())
    }
}

/// Check the parameters of the inversion and of what Python prepares
/// without data: ``TypeError`` for an unknown name,
/// ``ValueError`` for a bad value.
#[pyfunction]
#[pyo3(signature = (**params))]
fn check_params(params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    let (mut p, mut g) = (Params::default(), PREPARED);
    apply_with(
        params,
        skip_none(
            |name| Params::NAMES.contains(&name) || Prepared::NAMES.contains(&name),
            |name, v| Ok(p.set(name, v)? || g.set(name, v)?),
        ),
        |name| unexpected_keyword("check_params", name),
    )?;
    p.validate().map_err(value_error)?;
    g.validate()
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

fn solutions<'py>(py: Python<'py>, r: Solutions) -> PyResult<Bound<'py, PyDict>> {
    let n = r.tensor.len();
    let tensor = Array2::from_shape_vec((n, 6), r.tensor.into_iter().flatten().collect())
        .map_err(value_error)?;
    let as_i64 = |v: Vec<usize>| v.into_iter().map(|x| x as i64).collect::<Vec<i64>>();
    let cols = Columns::new(py);
    cols.put("point", as_i64(r.point))?
        .put("shift", as_i64(r.shift))?
        .put_array("tensor", tensor)?;
    Ok(cols.into_dict())
}

fn output<'py>(py: Python<'py>, o: Output) -> PyResult<Bound<'py, PyDict>> {
    let cols = Columns::new(py);
    cols.put("shifts", o.shifts)?
        .put_array("tensor", o.tensor)?
        .put_array("correlation", o.correlation)?
        .put_array("variance_reduction", o.variance_reduction)?
        .put_array("condition_number", o.condition_number)?
        .put_array("constrained", o.constrained)?
        .put_array("probability", o.probability)?
        .put_value("best_point", o.best_point)?
        .put_value("best_shift", o.best_shift)?
        .put_array("data", o.data)?
        .put_array("synthetic", o.synthetic)?
        .put_value("samples", solutions(py, o.samples)?)?
        .put_value("bootstrap", solutions(py, o.bootstrap)?)?;
    Ok(cols.into_dict())
}

/// Invert one event: returns a dict of the space-time grid (``shifts``
/// s; ``tensor`` per trial source, shift and 6; ``correlation``,
/// ``variance_reduction``, ``condition_number``, ``constrained`` and
/// ``probability`` per trial source and shift, NaN where there is no
/// solution), the best solution (``best_point``, ``best_shift``, ``data``
/// and ``synthetic``, filtered displacement) and dicts of the solutions
/// (``point``, ``shift``, ``tensor``) of the posterior's ``samples`` and
/// of the ``bootstrap``.
#[pyfunction]
#[pyo3(signature = (
    data, elementary, weights, freqmin, freqmax, sampling_rate, distance, *,
    n_points, chunk_points, noise=None, _debug_input_addresses=false, **params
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
    distance: &Bound<'py, PyAny>,
    n_points: usize,
    chunk_points: usize,
    noise: Option<&Bound<'py, PyAny>>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut p = Params::default();
    apply(&mut p, params, "moment_tensors")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let data: PyReadonlyArray<'_, f64, Ix3> = array_arg(data, "data")?;
    let weights: PyReadonlyArray<'_, f64, Ix2> = array_arg(weights, "weights")?;
    let fmin: PyReadonlyArray<'_, f64, Ix1> = array_arg(freqmin, "freqmin")?;
    let fmax: PyReadonlyArray<'_, f64, Ix1> = array_arg(freqmax, "freqmax")?;
    let distance: PyReadonlyArray<'_, f64, Ix1> = array_arg(distance, "distance")?;
    let noise: Option<PyReadonlyArray<'_, f64, Ix3>> =
        noise.map(|z| array_arg(z, "noise")).transpose()?;
    let inputs = Inputs {
        data: a.view(&data, "data")?,
        weights: a.view(&weights, "weights")?,
        freq_min: a.view(&fmin, "freqmin")?,
        freq_max: a.view(&fmax, "freqmax")?,
        distance: a.view(&distance, "distance")?,
        noise: a.view_opt(&noise, "noise")?,
        sampling_rate,
    };
    let mut source = Callable {
        f: elementary.clone().unbind(),
        n: n_points,
        chunk: chunk_points,
        addresses: _debug_input_addresses.then(Vec::new),
    };
    let out = detach(py, || run(&inputs, &mut source, &p))?.map_err(value_error)?;
    for (i, x) in source.addresses.into_iter().flatten().enumerate() {
        a.record(&format!("elementary[{i}]"), x as *const f64);
    }
    let dict = output(py, out)?;
    a.attach(&dict)?;
    Ok(dict)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; moment_tensors, check_params);
    let defaults = dump(m.py(), &Params::default())?;
    for name in HIDDEN {
        defaults.del_item(name)?;
    }
    PREPARED.dump(&defaults)?;
    m.add("DEFAULTS", defaults)?;
    Ok(())
}
