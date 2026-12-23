//! Bindings of QSEIS's Green's functions (``seis._seis.qseis``, crate
//! ``seis-qseis``).
//!
//! ``compute`` takes the model (layers or QSEIS's nodes), the source and
//! receiver depths and the distances as float64 arrays, read as views
//! without a copy, the component names, the sample interval and the number
//! of samples. QSEIS's controls are keyword arguments (``**params``);
//! those left ``None`` take the Rust defaults (``DEFAULTS``), and
//! ``check_params(**params)`` checks them without data. The work runs on
//! seis's pool; results do not depend on the number of threads. The
//! output arrays are moved into numpy without a copy.

use std::borrow::Cow;

use numpy::ndarray::ArrayView1;
use numpy::{Ix1, Ix3, PyReadonlyArray};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seis_qseis::{
    COMPONENTS, LEAD_PERIODS, LEGACY_WAVELET_SAMPLES, MAX_BESSEL_VALUES, MAX_FREQUENCY_FRACTION,
    MAX_FREQUENCY_TAU, MAX_OUTPUT_VALUES, MAX_SAMPLES, MAX_SPECTRUM_VALUES, MAX_SUBLAYERS,
    MAX_WAVENUMBER_SCAN, MAX_WAVENUMBERS, MAX_WORK, MIN_LEAD_PERIODS, Model, Params, Sampling,
    component_indices,
};

use crate::common::settings::{apply, dump};
use crate::common::{
    Addresses, array_arg, columns, detach, functions, settings, slice, value_error, view,
};

settings! { Params {
    max_frequency, slw, sample_rate, supp_factor, isurf, sw_flat_earth_transform,
    vp_res, vs_res, ro_res, sw_algorithm, wavelet_duration,
} }

/// The parameters that only runs with ``legacy`` take: ``DEFAULTS`` has
/// the others, ``LEGACY_DEFAULTS`` these.
const LEGACY: [&str; 2] = ["sw_algorithm", "wavelet_duration"];

fn params(
    params: Option<&Bound<'_, PyDict>>,
    legacy_qseis: bool,
    function: &str,
) -> PyResult<Params> {
    let mut p = Params {
        legacy_qseis,
        ..Params::default()
    };
    apply(&mut p, params, function)?;
    p.validate().map_err(value_error)?;
    Ok(p)
}

/// Check QSEIS's keyword parameters without data: ``TypeError`` for an
/// unknown name, ``ValueError`` for a bad value.
#[pyfunction]
#[pyo3(signature = (legacy=false, **params))]
fn check_params(legacy: bool, params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    self::params(params, legacy, "compute").map(drop)
}

const MODEL: [&str; 6] = ["depth", "vp", "vs", "density", "qp", "qs"];
const POINTS: [&str; 3] = ["source_depths", "receiver_depths", "distances"];

/// The views `v` as slices; run it without the GIL, as it copies strided
/// arrays ([`slice`]).
fn slices<'a, const N: usize>(
    v: &[ArrayView1<'a, f64>],
    names: [&str; N],
) -> PyResult<Vec<Cow<'a, [f64]>>> {
    v.iter().zip(names).map(|(v, n)| slice(*v, n)).collect()
}

/// The model of the columns `v` ([`MODEL`]).
fn model(v: &[ArrayView1<'_, f64>], layers: bool) -> PyResult<Model> {
    let m = slices(v, MODEL)?;
    let new = if layers {
        Model::from_layers
    } else {
        Model::new
    };
    new(&m[0], &m[1], &m[2], &m[3], &m[4], &m[5]).map_err(value_error)
}

/// Step-response Green's functions (``seis_qseis::compute``).
///
/// ``model`` is a tuple of six float64 arrays: depth (m; the top of each
/// layer with ``layers``, else QSEIS's nodes), vp, vs (m/s), density
/// (kg/m³), qp and qs. Returns a dict of ``data`` (float64, ``(source
/// depth, receiver depth, distance, component, time)``), ``t0`` and
/// ``static`` (float64) and the floats ``dt`` and ``max_frequency``.
/// ``t0`` (float64, ``(source depth, receiver depth, distance)``) is the
/// start of each trace's window. ``legacy`` reproduces QSEIS.
#[pyfunction(name = "compute")]
#[pyo3(signature = (
    model, source_depths, receiver_depths, distances, components, dt, n, t0,
    layers=true, legacy=false, _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn compute_py<'py>(
    py: Python<'py>,
    model: Vec<Bound<'py, PyAny>>,
    source_depths: &Bound<'py, PyAny>,
    receiver_depths: &Bound<'py, PyAny>,
    distances: &Bound<'py, PyAny>,
    components: Vec<String>,
    dt: f64,
    n: i64,
    t0: &Bound<'py, PyAny>,
    layers: bool,
    legacy: bool,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, legacy, "compute")?;
    if model.len() != MODEL.len() {
        return Err(value_error(format!(
            "model: must be {} arrays ({}), got {}",
            MODEL.len(),
            MODEL.join(", "),
            model.len()
        )));
    }
    let n = crate::common::count("n", n)?;
    let comps = component_indices(&components).map_err(value_error)?;
    let mut a = Addresses::new(_debug_input_addresses);
    let model_arrays: Vec<PyReadonlyArray<'py, f64, Ix1>> = model
        .iter()
        .zip(MODEL)
        .map(|(m, name)| array_arg(m, name))
        .collect::<PyResult<_>>()?;
    let point_arrays: Vec<PyReadonlyArray<'py, f64, Ix1>> =
        [source_depths, receiver_depths, distances]
            .into_iter()
            .zip(POINTS)
            .map(|(m, name)| array_arg(m, name))
            .collect::<PyResult<_>>()?;
    let m = model_arrays
        .iter()
        .zip(MODEL)
        .map(|(m, name)| a.view(m, name))
        .collect::<PyResult<Vec<_>>>()?;
    let t0_array: PyReadonlyArray<'py, f64, Ix3> = array_arg(t0, "t0")?;
    let t0_view = a.view(&t0_array, "t0")?;
    let pts = point_arrays
        .iter()
        .zip(POINTS)
        .map(|(m, name)| a.view(m, name))
        .collect::<PyResult<Vec<_>>>()?;
    let out = detach(py, || {
        let (model, pts) = (self::model(&m, layers)?, slices(&pts, POINTS)?);
        seis_qseis::compute_with_starts(
            &model,
            &pts[0],
            &pts[1],
            &pts[2],
            &comps,
            Sampling { dt, n },
            Some(t0_view),
            &p,
        )
        .map_err(value_error)
    })??;
    let c = columns!(py, out; array data, array t0, array "static" => static_, scalar dt,
        scalar max_frequency);
    let out = c.into_dict();
    a.attach(&out)?;
    Ok(out)
}

/// The first P arrival (s after the origin time) of every source depth,
/// receiver depth and distance (``seis_qseis::first_p_times``): the model
/// and points as for ``compute``, and the sample interval ``dt`` (s) of the
/// run the times are for (``None``: gradients cut 1 % apart); returns a
/// float64 array ``(source depth, receiver depth, distance)``.
#[pyfunction]
#[pyo3(signature = (
    model, source_depths, receiver_depths, distances, dt=None, layers=true, **params
))]
#[allow(clippy::too_many_arguments)]
fn first_p_times<'py>(
    py: Python<'py>,
    model: Vec<Bound<'py, PyAny>>,
    source_depths: &Bound<'py, PyAny>,
    receiver_depths: &Bound<'py, PyAny>,
    distances: &Bound<'py, PyAny>,
    dt: Option<f64>,
    layers: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, numpy::PyArray3<f64>>> {
    let p = self::params(params, false, "first_p_times")?;
    if model.len() != MODEL.len() {
        return Err(value_error(format!(
            "model: must be {} arrays ({}), got {}",
            MODEL.len(),
            MODEL.join(", "),
            model.len()
        )));
    }
    let model_arrays: Vec<PyReadonlyArray<'py, f64, Ix1>> = model
        .iter()
        .zip(MODEL)
        .map(|(m, name)| array_arg(m, name))
        .collect::<PyResult<_>>()?;
    let point_arrays: Vec<PyReadonlyArray<'py, f64, Ix1>> =
        [source_depths, receiver_depths, distances]
            .into_iter()
            .zip(POINTS)
            .map(|(m, name)| array_arg(m, name))
            .collect::<PyResult<_>>()?;
    let m = model_arrays
        .iter()
        .zip(MODEL)
        .map(|(m, name)| view(m, name))
        .collect::<PyResult<Vec<_>>>()?;
    let pts = point_arrays
        .iter()
        .zip(POINTS)
        .map(|(m, name)| view(m, name))
        .collect::<PyResult<Vec<_>>>()?;
    let out = detach(py, || {
        let (model, pts) = (self::model(&m, layers)?, slices(&pts, POINTS)?);
        seis_qseis::first_p_times(&model, &pts[0], &pts[1], &pts[2], &p, dt).map_err(value_error)
    })??;
    Ok(numpy::IntoPyArray::into_pyarray(out, py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; compute_py, first_p_times, check_params);
    let py = m.py();
    let (defaults, legacy) = (dump(py, &Params::default())?, PyDict::new(py));
    for name in LEGACY {
        legacy.set_item(name, defaults.get_item(name)?)?;
        defaults.del_item(name)?;
    }
    m.add("DEFAULTS", defaults)?;
    m.add("LEGACY_DEFAULTS", legacy)?;
    m.add("COMPONENTS", COMPONENTS.to_vec())?;
    let limits = PyDict::new(py);
    limits.set_item("max_samples", MAX_SAMPLES)?;
    limits.set_item("max_bessel_values", MAX_BESSEL_VALUES)?;
    limits.set_item("max_spectrum_values", MAX_SPECTRUM_VALUES)?;
    limits.set_item("max_wavenumber_scan", MAX_WAVENUMBER_SCAN)?;
    limits.set_item("max_wavenumbers", MAX_WAVENUMBERS)?;
    limits.set_item("max_work", MAX_WORK)?;
    limits.set_item("max_sublayers", MAX_SUBLAYERS)?;
    limits.set_item("max_output_values", MAX_OUTPUT_VALUES)?;
    m.add("LIMITS", limits)?;
    m.add("MAX_FREQUENCY_TAU", MAX_FREQUENCY_TAU)?;
    m.add("MAX_FREQUENCY_FRACTION", MAX_FREQUENCY_FRACTION)?;
    m.add("MIN_LEAD_PERIODS", MIN_LEAD_PERIODS)?;
    m.add("LEAD_PERIODS", LEAD_PERIODS)?;
    m.add("LEGACY_WAVELET_SAMPLES", LEGACY_WAVELET_SAMPLES)?;
    Ok(())
}
