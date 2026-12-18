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

use numpy::{Ix1, Ix3, PyReadonlyArray};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seis_qseis::{
    COMPONENTS, LEGACY_WAVELET_SAMPLES, MAX_BESSEL_VALUES, MAX_FREQUENCY_FRACTION,
    MAX_FREQUENCY_TAU, MAX_OUTPUT_VALUES, MAX_SAMPLES, MAX_SPECTRUM_VALUES, MAX_SUBLAYERS,
    MAX_WAVENUMBER_SCAN, MAX_WAVENUMBERS, MAX_WORK, MIN_LEAD_PERIODS, Model, Params, Sampling,
    component_indices,
};

use crate::common::settings::{apply, dump};
use crate::common::{
    Addresses, array_arg, columns, detach, functions, settings, value_error, view,
};

settings! { Params {
    t_start, t_reduce, sw_algorithm, slowness_window, wavenumber_sampling,
    aliasing_suppression, filter_surface_effects, max_frequency, wavelet_duration_samples,
    flat_earth, gradient_resolution, legacy_qseis,
} }

fn params(params: Option<&Bound<'_, PyDict>>, function: &str) -> PyResult<Params> {
    let mut p = Params::default();
    apply(&mut p, params, function)?;
    p.validate().map_err(value_error)?;
    Ok(p)
}

/// Check QSEIS's keyword parameters without data: ``TypeError`` for an
/// unknown name, ``ValueError`` for a bad value.
#[pyfunction]
#[pyo3(signature = (**params))]
fn check_params(params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    self::params(params, "compute").map(drop)
}

/// A 1-D view as a slice (borrowed when contiguous).
fn slice_of<'a>(v: &'a numpy::ndarray::ArrayView1<'_, f64>) -> Cow<'a, [f64]> {
    v.as_slice()
        .map_or_else(|| Cow::Owned(v.to_vec()), Cow::Borrowed)
}

const MODEL: [&str; 6] = ["depth", "vp", "vs", "density", "qp", "qs"];
const POINTS: [&str; 3] = ["source_depths", "receiver_depths", "distances"];

/// Step-response Green's functions (``seis_qseis::compute``).
///
/// ``model`` is a tuple of six float64 arrays: depth (m; the top of each
/// layer with ``layers``, else QSEIS's nodes), vp, vs (m/s), density
/// (kg/m³), qp and qs. Returns a dict of ``data`` (float64, ``(source
/// depth, receiver depth, distance, component, time)``), ``t0`` and
/// ``static`` (float64) and the floats ``dt`` and ``max_frequency``.
/// ``t0`` (float64, ``(source depth, receiver depth, distance)``), if
/// given, is the start of each trace's window, in place of ``t_start``
/// and ``t_reduce``.
#[pyfunction(name = "compute")]
#[pyo3(signature = (
    model, source_depths, receiver_depths, distances, components, dt, n, t0=None,
    layers=true, _debug_input_addresses=false, **params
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
    t0: Option<Bound<'py, PyAny>>,
    layers: bool,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, "compute")?;
    if model.len() != MODEL.len() {
        return Err(value_error(format!(
            "model must be {} arrays ({}), got {}",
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
    let model_views = model_arrays
        .iter()
        .zip(MODEL)
        .map(|(m, name)| a.view(m, name))
        .collect::<PyResult<Vec<_>>>()?;
    let t0_array: Option<PyReadonlyArray<'py, f64, Ix3>> =
        t0.as_ref().map(|t| array_arg(t, "t0")).transpose()?;
    let t0_view = match &t0_array {
        Some(t) => Some(a.view(t, "t0")?),
        None => None,
    };
    let point_views = point_arrays
        .iter()
        .zip(POINTS)
        .map(|(m, name)| a.view(m, name))
        .collect::<PyResult<Vec<_>>>()?;
    let out = detach(py, || {
        let m: Vec<Cow<'_, [f64]>> = model_views.iter().map(slice_of).collect();
        let model = if layers {
            Model::from_layers(&m[0], &m[1], &m[2], &m[3], &m[4], &m[5])
        } else {
            Model::new(&m[0], &m[1], &m[2], &m[3], &m[4], &m[5])
        }?;
        let pts: Vec<Cow<'_, [f64]>> = point_views.iter().map(slice_of).collect();
        seis_qseis::compute_with_starts(
            &model,
            &pts[0],
            &pts[1],
            &pts[2],
            &comps,
            Sampling { dt, n },
            t0_view,
            &p,
        )
    })?
    .map_err(value_error)?;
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
    let p = self::params(params, "first_p_times")?;
    if model.len() != MODEL.len() {
        return Err(value_error(format!(
            "model must be {} arrays ({}), got {}",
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
    let model_views = model_arrays
        .iter()
        .zip(MODEL)
        .map(|(m, name)| view(m, name))
        .collect::<PyResult<Vec<_>>>()?;
    let point_views = point_arrays
        .iter()
        .zip(POINTS)
        .map(|(m, name)| view(m, name))
        .collect::<PyResult<Vec<_>>>()?;
    let out = detach(py, || {
        let m: Vec<Cow<'_, [f64]>> = model_views.iter().map(slice_of).collect();
        let model = if layers {
            Model::from_layers(&m[0], &m[1], &m[2], &m[3], &m[4], &m[5])
        } else {
            Model::new(&m[0], &m[1], &m[2], &m[3], &m[4], &m[5])
        }?;
        let pts: Vec<Cow<'_, [f64]>> = point_views.iter().map(slice_of).collect();
        seis_qseis::first_p_times(&model, &pts[0], &pts[1], &pts[2], &p, dt)
    })?
    .map_err(value_error)?;
    Ok(numpy::IntoPyArray::into_pyarray(out, py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; compute_py, first_p_times, check_params);
    let py = m.py();
    m.add("DEFAULTS", dump(py, &Params::default())?)?;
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
    m.add("LEGACY_WAVELET_SAMPLES", LEGACY_WAVELET_SAMPLES)?;
    Ok(())
}
