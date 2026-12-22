//! Bindings of the SATSI stress inversion (``seis._seis.satsi``, crate
//! ``seis-satsi``).
//!
//! ``stress_tensor`` inverts one group of mechanisms: the float64 columns
//! ``strike``, ``dip``, ``rake`` and ``fault_plane_probability`` are read as
//! views without a copy. Parameters are keyword arguments (``**params``);
//! those left ``None`` take the Rust defaults (``DEFAULTS``), and
//! ``check_params(**params)`` checks them without data. The bootstrap runs
//! in parallel on seis's pool; results do not depend on the number of
//! threads. The outputs are Rust arrays moved into numpy.

use numpy::PyReadonlyArray1;
use numpy::ndarray::ArrayView1;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seis_satsi::stress::Stress;
use seis_satsi::{
    FAULT_PLANE_PROBABILITY, MAX_BOOTSTRAP, MAX_MECHANISMS, Mechanisms, Output, Params, run,
};

use crate::common::settings::{apply, dump};
use crate::common::{Addresses, Columns, array_arg, detach, functions, settings, value_error};

settings! { Params {
    n_bootstrap, confidence_level, seed, n_iterations, iteration_weight, instability_weight,
    convergence_threshold, friction,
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

/// The names of the principal stresses, S1 the most compressive.
const AXES: [&str; 3] = ["s1", "s2", "s3"];

fn samples<'py>(py: Python<'py>, o: &Output) -> PyResult<Bound<'py, PyDict>> {
    let column = |f: &dyn Fn(&Stress) -> f64| o.samples.iter().map(f).collect::<Vec<f64>>();
    let cols = Columns::new(py);
    cols.put_array("tensor", o.sample_tensors())?;
    for (k, name) in AXES.iter().enumerate() {
        cols.put(&format!("{name}_azimuth"), column(&|s| s.axes[k].azimuth))?
            .put(&format!("{name}_plunge"), column(&|s| s.axes[k].plunge))?;
    }
    cols.put("shmax_azimuth", column(&Stress::shmax_azimuth))?
        .put("phi", column(&|s| s.phi))?;
    Ok(cols.into_dict())
}

fn output<'py>(py: Python<'py>, o: Output) -> PyResult<Bound<'py, PyDict>> {
    let cols = Columns::new(py);
    cols.put("tensor", o.tensor.to_vec())?;
    for (axis, name) in o.axes.iter().zip(AXES) {
        cols.put_value(&format!("{name}_azimuth"), axis.azimuth)?
            .put_value(&format!("{name}_plunge"), axis.plunge)?
            .put_value(&format!("{name}_uncertainty"), axis.uncertainty)?;
    }
    cols.put_value("shmax_azimuth", o.shmax_azimuth)?
        .put_value("shmax_uncertainty", o.shmax_uncertainty)?
        .put_value("phi", o.phi)?
        .put_value("phi_uncertainty", o.phi_uncertainty)?
        .put_value("misfit_angle", o.misfit_angle)?
        .put_value("condition_number", o.condition_number)?
        .put_value("samples", samples(py, &o)?)?;
    let planes = Columns::new(py);
    planes
        .put("fault_plane", o.planes.fault_plane)?
        .put("strike", o.planes.strike)?
        .put("dip", o.planes.dip)?
        .put("rake", o.planes.rake)?
        .put("probability", o.planes.probability)?
        .put("misfit_angle", o.planes.misfit_angle)?;
    cols.put_value("planes", planes.into_dict())?;
    Ok(cols.into_dict())
}

/// The stress of a group of mechanisms: a dict of the ``tensor`` (QuakeML's
/// order, tension positive, ``S1 - S3 = 1``), the axes
/// (``s1_azimuth``, ``s1_plunge``, ``s1_uncertainty``, ...),
/// ``shmax_azimuth``, ``phi``, their uncertainties, ``misfit_angle`` and
/// ``condition_number``, and dicts of the columns of ``planes`` (one row per
/// mechanism) and ``samples`` (one row per sample).
#[pyfunction]
#[pyo3(signature = (
    strike, dip, rake, fault_plane_probability, *, _debug_input_addresses=false, **params
))]
fn stress_tensor<'py>(
    py: Python<'py>,
    strike: &Bound<'py, PyAny>,
    dip: &Bound<'py, PyAny>,
    rake: &Bound<'py, PyAny>,
    fault_plane_probability: &Bound<'py, PyAny>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, "stress_tensor")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let names = ["strike", "dip", "rake", "fault_plane_probability"];
    let arrays: Vec<PyReadonlyArray1<'_, f64>> = [strike, dip, rake, fault_plane_probability]
        .into_iter()
        .zip(names)
        .map(|(x, name)| array_arg(x, name))
        .collect::<PyResult<_>>()?;
    let views: Vec<ArrayView1<'_, f64>> = arrays
        .iter()
        .zip(names)
        .map(|(x, name)| a.view(x, name))
        .collect::<PyResult<_>>()?;
    let mechanisms = Mechanisms {
        strike: views[0],
        dip: views[1],
        rake: views[2],
        fault_plane_probability: views[3],
    };
    let out = detach(py, || run(&mechanisms, &p))?.map_err(value_error)?;
    let dict = output(py, out)?;
    a.attach(&dict)?;
    Ok(dict)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; stress_tensor, check_params);
    let py = m.py();
    let defaults = dump(py, &Params::default())?;
    defaults.set_item("fault_plane_probability", FAULT_PLANE_PROBABILITY)?;
    m.add("DEFAULTS", defaults)?;
    let limits = PyDict::new(py);
    limits.set_item("max_mechanisms", MAX_MECHANISMS)?;
    limits.set_item("max_bootstrap", MAX_BOOTSTRAP)?;
    m.add("LIMITS", limits)?;
    Ok(())
}
