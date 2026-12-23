//! Bindings of the SATSI stress inversion (``seis._seis.satsi``, crate
//! ``seis-satsi``).
//!
//! ``stress_tensor`` inverts one group of mechanisms: the float64 columns
//! ``strike``, ``dip``, ``rake`` and, optionally, one probability of the
//! plane given for each are read as views without a copy. ``stress_field``
//! inverts many groups at once, given the int64 number of the group of each
//! mechanism and the pairs of neighbours. Parameters are
//! keyword arguments (``**params``); those left ``None`` take the Rust
//! defaults (``DEFAULTS``), and ``check_params(**params)`` checks them
//! without data. The bootstrap runs in parallel on seis's pool; results do
//! not depend on the number of threads. The outputs are Rust arrays moved
//! into numpy.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use seis_satsi::stress::Stress;
use seis_satsi::{
    GroupStress, Groups, MAX_BOOTSTRAP, MAX_GROUPS, MAX_MECHANISMS, Mechanisms, Output, Params,
    Planes, SatsiError, Trial, run, run_field,
};

use crate::common::settings::{apply, dump};
use crate::common::{
    Addresses, Built, Columns, array_arg, detach, functions, settings, value_error,
};

settings! { Params {
    fault_plane_probability, n_bootstrap, confidence_level, seed, "max_iterations" => n_iterations,
    instability_weight, friction,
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

/// The columns of the samples of `o`.
fn sample_columns(o: &Output) -> Built {
    let column = |f: &dyn Fn(&Stress) -> f64| o.samples.iter().map(f).collect::<Vec<f64>>();
    let mut out = Built::default();
    out.add("tensor", o.sample_tensors());
    for (k, name) in AXES.iter().enumerate() {
        out.add(format!("{name}_azimuth"), column(&|s| s.axes[k].azimuth))
            .add(format!("{name}_plunge"), column(&|s| s.axes[k].plunge));
    }
    out.add("shmax_azimuth", column(&Stress::shmax_azimuth))
        .add("phi", column(&|s| s.phi));
    out
}

/// The result, with the samples as columns if they are asked for: all that
/// takes no Python.
fn invert(
    mechanisms: &Mechanisms<'_>,
    params: &Params,
    samples: bool,
) -> Result<(Output, Option<Built>), SatsiError> {
    let mut out = run(mechanisms, params)?;
    let columns = samples.then(|| sample_columns(&out));
    out.samples = Vec::new();
    Ok((out, columns))
}

/// The columns of `planes`, one row per mechanism.
fn plane_columns(py: Python<'_>, planes: Planes) -> PyResult<Bound<'_, PyDict>> {
    let cols = Columns::new(py);
    cols.put("fault_plane", planes.fault_plane)?
        .put("strike", planes.strike)?
        .put("dip", planes.dip)?
        .put("rake", planes.rake)?
        .put("probability", planes.probability)?
        .put("misfit_angle", planes.misfit_angle)?;
    Ok(cols.into_dict())
}

/// The stress of a group of mechanisms: a dict of ``n_mechanisms``, the
/// ``tensor`` (QuakeML's order, tension positive, ``S1 - S3 = 1``), the axes
/// (``s1_azimuth``, ``s1_plunge``, ``s1_uncertainty``, ...),
/// ``shmax_azimuth``, ``phi``, their uncertainties, ``confidence_level``,
/// ``misfit_angle``, ``condition_number`` and ``plane_spread`` (degrees, how far
/// the faults are from having one direction), and dicts of the columns of
/// ``planes`` (one row per mechanism) and, with ``samples``, of ``samples``
/// (one row per sample). ``probabilities`` holds one
/// ``fault_plane_probability`` per mechanism.
#[pyfunction]
#[pyo3(signature = (
    strike, dip, rake, probabilities=None, *, samples=false, _debug_input_addresses=false,
    **params
))]
#[allow(clippy::too_many_arguments)]
fn stress_tensor<'py>(
    py: Python<'py>,
    strike: &Bound<'py, PyAny>,
    dip: &Bound<'py, PyAny>,
    rake: &Bound<'py, PyAny>,
    probabilities: Option<&Bound<'py, PyAny>>,
    samples: bool,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, "stress_tensor")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let strike = array_arg(strike, "strike")?;
    let dip = array_arg(dip, "dip")?;
    let rake = array_arg(rake, "rake")?;
    let name = "fault_plane_probability";
    let each = probabilities.map(|x| array_arg(x, name)).transpose()?;
    let mechanisms = Mechanisms {
        strike: a.view(&strike, "strike")?,
        dip: a.view(&dip, "dip")?,
        rake: a.view(&rake, "rake")?,
        fault_plane_probability: a.view_opt(&each, name)?,
    };
    let (o, samples) = detach(py, || invert(&mechanisms, &p, samples))?.map_err(value_error)?;

    let s = &o.stress;
    let cols = Columns::new(py);
    cols.put_value("n_mechanisms", s.n_mechanisms)?
        .put("tensor", s.tensor.to_vec())?;
    for (axis, name) in s.axes.iter().zip(AXES) {
        cols.put_value(&format!("{name}_azimuth"), axis.azimuth)?
            .put_value(&format!("{name}_plunge"), axis.plunge)?
            .put_value(&format!("{name}_uncertainty"), axis.uncertainty)?;
    }
    cols.put_value("shmax_azimuth", s.shmax_azimuth)?
        .put_value("shmax_uncertainty", s.shmax_uncertainty)?
        .put_value("phi", s.phi)?
        .put_value("phi_uncertainty", s.phi_uncertainty)?
        .put_value("confidence_level", p.confidence_level)?
        .put_value("misfit_angle", s.misfit_angle)?
        .put_value("condition_number", s.condition_number)?
        .put_value("plane_spread", s.plane_spread)?
        .put_value("planes", plane_columns(py, o.planes)?)?;
    if let Some(columns) = samples {
        let samples = Columns::new(py);
        samples.put_built(columns)?;
        cols.put_value("samples", samples.into_dict())?;
    }
    let dict = cols.into_dict();
    a.attach(&dict)?;
    Ok(dict)
}

/// The stresses of many groups, those of neighbours drawn together. ``group``
/// holds the number of the group of each mechanism (int64, below
/// ``n_groups``), ``neighbors`` a pair of groups in each row (int64). Without
/// ``damping`` the one that predicts best is taken. A dict of the columns of
/// ``stress`` (one row per group with mechanisms; the values of
/// ``stress_tensor``), ``planes`` (one per mechanism) and ``trade_off`` (one
/// per damping tried), the value ``damping``, and the columns
/// ``shared_condition_number`` and ``shared_plane_spread`` (for each row of
/// ``stress``, of the mechanisms of its group and of all that are connected
/// with it). A ``ValueError`` about one group has its number as ``group``.
#[pyfunction]
#[pyo3(signature = (
    strike, dip, rake, group, n_groups, neighbors, damping=None, *,
    _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn stress_field<'py>(
    py: Python<'py>,
    strike: &Bound<'py, PyAny>,
    dip: &Bound<'py, PyAny>,
    rake: &Bound<'py, PyAny>,
    group: &Bound<'py, PyAny>,
    n_groups: usize,
    neighbors: &Bound<'py, PyAny>,
    damping: Option<f64>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, "stress_field")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let strike = array_arg(strike, "strike")?;
    let dip = array_arg(dip, "dip")?;
    let rake = array_arg(rake, "rake")?;
    let group = array_arg(group, "group")?;
    let neighbors = array_arg(neighbors, "neighbors")?;
    let mechanisms = Mechanisms {
        strike: a.view(&strike, "strike")?,
        dip: a.view(&dip, "dip")?,
        rake: a.view(&rake, "rake")?,
        fault_plane_probability: None,
    };
    let groups = Groups {
        group: a.view(&group, "group")?,
        n_groups,
        neighbors: a.view(&neighbors, "neighbors")?,
    };
    let o = match detach(py, || run_field(&mechanisms, &groups, damping, &p))? {
        Ok(o) => o,
        Err(e) => {
            let group = match e {
                SatsiError::Rounding { group, .. } => Some(group),
                _ => None,
            };
            let error = value_error(e);
            if let Some(group) = group {
                error.value(py).setattr("group", group)?;
            }
            return Err(error);
        }
    };

    let column = |f: &dyn Fn(&GroupStress) -> f64| o.stresses.iter().map(f).collect::<Vec<_>>();
    let stress = Columns::new(py);
    let counts = o.stresses.iter().map(|s| s.n_mechanisms as i64);
    stress
        .put("group", o.group)?
        .put("n_mechanisms", counts.collect::<Vec<_>>())?;
    for (k, name) in ["rr", "tt", "pp", "rt", "rp", "tp"].iter().enumerate() {
        stress.put(&format!("tensor_{name}"), column(&|s| s.tensor[k]))?;
    }
    for (k, name) in AXES.iter().enumerate() {
        stress
            .put(&format!("{name}_azimuth"), column(&|s| s.axes[k].azimuth))?
            .put(&format!("{name}_plunge"), column(&|s| s.axes[k].plunge))?
            .put(
                &format!("{name}_uncertainty"),
                column(&|s| s.axes[k].uncertainty),
            )?;
    }
    stress
        .put("shmax_azimuth", column(&|s| s.shmax_azimuth))?
        .put("shmax_uncertainty", column(&|s| s.shmax_uncertainty))?
        .put("phi", column(&|s| s.phi))?
        .put("phi_uncertainty", column(&|s| s.phi_uncertainty))?
        .put("misfit_angle", column(&|s| s.misfit_angle))?
        .put("condition_number", column(&|s| s.condition_number))?
        .put("plane_spread", column(&|s| s.plane_spread))?;
    let column = |f: fn(&Trial) -> f64| o.trials.iter().map(f).collect::<Vec<_>>();
    let trade_off = Columns::new(py);
    trade_off
        .put("damping", column(|t| t.damping))?
        .put("misfit", column(|t| t.misfit))?
        .put("roughness", column(|t| t.roughness))?
        .put("prediction_misfit", column(|t| t.prediction_misfit))?;
    let cols = Columns::new(py);
    cols.put_value("stress", stress.into_dict())?
        .put_value("planes", plane_columns(py, o.planes)?)?
        .put_value("trade_off", trade_off.into_dict())?
        .put_value("damping", o.damping)?
        .put("shared_condition_number", o.shared_condition_number)?
        .put("shared_plane_spread", o.shared_plane_spread)?;
    let dict = cols.into_dict();
    a.attach(&dict)?;
    Ok(dict)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; stress_tensor, stress_field, check_params);
    let py = m.py();
    m.add("DEFAULTS", dump(py, &Params::default())?)?;
    let limits = PyDict::new(py);
    limits.set_item("max_mechanisms", MAX_MECHANISMS)?;
    limits.set_item("max_bootstrap", MAX_BOOTSTRAP)?;
    limits.set_item("max_groups", MAX_GROUPS)?;
    m.add("LIMITS", limits)?;
    Ok(())
}
