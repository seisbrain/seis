//! Bindings of the layered-model Green's functions (``seis._seis.hspec96``,
//! crate ``seis-hspec96``).
//!
//! ``compute`` takes the model as six float64 columns (``top``, ``vp``,
//! ``vs``, ``density``, ``qp``, ``qs``, SI units, copied: a model has a few
//! rows), the grid (``source_depths``, ``receiver_depths``,
//! ``distances``, float64, read as views without a copy), the sampling and
//! the component names. Parameters are keyword arguments (``**params``);
//! those left ``None`` take the Rust defaults (``DEFAULTS``), and
//! ``check_params(**params)`` checks them without data. Frequencies run in
//! parallel on seis's pool; results do not depend on the number of
//! threads. The outputs are Rust arrays moved into numpy.

use numpy::Ix1;
use numpy::ndarray::Array;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seis_hspec96::{Boundary, Component, MAX_SAMPLES, Model, Params, Request, compute};

use crate::common::settings::{Setting, apply, dump, expected};
use crate::common::{
    Addresses, Columns, array_arg, detach, functions, settings, slice, value_error, view,
};

/// [`Boundary`] by name.
struct BoundaryName(Boundary);

impl From<Boundary> for BoundaryName {
    fn from(b: Boundary) -> Self {
        Self(b)
    }
}

impl From<BoundaryName> for Boundary {
    fn from(b: BoundaryName) -> Self {
        b.0
    }
}

impl Setting for BoundaryName {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let text: String = value
            .extract()
            .map_err(|_| expected(name, "a str", value))?;
        Boundary::from_name(&text).map(Self).ok_or_else(|| {
            value_error(format!(
                "{name}: must be 'free', 'halfspace' or 'rigid', got {text:?}"
            ))
        })
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.name().to_string().put(py)
    }
}

settings! { Params {
    alp, xleng, xfac, max_frequency, causal_q, reference_frequency,
    top_boundary as BoundaryName, bottom_boundary as BoundaryName, lead, vred,
} }

/// The parameters from the keywords, validated.
fn params(
    params: Option<&Bound<'_, PyDict>>,
    legacy_hspec96: bool,
    function: &str,
) -> PyResult<Params> {
    let mut p = Params {
        legacy_hspec96,
        ..Params::default()
    };
    apply(&mut p, params, function)?;
    p.validate().map_err(value_error)?;
    Ok(p)
}

/// Check the keyword parameters without data: ``TypeError`` for an
/// unknown name, ``ValueError`` for a bad value.
#[pyfunction]
#[pyo3(signature = (legacy=false, **params))]
fn check_params(legacy: bool, params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    self::params(params, legacy, "check_params").map(drop)
}

/// A 1-D float64 argument, borrowed.
fn column<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<numpy::PyReadonlyArray<'py, f64, Ix1>> {
    array_arg(obj, name)
}

/// The step-response basis of a layered model. Returns a dict of ``data``
/// (source depth, receiver depth, distance, component, time), ``t0``
/// (source depth, receiver depth, distance), ``static`` (as ``data``
/// without time), ``cap_limited`` (bool, source depth, receiver depth),
/// and the floats ``dt``, ``max_frequency``, ``xleng`` and ``alpha`` and
/// the int ``nfft``. ``legacy`` reproduces hprep96, hspec96 and hpulse96.
#[pyfunction(name = "compute")]
#[pyo3(signature = (
    top, vp, vs, density, qp, qs, source_depths, receiver_depths, distances, dt, n,
    components, legacy=false, _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn compute_py<'py>(
    py: Python<'py>,
    top: &Bound<'py, PyAny>,
    vp: &Bound<'py, PyAny>,
    vs: &Bound<'py, PyAny>,
    density: &Bound<'py, PyAny>,
    qp: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    source_depths: &Bound<'py, PyAny>,
    receiver_depths: &Bound<'py, PyAny>,
    distances: &Bound<'py, PyAny>,
    dt: f64,
    n: i64,
    components: Vec<String>,
    legacy: bool,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, legacy, "compute")?;
    let model_column = |obj: &Bound<'py, PyAny>, name: &str| -> PyResult<Vec<f64>> {
        let a = column(obj, name)?;
        Ok(slice(view(&a, name)?, name)?.into_owned())
    };
    let model = Model {
        top: model_column(top, "top")?,
        vp: model_column(vp, "vp")?,
        vs: model_column(vs, "vs")?,
        density: model_column(density, "density")?,
        qp: model_column(qp, "qp")?,
        qs: model_column(qs, "qs")?,
    };
    let comps = components
        .iter()
        .map(|c| {
            Component::from_name(c).ok_or_else(|| {
                value_error(format!(
                    "unknown component {c:?}; known: {}",
                    Component::ALL.map(Component::name).join(", ")
                ))
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    if !(2..=MAX_SAMPLES as i64).contains(&n) {
        return Err(value_error(format!(
            "n: must be 2 to {MAX_SAMPLES} samples, got {n}"
        )));
    }
    let n = n as usize;
    let mut a = Addresses::new(_debug_input_addresses);
    let (sd, rd, dist) = (
        column(source_depths, "source_depths")?,
        column(receiver_depths, "receiver_depths")?,
        column(distances, "distances")?,
    );
    // contiguous grids are borrowed, strided ones copied
    let sd = slice(a.view(&sd, "source_depths")?, "source_depths")?;
    let rd = slice(a.view(&rd, "receiver_depths")?, "receiver_depths")?;
    let dist = slice(a.view(&dist, "distances")?, "distances")?;
    let req = Request {
        source_depths: &sd,
        receiver_depths: &rd,
        distances: &dist,
        dt,
        n,
        components: &comps,
    };
    let out = detach(py, || compute(&model, &req, &p))?.map_err(value_error)?;
    let (ns, nr, nd, nc) = (
        req.source_depths.len(),
        req.receiver_depths.len(),
        req.distances.len(),
        comps.len(),
    );
    let data = Array::from_shape_vec((ns, nr, nd, nc, n), out.data).map_err(value_error)?;
    let t0 = Array::from_shape_vec((ns, nr, nd), out.t0).map_err(value_error)?;
    let static_ = Array::from_shape_vec((ns, nr, nd, nc), out.static_).map_err(value_error)?;
    let cap_limited = Array::from_shape_vec((ns, nr), out.cap_limited).map_err(value_error)?;
    let cols = Columns::new(py);
    cols.put_array("data", data)?
        .put_array("t0", t0)?
        .put_array("static", static_)?
        .put_array("cap_limited", cap_limited)?
        .put_value("dt", dt)?
        .put_value("max_frequency", out.max_frequency)?
        .put_value("xleng", out.xleng)?
        .put_value("nfft", out.nfft)?
        .put_value("alpha", out.alpha)?;
    let dict = cols.into_dict();
    a.attach(&dict)?;
    Ok(dict)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; compute_py, check_params);
    let py = m.py();
    m.add("DEFAULTS", dump(py, &Params::default())?)?;
    m.add("COMPONENTS", Component::ALL.map(Component::name).to_vec())?;
    m.add("MAX_SAMPLES", MAX_SAMPLES)?;
    m.add("TAPER", seis_hspec96::TAPER)?;
    Ok(())
}
