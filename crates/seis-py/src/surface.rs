//! Bindings of surface-wave dispersion (``seis._seis.surface``, crate
//! ``seis-surface``).
//!
//! ``dispersion`` and ``sensitivity`` take the model as four float64
//! columns (``top``, ``vp``, ``vs``, ``density``, SI units) and the periods
//! (s), then the parameters as keyword arguments (``**params``); those left
//! ``None`` take the Rust defaults (``DEFAULTS``), and
//! ``check_params(**params)`` checks them without data. Periods run in
//! parallel on seis's pool; results do not depend on the number of
//! threads. The outputs are Rust arrays moved into numpy.

use numpy::ndarray::{Array2, Array3};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seis_surface::{Derivatives, Dispersion, Model, Params, Wave};

use crate::common::settings::{Setting, apply, dump, expected};
use crate::common::{Columns, array_arg, detach, functions, settings, slice, value_error, view};

/// [`Wave`] by name.
struct WaveName(Wave);

impl From<Wave> for WaveName {
    fn from(w: Wave) -> Self {
        Self(w)
    }
}

impl From<WaveName> for Wave {
    fn from(w: WaveName) -> Self {
        w.0
    }
}

impl Setting for WaveName {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let text: String = value
            .extract()
            .map_err(|_| expected(name, "a str", value))?;
        Wave::from_name(&text).map(Self).ok_or_else(|| {
            value_error(format!(
                "{name}: must be 'rayleigh' or 'love', got {text:?}"
            ))
        })
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.name().to_string().put(py)
    }
}

settings! { Params { wave as WaveName, n_modes, spherical } }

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

/// Call `f` with the model and the periods of a call.
fn with_input<T: Send>(
    py: Python<'_>,
    [top, vp, vs, density, periods]: [&Bound<'_, PyAny>; 5],
    f: impl FnOnce(&Model, &[f64]) -> seis_surface::Result<T> + Send,
) -> PyResult<T> {
    let columns = [
        (top, "top"),
        (vp, "vp"),
        (vs, "vs"),
        (density, "density"),
        (periods, "periods"),
    ];
    let arrays = columns
        .iter()
        .map(|(obj, name)| array_arg::<_, numpy::Ix1>(obj, name))
        .collect::<PyResult<Vec<_>>>()?;
    let slices = arrays
        .iter()
        .zip(columns)
        .map(|(array, (_, name))| slice(view(array, name)?, name))
        .collect::<PyResult<Vec<_>>>()?;
    let model = Model {
        top: &slices[0],
        vp: &slices[1],
        vs: &slices[2],
        density: &slices[3],
    };
    detach(py, || f(&model, &slices[4]))?.map_err(value_error)
}

/// Add the velocities (mode, period) to `cols`.
fn put_velocities(cols: &Columns, d: Dispersion, n_modes: usize) -> PyResult<()> {
    let shape = (n_modes, d.phase_velocity.len() / n_modes);
    let array = |values| Array2::from_shape_vec(shape, values).map_err(value_error);
    cols.put_array("phase_velocity", array(d.phase_velocity)?)?
        .put_array("group_velocity", array(d.group_velocity)?)?;
    Ok(())
}

/// The velocities of the modes: a dict of ``phase_velocity`` and
/// ``group_velocity`` (m/s) with a row per mode and a column per period,
/// NaN where the mode does not exist.
#[pyfunction]
#[pyo3(signature = (top, vp, vs, density, periods, **params))]
fn dispersion<'py>(
    py: Python<'py>,
    top: &Bound<'py, PyAny>,
    vp: &Bound<'py, PyAny>,
    vs: &Bound<'py, PyAny>,
    density: &Bound<'py, PyAny>,
    periods: &Bound<'py, PyAny>,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, "dispersion")?;
    let input = [top, vp, vs, density, periods];
    let out = with_input(py, input, |m, t| seis_surface::dispersion(m, t, &p))?;
    let cols = Columns::new(py);
    put_velocities(&cols, out, p.n_modes)?;
    Ok(cols.into_dict())
}

/// ``dispersion`` with the partial derivatives of both velocities to the
/// properties of each layer (mode, period, layer): ``dphase_dvp``,
/// ``dphase_dvs``, ``dphase_ddensity``, ``dphase_dthickness`` and the same
/// of ``dgroup``.
#[pyfunction]
#[pyo3(signature = (top, vp, vs, density, periods, **params))]
fn sensitivity<'py>(
    py: Python<'py>,
    top: &Bound<'py, PyAny>,
    vp: &Bound<'py, PyAny>,
    vs: &Bound<'py, PyAny>,
    density: &Bound<'py, PyAny>,
    periods: &Bound<'py, PyAny>,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, "sensitivity")?;
    let input = [top, vp, vs, density, periods];
    let out = with_input(py, input, |m, t| seis_surface::sensitivity(m, t, &p))?;
    let cols = Columns::new(py);
    let n_periods = out.dispersion.phase_velocity.len() / p.n_modes;
    let n_layers = top.len()?;
    put_velocities(&cols, out.dispersion, p.n_modes)?;
    let shape = (p.n_modes, n_periods, n_layers);
    for (of, d) in [("dphase", out.phase), ("dgroup", out.group)] {
        let Derivatives {
            vp,
            vs,
            density,
            thickness,
        } = d;
        for (to, values) in [
            ("dvp", vp),
            ("dvs", vs),
            ("ddensity", density),
            ("dthickness", thickness),
        ] {
            let array = Array3::from_shape_vec(shape, values).map_err(value_error)?;
            cols.put_array(&format!("{of}_{to}"), array)?;
        }
    }
    Ok(cols.into_dict())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; dispersion, sensitivity, check_params);
    m.add("DEFAULTS", dump(m.py(), &Params::default())?)?;
    // The largest inputs of a call (``seis.surface.LIMITS``).
    let limits = PyDict::new(m.py());
    limits.set_item("max_layers", seis_surface::MAX_LAYERS)?;
    limits.set_item("max_values", seis_surface::MAX_VALUES)?;
    limits.set_item("max_half_waves", seis_surface::MAX_HALF_WAVES)?;
    limits.set_item("max_radians", seis_surface::MAX_RADIANS)?;
    m.add("LIMITS", limits)?;
    Ok(())
}
