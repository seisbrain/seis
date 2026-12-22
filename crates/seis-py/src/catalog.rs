//! Bindings of the statistics of catalogs (``seis._seis.catalog``, crate
//! ``seis-catalog``).
//!
//! Each function takes the magnitudes (1-D float64), read as a view without
//! a copy. Parameters are keyword arguments (``**params``); those left
//! ``None`` take the Rust defaults. ``DEFAULTS`` has a section for each
//! function, with the parameters it reads, and for ``completeness_magnitude``
//! one for each method; a function ignores the others. ``check_params``
//! checks them without data. The work is serial and does not hold the GIL.
//! Outputs are floats, ints and Rust vectors moved into numpy.

use numpy::Ix1;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seis_catalog::{Method, Params, Result};

use crate::common::settings::{apply, choice, dump};
use crate::common::{
    Addresses, Columns, array_arg, columns, functions, settings, slice, value_error,
};

settings! { Params {
    magnitude_bin, correction, min_goodness, stability_range, min_difference,
} }

/// The parameters of each section of ``DEFAULTS``.
const SECTIONS: &[(&str, &[&str])] = &[
    ("maximum_curvature", &["magnitude_bin", "correction"]),
    ("goodness_of_fit", &["magnitude_bin", "min_goodness"]),
    ("b_value_stability", &["magnitude_bin", "stability_range"]),
    ("b_value", &["magnitude_bin"]),
    ("b_positive", &["magnitude_bin", "min_difference"]),
];

const COMPLETENESS_METHODS: &[(&str, Method)] = &[
    ("maximum_curvature", Method::MaximumCurvature),
    ("goodness_of_fit", Method::GoodnessOfFit),
    ("b_value_stability", Method::BValueStability),
];

fn params(params: Option<&Bound<'_, PyDict>>, function: &str) -> PyResult<Params> {
    let mut p = Params::default();
    apply(&mut p, params, function)?;
    p.validate().map_err(value_error)?;
    Ok(p)
}

/// The result of `run` on the magnitudes, as a dict of the columns `fill`
/// puts.
fn statistics<'py, T: Send>(
    magnitudes: &Bound<'py, PyAny>,
    addresses: bool,
    run: impl FnOnce(&[f64]) -> Result<T> + Send,
    fill: impl FnOnce(&Columns<'py>, T) -> PyResult<()>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = magnitudes.py();
    let mut a = Addresses::new(addresses);
    let array = array_arg::<f64, Ix1>(magnitudes, "magnitudes")?;
    let values = slice(a.view(&array, "magnitudes")?, "magnitudes")?;
    let result = py.detach(|| run(&values)).map_err(value_error)?;
    let columns = Columns::new(py);
    fill(&columns, result)?;
    let out = columns.into_dict();
    a.attach(&out)?;
    Ok(out)
}

/// Check keyword parameters without data, with a ``method`` for
/// ``completeness_magnitude`` by it: ``TypeError`` for an unknown name,
/// ``ValueError`` for a bad value.
#[pyfunction]
#[pyo3(signature = (method=None, **params))]
fn check_params(
    method: Option<&Bound<'_, PyAny>>,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let p = self::params(params, "check_params")?;
    if let Some(method) = method {
        let method = choice(method, "method", COMPLETENESS_METHODS)?;
        p.validate_completeness(method).map_err(value_error)?;
    }
    Ok(())
}

/// The completeness magnitude by ``method``, one of
/// ``COMPLETENESS_METHODS``. Returns a dict of the float
/// ``completeness_magnitude`` (NaN if no cutoff meets the criterion) and,
/// one value per cutoff, ``cutoff``, ``n_events`` (int64), ``b_value``,
/// ``b_value_uncertainty``, ``goodness_of_fit`` and ``mean_b_value``.
#[pyfunction]
#[pyo3(signature = (magnitudes, method, _debug_input_addresses=false, **params))]
fn completeness_magnitude<'py>(
    magnitudes: &Bound<'py, PyAny>,
    method: &Bound<'py, PyAny>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let method = choice(method, "method", COMPLETENESS_METHODS)?;
    let p = self::params(params, "completeness_magnitude")?;
    statistics(
        magnitudes,
        _debug_input_addresses,
        |m| seis_catalog::completeness_magnitude(m, method, &p),
        |out, r| {
            columns!(into *out, r; scalar completeness_magnitude, cutoff, n_events, b_value,
                b_value_uncertainty, goodness_of_fit, mean_b_value);
            Ok(())
        },
    )
}

/// The b-value and a-value of the magnitudes at or above
/// ``completeness_magnitude``. Returns a dict of the floats ``b_value``,
/// ``b_value_uncertainty``, ``a_value`` and ``completeness_magnitude`` and
/// the int ``n_events``.
#[pyfunction]
#[pyo3(signature = (magnitudes, completeness_magnitude, _debug_input_addresses=false, **params))]
fn b_value<'py>(
    magnitudes: &Bound<'py, PyAny>,
    completeness_magnitude: f64,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, "b_value")?;
    statistics(
        magnitudes,
        _debug_input_addresses,
        |m| seis_catalog::b_value(m, completeness_magnitude, &p),
        |out, r| {
            columns!(into *out, r; scalar b_value, scalar b_value_uncertainty, scalar a_value,
                scalar completeness_magnitude, scalar n_events);
            Ok(())
        },
    )
}

/// The b-value of the positive differences between successive magnitudes.
/// Returns a dict of the floats ``b_value``, ``b_value_uncertainty`` and
/// ``min_difference`` and the int ``n_differences``.
#[pyfunction]
#[pyo3(signature = (magnitudes, _debug_input_addresses=false, **params))]
fn b_positive<'py>(
    magnitudes: &Bound<'py, PyAny>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, "b_positive")?;
    statistics(
        magnitudes,
        _debug_input_addresses,
        |m| seis_catalog::b_positive(m, &p),
        |out, r| {
            columns!(into *out, r; scalar b_value, scalar b_value_uncertainty,
                scalar min_difference, scalar n_differences);
            Ok(())
        },
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; completeness_magnitude, b_value, b_positive, check_params);
    let all = dump(m.py(), &Params::default())?;
    let defaults = PyDict::new(m.py());
    for (section, names) in SECTIONS {
        let values = PyDict::new(m.py());
        for name in *names {
            values.set_item(name, all.as_any().get_item(name)?)?;
        }
        defaults.set_item(section, values)?;
    }
    m.add("DEFAULTS", defaults)?;
    let methods: Vec<&str> = COMPLETENESS_METHODS.iter().map(|(name, _)| *name).collect();
    m.add("COMPLETENESS_METHODS", methods)?;
    Ok(())
}
