//! Binding of the scan of local slopes (``seis._seis.slopes``, crate
//! ``seis-slopes``).

use numpy::ndarray::Ix2;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seis_slopes::{MAX_SLOPES, MAX_WORK, Params};

use crate::common::{Addresses, Columns, array_arg, count, detach, functions, value_error};

/// Error unless `local_slopes` can scan a record of ``channels`` and
/// ``samples`` with these parameters: to check before samples are read.
#[pyfunction]
#[pyo3(signature = (
    channels, samples, slope_min, slope_max, *, channel_step, sample_step, window_channels,
    window_samples,
))]
#[allow(clippy::too_many_arguments)]
fn check_params(
    channels: usize,
    samples: usize,
    slope_min: f64,
    slope_max: f64,
    channel_step: f64,
    sample_step: f64,
    window_channels: i64,
    window_samples: i64,
) -> PyResult<()> {
    let params = Params {
        slope_min,
        slope_max,
        channel_step,
        sample_step,
        window_channels: count("window_channels", window_channels)?,
        window_samples: count("window_samples", window_samples)?,
    };
    seis_slopes::check((channels, samples), &params).map_err(value_error)
}

/// The local slopes of ``data`` (float64, a row per channel, any strides,
/// borrowed), sampled every ``sample_step`` (s) at channels ``channel_step``
/// (m) apart, between ``slope_min`` and ``slope_max`` (s/m), over windows of
/// ``window_channels`` and ``window_samples``. Returns a dict of ``slope``
/// (s/m) and ``semblance`` in the shape of ``data``, NaN where there is
/// nothing to measure; with ``_debug_input_addresses``, also
/// ``_input_addresses``, the data address Rust read.
#[pyfunction]
#[pyo3(signature = (
    data, slope_min, slope_max, *, channel_step, sample_step, window_channels, window_samples,
    _debug_input_addresses=false,
))]
#[allow(clippy::too_many_arguments)]
fn local_slopes<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    slope_min: f64,
    slope_max: f64,
    channel_step: f64,
    sample_step: f64,
    window_channels: i64,
    window_samples: i64,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let params = Params {
        slope_min,
        slope_max,
        channel_step,
        sample_step,
        window_channels: count("window_channels", window_channels)?,
        window_samples: count("window_samples", window_samples)?,
    };
    let data = array_arg::<f64, Ix2>(data, "data")?;
    let mut addresses = Addresses::new(_debug_input_addresses);
    let view = addresses.view(&data, "data")?;
    let out = detach(py, || seis_slopes::local_slopes(view, &params))?.map_err(value_error)?;
    let columns = Columns::new(py);
    columns
        .put_array("slope", out.slope)?
        .put_array("semblance", out.semblance)?;
    let out = columns.into_dict();
    addresses.attach(&out)?;
    Ok(out)
}

/// The ``seis._seis.slopes`` module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; check_params, local_slopes);
    let limits = PyDict::new(m.py());
    limits.set_item("max_slopes", MAX_SLOPES)?;
    limits.set_item("max_work", MAX_WORK)?;
    m.add("LIMITS", limits)?;
    Ok(())
}
