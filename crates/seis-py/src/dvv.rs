//! Bindings of the dv/v measurements (``seis._seis.dvv``, crate
//! ``seis-dvv``).
//!
//! Each function takes the reference (1-D float64) and the current traces
//! (2-D float64, one trace per row, as long as the reference), both read
//! as views without a copy, the sampling rate (Hz) and the lag of the
//! first sample (s). Parameters are keyword arguments (``**params``);
//! those left ``None`` take the Rust defaults (``DEFAULTS[method]``), and
//! ``check_params(method, **params)`` checks them without data. Current
//! traces run in parallel on seis's pool; results do not depend on the
//! number of threads. Outputs are Rust vectors and arrays moved into
//! numpy, and WCC's two per-call bounds as floats.

use numpy::{Ix1, Ix2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seis_dvv::{
    Input, MAX_DTW_CELLS, MAX_SPECTRUM_VALUES, MAX_STRETCH, STATUS, Side, dtw, mwcs, stretching,
    wcc,
};

use crate::common::settings::{Setting, Settings, apply, dump, expected};
use crate::common::{Addresses, array_arg, columns, detach, functions, settings, value_error};

/// [`Side`] by name.
struct SideName(Side);

impl From<Side> for SideName {
    fn from(s: Side) -> Self {
        Self(s)
    }
}

impl From<SideName> for Side {
    fn from(s: SideName) -> Self {
        s.0
    }
}

impl Setting for SideName {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let text: String = value
            .extract()
            .map_err(|_| expected(name, "a str", value))?;
        Side::from_name(&text)
            .map(Self)
            .map_err(|e| value_error(format!("{name}: {e}")))
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.name().to_string().put(py)
    }
}

settings! { stretching::Params {
    lag_window, side as SideName, max_dvv, n_stretch, freqmin, freqmax,
} }

settings! { mwcs::Params {
    lag_window, side as SideName, window_length, window_step, freqmin, freqmax,
    smoothing_half_window, min_coherence, max_delay_error, max_dvv, fit_intercept,
} }

settings! { wcc::Params {
    lag_window, side as SideName, window_length, window_step, max_dvv, fit_intercept,
} }

settings! { dtw::Params {
    lag_window, side as SideName, max_dvv, b, fit_intercept,
} }

/// The parameters of `method` from the keywords of `function`, with
/// `validate` applied.
fn params<P: Settings + Default>(
    params: Option<&Bound<'_, PyDict>>,
    function: &str,
    validate: fn(&P) -> seis_dvv::Result<()>,
) -> PyResult<P> {
    let mut p = P::default();
    apply(&mut p, params, function)?;
    validate(&p).map_err(value_error)?;
    Ok(p)
}

/// The waveforms of a call, borrowed, with their addresses recorded.
struct Waveforms<'py> {
    reference: numpy::PyReadonlyArray<'py, f64, Ix1>,
    current: numpy::PyReadonlyArray<'py, f64, Ix2>,
}

impl<'py> Waveforms<'py> {
    fn new(reference: &Bound<'py, PyAny>, current: &Bound<'py, PyAny>) -> PyResult<Self> {
        Ok(Self {
            reference: array_arg(reference, "reference")?,
            current: array_arg(current, "current")?,
        })
    }

    fn input(&self, a: &mut Addresses, sampling_rate: f64, start_lag: f64) -> PyResult<Input<'_>> {
        Ok(Input {
            reference: a.view(&self.reference, "reference")?,
            current: a.view(&self.current, "current")?,
            sampling_rate,
            start_lag,
        })
    }
}

/// Check the keyword parameters of ``method`` (``"stretching"``,
/// ``"mwcs"``, ``"wcc"`` or ``"dtw"``) without data: ``TypeError`` for an
/// unknown name, ``ValueError`` for a bad value.
#[pyfunction]
#[pyo3(signature = (method, **params))]
fn check_params(method: &str, params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    match method {
        "stretching" => self::params(params, method, stretching::Params::validate).map(drop),
        "mwcs" => self::params(params, method, mwcs::Params::validate).map(drop),
        "wcc" => self::params(params, method, wcc::Params::validate).map(drop),
        "dtw" => self::params(params, method, dtw::Params::validate).map(drop),
        _ => Err(value_error(format!(
            "method must be 'stretching', 'mwcs', 'wcc' or 'dtw', not {method:?}"
        ))),
    }
}

/// dv/v by stretching (see the crate ``seis-dvv``). Returns a dict of
/// ``dvv``, ``dvv_error``, ``cc`` (float64) and ``status`` (int64), one
/// value per current trace.
#[pyfunction(name = "stretching")]
#[pyo3(signature = (reference, current, sampling_rate, start_lag, _debug_input_addresses=false, **params))]
fn stretching_py<'py>(
    py: Python<'py>,
    reference: &Bound<'py, PyAny>,
    current: &Bound<'py, PyAny>,
    sampling_rate: f64,
    start_lag: f64,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, "stretching", stretching::Params::validate)?;
    let mut a = Addresses::new(_debug_input_addresses);
    let w = Waveforms::new(reference, current)?;
    let input = w.input(&mut a, sampling_rate, start_lag)?;
    let m = detach(py, || stretching(&input, &p))?.map_err(value_error)?;
    let out = columns!(py, m; dvv, dvv_error, cc, status).into_dict();
    a.attach(&out)?;
    Ok(out)
}

/// dv/v by MWCS. Returns a dict of ``dvv``, ``dvv_error``, ``intercept``,
/// ``coherence``, ``n_windows`` and ``status`` (one per current trace),
/// ``window_lag`` (one per window) and ``delay``, ``delay_error``,
/// ``window_coherence`` and ``used`` (traces x windows).
#[pyfunction(name = "mwcs")]
#[pyo3(signature = (reference, current, sampling_rate, start_lag, _debug_input_addresses=false, **params))]
fn mwcs_py<'py>(
    py: Python<'py>,
    reference: &Bound<'py, PyAny>,
    current: &Bound<'py, PyAny>,
    sampling_rate: f64,
    start_lag: f64,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, "mwcs", mwcs::Params::validate)?;
    let mut a = Addresses::new(_debug_input_addresses);
    let w = Waveforms::new(reference, current)?;
    let input = w.input(&mut a, sampling_rate, start_lag)?;
    let m = detach(py, || mwcs(&input, &p))?.map_err(value_error)?;
    let out = columns!(py, m; dvv, dvv_error, intercept, coherence, n_windows, status,
        window_lag, array delay, array delay_error, array window_coherence, array used)
    .into_dict();
    a.attach(&out)?;
    Ok(out)
}

/// dv/v by WCC. Returns a dict of ``dvv``, ``dvv_error``, ``intercept``,
/// ``cc``, ``n_windows`` and ``status`` (one per current trace),
/// ``window_lag`` and ``window_frequency`` (one per window), ``delay``,
/// ``window_cc``, ``at_bound`` and ``used`` (traces x windows), and the
/// floats ``max_dvv`` (searched) and ``default_max_dvv``.
#[pyfunction(name = "wcc")]
#[pyo3(signature = (reference, current, sampling_rate, start_lag, _debug_input_addresses=false, **params))]
fn wcc_py<'py>(
    py: Python<'py>,
    reference: &Bound<'py, PyAny>,
    current: &Bound<'py, PyAny>,
    sampling_rate: f64,
    start_lag: f64,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, "wcc", wcc::Params::validate)?;
    let mut a = Addresses::new(_debug_input_addresses);
    let w = Waveforms::new(reference, current)?;
    let input = w.input(&mut a, sampling_rate, start_lag)?;
    let m = detach(py, || wcc(&input, &p))?.map_err(value_error)?;
    let out = columns!(py, m; dvv, dvv_error, intercept, cc, n_windows, status,
        window_lag, window_frequency, array delay, array window_cc, array at_bound, array used,
        scalar max_dvv, scalar default_max_dvv)
    .into_dict();
    a.attach(&out)?;
    Ok(out)
}

/// dv/v by DTW. Returns a dict of ``dvv``, ``dvv_error``, ``intercept``,
/// ``distance`` and ``status`` (one per current trace), ``lag`` (one per
/// window sample) and ``shift`` (traces x samples).
#[pyfunction(name = "dtw")]
#[pyo3(signature = (reference, current, sampling_rate, start_lag, _debug_input_addresses=false, **params))]
fn dtw_py<'py>(
    py: Python<'py>,
    reference: &Bound<'py, PyAny>,
    current: &Bound<'py, PyAny>,
    sampling_rate: f64,
    start_lag: f64,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, "dtw", dtw::Params::validate)?;
    let mut a = Addresses::new(_debug_input_addresses);
    let w = Waveforms::new(reference, current)?;
    let input = w.input(&mut a, sampling_rate, start_lag)?;
    let m = detach(py, || dtw(&input, &p))?.map_err(value_error)?;
    let out =
        columns!(py, m; dvv, dvv_error, intercept, distance, status, lag, array shift).into_dict();
    a.attach(&out)?;
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; stretching_py, mwcs_py, wcc_py, dtw_py, check_params);
    let py = m.py();
    let defaults = PyDict::new(py);
    defaults.set_item("stretching", dump(py, &stretching::Params::default())?)?;
    defaults.set_item("mwcs", dump(py, &mwcs::Params::default())?)?;
    defaults.set_item("wcc", dump(py, &wcc::Params::default())?)?;
    defaults.set_item("dtw", dump(py, &dtw::Params::default())?)?;
    m.add("DEFAULTS", defaults)?;
    let status = PyDict::new(py);
    for (code, meaning) in STATUS {
        status.set_item(code as i64, meaning)?;
    }
    m.add("STATUS", status)?;
    let limits = PyDict::new(py);
    limits.set_item("max_dtw_cells", MAX_DTW_CELLS)?;
    limits.set_item("max_spectrum_values", MAX_SPECTRUM_VALUES)?;
    limits.set_item("max_stretch", MAX_STRETCH)?;
    m.add("LIMITS", limits)?;
    Ok(())
}
