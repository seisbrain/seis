//! Bindings of the pickers (``aseis._aseis.pick``).
//!
//! Traces are a sequence of 1-D float64 numpy arrays (any lengths),
//! borrowed without a copy when contiguous (strided ones are copied, at
//! most ``common.MAX_ROWS`` samples each); ``sampling_rate`` holds one rate
//! (Hz) per trace. Windows are in seconds and parameters left ``None``
//! take the Rust defaults (``DEFAULTS``). Traces run in parallel on aseis's
//! pool; results do not depend on the number of threads. Outputs are Rust
//! vectors moved into numpy. Invalid input raises ``ValueError``.

use std::borrow::Cow;

use aseis_pick::error::samples;
use aseis_pick::{
    ArParams, BaerParams, Characteristic, FilterPickerParams, PickError, defaults, par_traces,
};
use numpy::ndarray::{Array2, Ix1};
use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

use crate::common::{Addresses, Columns, MAX_ROWS, array_arg, detach, limit, value_error};

/// The traces and their rates, borrowed.
struct Traces<'py> {
    arrays: Vec<PyReadonlyArray1<'py, f64>>,
    rates: Vec<f64>,
}

impl<'py> Traces<'py> {
    /// Read `traces` (a sequence of arrays) and `sampling_rate` (an array
    /// of one rate per trace).
    fn new(
        traces: &Bound<'py, PyAny>,
        sampling_rate: &Bound<'py, PyAny>,
        name: &str,
    ) -> PyResult<Self> {
        let arrays = arrays(traces, name)?;
        let rates = array_arg::<f64, Ix1>(sampling_rate, "sampling_rate")?;
        let rates = crate::common::view(&rates, "sampling_rate")?.to_vec();
        if rates.len() != arrays.len() {
            return Err(PyValueError::new_err(format!(
                "sampling_rate has {} values but there are {} traces",
                rates.len(),
                arrays.len()
            )));
        }
        Ok(Self { arrays, rates })
    }

    /// The data of each trace (borrowed when contiguous), recording their
    /// addresses as ``<name>[i]``.
    fn data(&self, a: &mut Addresses, name: &str) -> PyResult<Vec<Cow<'_, [f64]>>> {
        slices(&self.arrays, a, name)
    }
}

/// A sequence of 1-D float64 arrays.
fn arrays<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Vec<PyReadonlyArray1<'py, f64>>> {
    if obj.is_instance_of::<pyo3::types::PyString>() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a sequence of 1-D float64 arrays"
        )));
    }
    let items = obj.try_iter().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a sequence of 1-D float64 arrays"))
    })?;
    let mut out = Vec::new();
    for (i, item) in items.enumerate() {
        out.push(array_arg::<f64, Ix1>(&item?, &format!("{name}[{i}]"))?);
    }
    limit(&format!("the number of {name}"), out.len(), MAX_ROWS)?;
    Ok(out)
}

/// Each array's data: borrowed when contiguous, else copied (at most
/// ``MAX_ROWS`` samples, so a broadcast array cannot claim terabytes).
fn slices<'a>(
    arrays: &'a [PyReadonlyArray1<'_, f64>],
    a: &mut Addresses,
    name: &str,
) -> PyResult<Vec<Cow<'a, [f64]>>> {
    arrays
        .iter()
        .enumerate()
        .map(|(i, arr)| {
            let label = format!("{name}[{i}]");
            let v = a.view(arr, &label)?;
            match v.to_slice() {
                Some(s) => Ok(Cow::Borrowed(s)),
                None => {
                    limit(
                        &format!("the samples of strided {label}"),
                        v.len(),
                        MAX_ROWS,
                    )?;
                    Ok(Cow::Owned(v.to_vec()))
                }
            }
        })
        .collect()
}

/// Parameters of the characteristic functions, as given.
#[derive(Default)]
struct MethodArgs {
    sta: Option<f64>,
    lta: Option<f64>,
    ratio: Option<f64>,
    quiet: Option<f64>,
    filter_window: Option<f64>,
    long_window: Option<f64>,
    up_window: Option<f64>,
    trigger_threshold: Option<f64>,
    pick_threshold: Option<f64>,
    period_ratio: Option<i64>,
    legacy_filterpicker110: Option<bool>,
}

impl MethodArgs {
    /// The method `name` with these parameters; parameters the method does
    /// not take raise ``ValueError``.
    fn method(&self, name: &str) -> PyResult<Characteristic> {
        let given: Vec<(&str, bool)> = vec![
            ("sta", self.sta.is_some()),
            ("lta", self.lta.is_some()),
            ("ratio", self.ratio.is_some()),
            ("quiet", self.quiet.is_some()),
            ("filter_window", self.filter_window.is_some()),
            ("long_window", self.long_window.is_some()),
            ("up_window", self.up_window.is_some()),
            ("trigger_threshold", self.trigger_threshold.is_some()),
            ("pick_threshold", self.pick_threshold.is_some()),
            ("period_ratio", self.period_ratio.is_some()),
            (
                "legacy_filterpicker110",
                self.legacy_filterpicker110.is_some(),
            ),
        ];
        let takes: &[&str] = match name {
            "classic" | "recursive" | "delayed" => &["sta", "lta"],
            "carl" => &["sta", "lta", "ratio", "quiet"],
            "z" => &["sta"],
            "filterpicker" => &[
                "filter_window",
                "long_window",
                "up_window",
                "trigger_threshold",
                "pick_threshold",
                "period_ratio",
                "legacy_filterpicker110",
            ],
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown method {name:?}; use one of {METHODS:?}"
                )));
            }
        };
        if let Some((p, _)) = given.iter().find(|(p, g)| *g && !takes.contains(p)) {
            return Err(PyValueError::new_err(format!(
                "method {name:?} takes no parameter {p:?}"
            )));
        }
        let (sta, lta, _, _) = defaults::STA_LTA;
        let sta_lta = || (self.sta.unwrap_or(sta), self.lta.unwrap_or(lta));
        Ok(match name {
            "classic" => {
                let (sta, lta) = sta_lta();
                Characteristic::Classic { sta, lta }
            }
            "recursive" => {
                let (sta, lta) = sta_lta();
                Characteristic::Recursive { sta, lta }
            }
            "delayed" => {
                let (sta, lta) = sta_lta();
                Characteristic::Delayed { sta, lta }
            }
            "carl" => {
                let (sta, lta, ratio, quiet, _, _) = defaults::CARL;
                Characteristic::Carl {
                    sta: self.sta.unwrap_or(sta),
                    lta: self.lta.unwrap_or(lta),
                    ratio: self.ratio.unwrap_or(ratio),
                    quiet: self.quiet.unwrap_or(quiet),
                }
            }
            "z" => Characteristic::Z {
                sta: self.sta.unwrap_or(defaults::Z.0),
            },
            _ => Characteristic::FilterPicker(self.filterpicker()?),
        })
    }

    fn filterpicker(&self) -> PyResult<FilterPickerParams> {
        let d = FilterPickerParams::default();
        let ratio = match self.period_ratio {
            None => d.period_ratio,
            Some(r) => u32::try_from(r).map_err(|_| {
                PyValueError::new_err(format!("period_ratio must be from 2 to 2^32, got {r}"))
            })?,
        };
        Ok(FilterPickerParams {
            filter_window: self.filter_window.unwrap_or(d.filter_window),
            long_window: self.long_window.unwrap_or(d.long_window),
            up_window: self.up_window.unwrap_or(d.up_window),
            trigger_threshold: self.trigger_threshold.unwrap_or(d.trigger_threshold),
            pick_threshold: self.pick_threshold.unwrap_or(d.pick_threshold),
            period_ratio: ratio,
            legacy_filterpicker110: self.legacy_filterpicker110.unwrap_or(false),
        })
    }
}

/// The method names of ``characteristic`` and ``trigger``.
const METHODS: [&str; 6] = [
    "classic",
    "recursive",
    "delayed",
    "carl",
    "z",
    "filterpicker",
];

/// Default trigger thresholds `(on, off)` of a method.
fn thresholds(name: &str) -> (f64, f64) {
    match name {
        "carl" => (defaults::CARL.4, defaults::CARL.5),
        "z" => (defaults::Z.1, defaults::Z.2),
        "filterpicker" => {
            let d = FilterPickerParams::default();
            (d.trigger_threshold, d.trigger_threshold / 2.0)
        }
        _ => (defaults::STA_LTA.2, defaults::STA_LTA.3),
    }
}

/// Characteristic functions of the traces: ``method`` is one of
/// ``"classic"``, ``"recursive"``, ``"delayed"``, ``"carl"``, ``"z"`` and
/// ``"filterpicker"``, with its parameters (others raise ``ValueError``).
/// Returns a list of arrays, or with ``stack`` (traces of one length) one
/// 2-D array. With ``_debug_input_addresses`` returns ``(result,
/// addresses)``.
#[pyfunction]
#[pyo3(signature = (
    traces, sampling_rate, method, *, sta=None, lta=None, ratio=None, quiet=None,
    filter_window=None, long_window=None, up_window=None, trigger_threshold=None,
    pick_threshold=None, period_ratio=None, legacy_filterpicker110=None, stack=false,
    _debug_input_addresses=false
))]
#[allow(clippy::too_many_arguments)]
fn characteristic<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    method: &str,
    sta: Option<f64>,
    lta: Option<f64>,
    ratio: Option<f64>,
    quiet: Option<f64>,
    filter_window: Option<f64>,
    long_window: Option<f64>,
    up_window: Option<f64>,
    trigger_threshold: Option<f64>,
    pick_threshold: Option<f64>,
    period_ratio: Option<i64>,
    legacy_filterpicker110: Option<bool>,
    stack: bool,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let args = MethodArgs {
        sta,
        lta,
        ratio,
        quiet,
        filter_window,
        long_window,
        up_window,
        trigger_threshold,
        pick_threshold,
        period_ratio,
        legacy_filterpicker110,
    };
    let m = args.method(method)?;
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let data = t.data(&mut a, "traces")?;
    let rates = &t.rates;
    let out = if stack {
        let len = data.first().map_or(0, |d| d.len());
        if let Some((i, d)) = data.iter().enumerate().find(|(_, d)| d.len() != len) {
            return Err(PyValueError::new_err(format!(
                "stack needs traces of one length: trace {i} has {} samples, trace 0 {len}",
                d.len()
            )));
        }
        let n = data.len();
        let flat = detach(py, || -> Result<Vec<f64>, PickError> {
            let mut flat = vec![0.0; n * len];
            if len == 0 {
                par_traces(n, |i| m.compute(&data[i], rates[i], &mut []))?;
            } else {
                let results: Vec<Result<(), PickError>> = flat
                    .par_chunks_mut(len)
                    .enumerate()
                    .map(|(i, out)| {
                        m.compute(&data[i], rates[i], out)
                            .map_err(|e| e.in_trace(i))
                    })
                    .collect();
                results.into_iter().collect::<Result<Vec<()>, _>>()?;
            }
            Ok(flat)
        })?
        .map_err(value_error)?;
        let arr = Array2::from_shape_vec((n, len), flat).map_err(value_error)?;
        arr.into_pyarray(py).into_any()
    } else {
        let outs = detach(py, || par_traces(data.len(), |i| m.of(&data[i], rates[i])))?
            .map_err(value_error)?;
        list_of(py, outs)?.into_any()
    };
    with_addresses(py, out, a, _debug_input_addresses)
}

/// A list of arrays, each moved into numpy.
fn list_of(py: Python<'_>, v: Vec<Vec<f64>>) -> PyResult<Bound<'_, PyList>> {
    PyList::new(py, v.into_iter().map(|x| x.into_pyarray(py)))
}

/// `out`, or `(out, addresses)` when recording.
fn with_addresses<'py>(
    py: Python<'py>,
    out: Bound<'py, PyAny>,
    a: Addresses,
    enabled: bool,
) -> PyResult<Bound<'py, PyAny>> {
    if !enabled {
        return Ok(out);
    }
    let d = PyDict::new(py);
    a.attach(&d)?;
    Ok((out, d.get_item("_input_addresses")?)
        .into_pyobject(py)?
        .into_any())
}

/// Triggers of a characteristic function (``characteristic``'s methods and
/// parameters) by ObsPy's ``trigger_onset``: on where it reaches ``on``,
/// off at the last sample before it drops below ``off`` (``None``: the
/// method's defaults, ``DEFAULTS[method]["on"]`` and ``["off"]``);
/// ``max_length`` (s) cuts longer triggers, or with ``delete_long`` drops
/// them. Returns a dict of columns ``trace``, ``on``, ``off`` (samples)
/// and ``strength`` (the function's maximum from on to off).
#[pyfunction]
#[pyo3(signature = (
    traces, sampling_rate, method, *, on=None, off=None, max_length=None, delete_long=false,
    sta=None, lta=None, ratio=None, quiet=None, filter_window=None, long_window=None,
    up_window=None, trigger_threshold=None, pick_threshold=None, period_ratio=None,
    legacy_filterpicker110=None, _debug_input_addresses=false
))]
#[allow(clippy::too_many_arguments)]
fn trigger<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    method: &str,
    on: Option<f64>,
    off: Option<f64>,
    max_length: Option<f64>,
    delete_long: bool,
    sta: Option<f64>,
    lta: Option<f64>,
    ratio: Option<f64>,
    quiet: Option<f64>,
    filter_window: Option<f64>,
    long_window: Option<f64>,
    up_window: Option<f64>,
    trigger_threshold: Option<f64>,
    pick_threshold: Option<f64>,
    period_ratio: Option<i64>,
    legacy_filterpicker110: Option<bool>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let args = MethodArgs {
        sta,
        lta,
        ratio,
        quiet,
        filter_window,
        long_window,
        up_window,
        trigger_threshold,
        pick_threshold,
        period_ratio,
        legacy_filterpicker110,
    };
    let m = args.method(method)?;
    let (d_on, d_off) = thresholds(method);
    let (on, off) = (on.unwrap_or(d_on), off.unwrap_or(d_off));
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let data = t.data(&mut a, "traces")?;
    let rates = &t.rates;
    let per_trace = detach(py, || {
        par_traces(data.len(), |i| {
            let cf = m.of(&data[i], rates[i])?;
            let max_len = max_length
                .map(|s| samples("max_length", s, rates[i], 0))
                .transpose()?;
            let trig = aseis_pick::trigger_onset(&cf, on, off, max_len, delete_long)?;
            Ok(trig
                .into_iter()
                .map(|t| {
                    let s = cf[t.on..=t.off]
                        .iter()
                        .fold(f64::NEG_INFINITY, |m, &v| m.max(v));
                    (t.on as i64, t.off as i64, s)
                })
                .collect::<Vec<_>>())
        })
    })?
    .map_err(value_error)?;
    let (mut trace, mut on_i, mut off_i, mut strength) = (vec![], vec![], vec![], vec![]);
    for (i, rows) in per_trace.into_iter().enumerate() {
        for (a, b, s) in rows {
            trace.push(i as i64);
            on_i.push(a);
            off_i.push(b);
            strength.push(s);
        }
    }
    let out = Columns::new(py);
    out.put("trace", trace)?
        .put("on", on_i)?
        .put("off", off_i)?
        .put("strength", strength)?;
    let out = out.into_dict();
    a.attach(&out)?;
    Ok(out)
}

/// FilterPicker (Lomax et al., 2012) on each trace. Returns a dict of
/// columns per pick: ``trace``, ``index`` (pick sample), ``trigger``
/// (trigger sample), ``uncertainty`` (s), ``polarity`` (1, -1, 0),
/// ``strength``, ``band`` and ``period`` (s) of the trigger band; with
/// ``characteristic``, also ``characteristic`` (a list of the summary
/// functions).
#[pyfunction]
#[pyo3(signature = (
    traces, sampling_rate, *, filter_window=None, long_window=None, up_window=None,
    trigger_threshold=None, pick_threshold=None, period_ratio=None,
    legacy_filterpicker110=None, characteristic=false, _debug_input_addresses=false
))]
#[allow(clippy::too_many_arguments)]
fn filterpicker<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    filter_window: Option<f64>,
    long_window: Option<f64>,
    up_window: Option<f64>,
    trigger_threshold: Option<f64>,
    pick_threshold: Option<f64>,
    period_ratio: Option<i64>,
    legacy_filterpicker110: Option<bool>,
    characteristic: bool,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let p = MethodArgs {
        filter_window,
        long_window,
        up_window,
        trigger_threshold,
        pick_threshold,
        period_ratio,
        legacy_filterpicker110,
        ..Default::default()
    }
    .filterpicker()?;
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let data = t.data(&mut a, "traces")?;
    let rates = &t.rates;
    let results = detach(py, || {
        par_traces(data.len(), |i| {
            let delta = 1.0 / aseis_pick::error::rate(rates[i])?;
            let mut cf = if characteristic {
                vec![0.0; data[i].len()]
            } else {
                Vec::new()
            };
            let cf_out = characteristic.then_some(&mut cf[..]);
            let picks = aseis_pick::filterpicker(&data[i], delta, &p, cf_out)?;
            Ok((picks, cf))
        })
    })?
    .map_err(value_error)?;
    let mut c = PickColumns::default();
    let mut cfs = Vec::new();
    for (i, (picks, cf)) in results.into_iter().enumerate() {
        for pk in picks {
            c.trace.push(i as i64);
            c.index.push(pk.index as i64);
            c.trigger.push(pk.trigger as i64);
            c.uncertainty.push(pk.uncertainty);
            c.polarity.push(pk.polarity as i64);
            c.strength.push(pk.strength);
            c.band.push(pk.band as i64);
            c.period.push(pk.period);
        }
        cfs.push(cf);
    }
    let out = Columns::new(py);
    out.put("trace", c.trace)?
        .put("index", c.index)?
        .put("trigger", c.trigger)?
        .put("uncertainty", c.uncertainty)?
        .put("polarity", c.polarity)?
        .put("strength", c.strength)?
        .put("band", c.band)?
        .put("period", c.period)?;
    let out = out.into_dict();
    if characteristic {
        out.set_item("characteristic", list_of(py, cfs)?)?;
    }
    a.attach(&out)?;
    Ok(out)
}

#[derive(Default)]
struct PickColumns {
    trace: Vec<i64>,
    index: Vec<i64>,
    trigger: Vec<i64>,
    uncertainty: Vec<f64>,
    polarity: Vec<i64>,
    strength: Vec<f64>,
    band: Vec<i64>,
    period: Vec<f64>,
}

/// The Baer-Kradolfer P pick (ObsPy ``pk_baer``) of each trace: at most one
/// per trace. Windows in seconds (rounded to samples). Returns a dict of
/// columns ``trace``, ``index``, ``polarity`` (1, -1, 0), ``quality`` (0
/// best to 4) and ``amplitude_ratio``; with ``characteristic`` also the
/// functions (up to each pick).
#[pyfunction]
#[pyo3(signature = (
    traces, sampling_rate, *, max_down=None, min_up=None, trigger_threshold=None,
    update_threshold=None, noise_window=None, amplitude_window=None, characteristic=false,
    _debug_input_addresses=false
))]
#[allow(clippy::too_many_arguments)]
fn baer<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    max_down: Option<f64>,
    min_up: Option<f64>,
    trigger_threshold: Option<f64>,
    update_threshold: Option<f64>,
    noise_window: Option<f64>,
    amplitude_window: Option<f64>,
    characteristic: bool,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = defaults::BAER;
    let (down, up) = (max_down.unwrap_or(d.0), min_up.unwrap_or(d.1));
    let (thr1, thr2) = (
        trigger_threshold.unwrap_or(d.2),
        update_threshold.unwrap_or(d.3),
    );
    let (noise, amp) = (noise_window.unwrap_or(d.4), amplitude_window.unwrap_or(d.5));
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let data = t.data(&mut a, "traces")?;
    let rates = &t.rates;
    let results = detach(py, || {
        par_traces(data.len(), |i| {
            let r = aseis_pick::error::rate(rates[i])?;
            let p = BaerParams {
                max_down: samples("max_down", down, r, 0)?,
                min_up: samples("min_up", up, r, 0)?,
                trigger_threshold: thr1,
                update_threshold: thr2,
                noise_window: samples("noise_window", noise, r, 0)?,
                amplitude_window: samples("amplitude_window", amp, r, 0)?,
            };
            let mut cf = if characteristic {
                vec![0.0; data[i].len()]
            } else {
                Vec::new()
            };
            let cf_out = characteristic.then_some(&mut cf[..]);
            Ok((aseis_pick::baer(&data[i], r, &p, cf_out)?, cf))
        })
    })?
    .map_err(value_error)?;
    let (mut trace, mut index, mut pol, mut q, mut ratio) =
        (vec![], vec![], vec![], vec![], vec![]);
    let mut cfs = Vec::new();
    for (i, (pk, cf)) in results.into_iter().enumerate() {
        if let Some(pk) = pk {
            trace.push(i as i64);
            index.push(pk.index as i64);
            pol.push(pk.polarity as i64);
            q.push(pk.quality as i64);
            ratio.push(pk.amplitude_ratio);
        }
        cfs.push(cf);
    }
    let out = Columns::new(py);
    out.put("trace", trace)?
        .put("index", index)?
        .put("polarity", pol)?
        .put("quality", q)?
        .put("amplitude_ratio", ratio)?;
    let out = out.into_dict();
    if characteristic {
        out.set_item("characteristic", list_of(py, cfs)?)?;
    }
    a.attach(&out)?;
    Ok(out)
}

/// AR-AIC P and S picks (ObsPy ``ar_pick``) of three-component stations:
/// ``z``, ``n`` and ``e`` are sequences of traces (station ``i`` is
/// ``z[i]``, ``n[i]``, ``e[i]``, of one length). Returns a dict of columns
/// per station: ``p`` and ``s`` (samples, -1 for none) and
/// ``s_component`` (1: ``n``, 2: ``e``).
#[pyfunction]
#[pyo3(signature = (
    z, n, e, sampling_rate, *, low=None, high=None, lta_p=None, sta_p=None, lta_s=None,
    sta_s=None, order_p=None, order_s=None, window_p=None, window_s=None, s_pick=None,
    legacy_obspy=None, _debug_input_addresses=false
))]
#[allow(clippy::too_many_arguments)]
fn ar_aic<'py>(
    py: Python<'py>,
    z: &Bound<'py, PyAny>,
    n: &Bound<'py, PyAny>,
    e: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    low: Option<f64>,
    high: Option<f64>,
    lta_p: Option<f64>,
    sta_p: Option<f64>,
    lta_s: Option<f64>,
    sta_s: Option<f64>,
    order_p: Option<i64>,
    order_s: Option<i64>,
    window_p: Option<f64>,
    window_s: Option<f64>,
    s_pick: Option<bool>,
    legacy_obspy: Option<bool>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = ArParams::default();
    let order = |name: &str, v: Option<i64>, default: usize| -> PyResult<usize> {
        v.map_or(Ok(default), |v| {
            usize::try_from(v)
                .map_err(|_| PyValueError::new_err(format!("{name} must not be negative, got {v}")))
        })
    };
    let p = ArParams {
        low: low.unwrap_or(d.low),
        high: high.unwrap_or(d.high),
        lta_p: lta_p.unwrap_or(d.lta_p),
        sta_p: sta_p.unwrap_or(d.sta_p),
        lta_s: lta_s.unwrap_or(d.lta_s),
        sta_s: sta_s.unwrap_or(d.sta_s),
        order_p: order("order_p", order_p, d.order_p)?,
        order_s: order("order_s", order_s, d.order_s)?,
        window_p: window_p.unwrap_or(d.window_p),
        window_s: window_s.unwrap_or(d.window_s),
        s_pick: s_pick.unwrap_or(d.s_pick),
        legacy_obspy: legacy_obspy.unwrap_or(d.legacy_obspy),
    };
    let t = Traces::new(z, sampling_rate, "z")?;
    let (an, ae) = (arrays(n, "n")?, arrays(e, "e")?);
    for (name, v) in [("n", &an), ("e", &ae)] {
        if v.len() != t.arrays.len() {
            return Err(PyValueError::new_err(format!(
                "{name} has {} traces but z has {}",
                v.len(),
                t.arrays.len()
            )));
        }
    }
    let mut a = Addresses::new(_debug_input_addresses);
    let dz = t.data(&mut a, "z")?;
    let dn = slices(&an, &mut a, "n")?;
    let de = slices(&ae, &mut a, "e")?;
    let rates = &t.rates;
    let picks = detach(py, || {
        par_traces(dz.len(), |i| {
            aseis_pick::ar_aic(&dz[i], &dn[i], &de[i], rates[i], &p)
        })
    })?
    .map_err(value_error)?;
    let idx = |v: Option<usize>| v.map_or(-1, |k| k as i64);
    let out = Columns::new(py);
    out.put("p", picks.iter().map(|r| idx(r.p)).collect::<Vec<_>>())?
        .put("s", picks.iter().map(|r| idx(r.s)).collect::<Vec<_>>())?
        .put(
            "s_component",
            picks
                .iter()
                .map(|r| r.s_component as i64)
                .collect::<Vec<_>>(),
        )?;
    let out = out.into_dict();
    a.attach(&out)?;
    Ok(out)
}

/// The AIC function of Maeda (1985) (ObsPy ``aic_simple``) of each trace,
/// as a list of arrays.
#[pyfunction]
fn aic<'py>(py: Python<'py>, traces: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyList>> {
    let arrays = arrays(traces, "traces")?;
    let data = slices(&arrays, &mut Addresses::new(false), "traces")?;
    let outs = detach(py, || {
        par_traces(data.len(), |i| {
            let mut out = vec![0.0; data[i].len()];
            aseis_pick::aic(&data[i], &mut out)?;
            Ok(out)
        })
    })?
    .map_err(value_error)?;
    list_of(py, outs)
}

/// AIC onsets (``aseis_pick::refine``) near the samples ``index`` of the
/// traces ``trace`` (``before`` and ``after`` in seconds; ``None``: the
/// defaults). Returns the new samples, -1 where none is found (a window
/// of fewer than four samples, an index outside its trace, constant
/// data).
#[pyfunction]
#[pyo3(signature = (traces, sampling_rate, trace, index, *, before=None, after=None))]
#[allow(clippy::too_many_arguments)]
fn refine<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    trace: &Bound<'py, PyAny>,
    index: &Bound<'py, PyAny>,
    before: Option<f64>,
    after: Option<f64>,
) -> PyResult<Bound<'py, numpy::PyArray1<i64>>> {
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let data = t.data(&mut Addresses::new(false), "traces")?;
    let (tr, ix) = (
        array_arg::<i64, Ix1>(trace, "trace")?,
        array_arg::<i64, Ix1>(index, "index")?,
    );
    let (tr, ix) = (
        crate::common::view(&tr, "trace")?,
        crate::common::view(&ix, "index")?,
    );
    let n = crate::common::same_len(&[("trace", tr.len()), ("index", ix.len())], MAX_ROWS)?;
    if let Some(&bad) = tr.iter().find(|&&k| k < 0 || k as usize >= data.len()) {
        return Err(PyValueError::new_err(format!(
            "trace {bad} is not one of the {} traces",
            data.len()
        )));
    }
    let (d_before, d_after) = defaults::REFINE;
    let (before, after) = (before.unwrap_or(d_before), after.unwrap_or(d_after));
    let rates = &t.rates;
    let out = detach(py, || {
        par_traces(n, |k| {
            let i = tr[k] as usize;
            let r = aseis_pick::error::rate(rates[i])?;
            let (b, a) = (
                samples("before", before, r, 0)?,
                samples("after", after, r, 0)?,
            );
            let Ok(at) = usize::try_from(ix[k]) else {
                return Ok(-1);
            };
            Ok(aseis_pick::refine(&data[i], at, b, a)?.map_or(-1, |v| v as i64))
        })
    })?
    .map_err(value_error)?;
    Ok(out.into_pyarray(py))
}

/// The Rust defaults by method, with the Python-level ``phases`` rule.
fn defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    let (sta, lta, on, off) = defaults::STA_LTA;
    for name in ["classic", "recursive", "delayed"] {
        let m = PyDict::new(py);
        m.set_item("sta", sta)?;
        m.set_item("lta", lta)?;
        m.set_item("on", on)?;
        m.set_item("off", off)?;
        d.set_item(name, m)?;
    }
    let (sta, lta, ratio, quiet, on, off) = defaults::CARL;
    let m = PyDict::new(py);
    m.set_item("sta", sta)?;
    m.set_item("lta", lta)?;
    m.set_item("ratio", ratio)?;
    m.set_item("quiet", quiet)?;
    m.set_item("on", on)?;
    m.set_item("off", off)?;
    d.set_item("carl", m)?;
    let (sta, on, off) = defaults::Z;
    let m = PyDict::new(py);
    m.set_item("sta", sta)?;
    m.set_item("on", on)?;
    m.set_item("off", off)?;
    d.set_item("z", m)?;
    let f = FilterPickerParams::default();
    let m = PyDict::new(py);
    m.set_item("filter_window", f.filter_window)?;
    m.set_item("long_window", f.long_window)?;
    m.set_item("up_window", f.up_window)?;
    m.set_item("trigger_threshold", f.trigger_threshold)?;
    m.set_item("pick_threshold", f.pick_threshold)?;
    m.set_item("period_ratio", f.period_ratio)?;
    m.set_item("legacy_filterpicker110", f.legacy_filterpicker110)?;
    let (on, off) = thresholds("filterpicker");
    m.set_item("on", on)?;
    m.set_item("off", off)?;
    d.set_item("filterpicker", m)?;
    let b = defaults::BAER;
    let m = PyDict::new(py);
    m.set_item("max_down", b.0)?;
    m.set_item("min_up", b.1)?;
    m.set_item("trigger_threshold", b.2)?;
    m.set_item("update_threshold", b.3)?;
    m.set_item("noise_window", b.4)?;
    m.set_item("amplitude_window", b.5)?;
    d.set_item("baer", m)?;
    let r = ArParams::default();
    let m = PyDict::new(py);
    m.set_item("low", r.low)?;
    m.set_item("high", r.high)?;
    m.set_item("lta_p", r.lta_p)?;
    m.set_item("sta_p", r.sta_p)?;
    m.set_item("lta_s", r.lta_s)?;
    m.set_item("sta_s", r.sta_s)?;
    m.set_item("order_p", r.order_p)?;
    m.set_item("order_s", r.order_s)?;
    m.set_item("window_p", r.window_p)?;
    m.set_item("window_s", r.window_s)?;
    m.set_item("s_pick", r.s_pick)?;
    m.set_item("legacy_obspy", r.legacy_obspy)?;
    d.set_item("ar_aic", m)?;
    let (before, after) = defaults::REFINE;
    let m = PyDict::new(py);
    m.set_item("before", before)?;
    m.set_item("after", after)?;
    d.set_item("refine", m)?;
    let m = PyDict::new(py);
    m.set_item("max_length", py.None())?;
    m.set_item("delete_long", false)?;
    d.set_item("trigger", m)?;
    // Phase hint by the last letter of the channel code; other components
    // are not picked (Python API).
    let m = PyDict::new(py);
    m.set_item("Z", "P")?;
    d.set_item("phases", m)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(characteristic, m)?)?;
    m.add_function(wrap_pyfunction!(trigger, m)?)?;
    m.add_function(wrap_pyfunction!(filterpicker, m)?)?;
    m.add_function(wrap_pyfunction!(baer, m)?)?;
    m.add_function(wrap_pyfunction!(ar_aic, m)?)?;
    m.add_function(wrap_pyfunction!(aic, m)?)?;
    m.add_function(wrap_pyfunction!(refine, m)?)?;
    m.add("METHODS", METHODS.to_vec())?;
    m.add("DEFAULTS", defaults(m.py())?)?;
    Ok(())
}
