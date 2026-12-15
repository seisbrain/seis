//! Bindings of the pickers (``aseis._aseis.pick``).
//!
//! Traces are a sequence of 1-D float64 numpy arrays (any lengths),
//! borrowed without a copy when contiguous (strided ones are copied, at
//! most ``common.MAX_ROWS`` samples each); ``sampling_rate`` holds one rate
//! (Hz) per trace. Windows are in seconds; parameters are keyword
//! arguments (``**params``) and those left ``None`` take the Rust defaults
//! (``DEFAULTS``, by section); ``check_params`` checks them without data.
//! Traces run in parallel on aseis's pool; results do not depend on the
//! number of threads. Outputs are Rust vectors moved into numpy. Unknown
//! parameters raise ``TypeError``, other invalid input ``ValueError``.

use std::borrow::Cow;

use aseis_pick::error::samples;
use aseis_pick::{
    ArParams, BaerParams, Characteristic, FilterPickerParams, PickError, defaults, par_traces,
};
use numpy::ndarray::{Array2, Ix1};
use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

use crate::common::settings::{
    Setting, Settings, apply, apply_with, dump, skip_none, unexpected_keyword,
};
use crate::common::{
    Addresses, Columns, MAX_ROWS, array_arg, columns, detach, functions, limit, settings,
    value_error,
};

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
            return Err(value_error(format!(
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
        return Err(value_error(format!(
            "{name} must be a sequence of 1-D float64 arrays"
        )));
    }
    let items = obj
        .try_iter()
        .map_err(|_| value_error(format!("{name} must be a sequence of 1-D float64 arrays")))?;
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

/// Windows (s) of the classic, recursive and delayed STA/LTA.
struct StaLta {
    sta: f64,
    lta: f64,
}

/// Parameters of carlSTAtrig.
struct Carl {
    sta: f64,
    lta: f64,
    ratio: f64,
    quiet: f64,
}

/// The window (s) of the Z-detector.
struct ZDetector {
    sta: f64,
}

/// Trigger thresholds of a characteristic function.
struct Thresholds {
    on: f64,
    off: f64,
}

/// The trigger length limit (s) and whether longer triggers are dropped.
struct TriggerLength {
    max_length: Option<f64>,
    delete_long: bool,
}

/// Windows (s) and thresholds of the Baer-Kradolfer picker.
struct Baer {
    max_down: f64,
    min_up: f64,
    trigger_threshold: f64,
    update_threshold: f64,
    noise_window: f64,
    amplitude_window: f64,
}

/// The AIC refinement window (s).
struct Refine {
    before: f64,
    after: f64,
}

settings! { StaLta { sta, lta } }
settings! { Carl { sta, lta, ratio, quiet } }
settings! { ZDetector { sta } }
settings! { FilterPickerParams {
    filter_window, long_window, up_window, trigger_threshold, pick_threshold,
    period_ratio as PeriodRatio, legacy_filterpicker110,
} }
settings! { Thresholds { on, off } }
settings! { TriggerLength { max_length, delete_long } }
settings! { Baer {
    max_down, min_up, trigger_threshold, update_threshold, noise_window, amplitude_window,
} }
settings! { ArParams {
    low, high, lta_p, sta_p, lta_s, sta_s, order_p, order_s, window_p, window_s, s_pick,
    legacy_obspy,
} }
settings! { Refine { before, after } }

/// FilterPicker's ``period_ratio`` (the ratio of successive band periods).
struct PeriodRatio(u32);

impl From<u32> for PeriodRatio {
    fn from(v: u32) -> Self {
        Self(v)
    }
}

impl From<PeriodRatio> for u32 {
    fn from(v: PeriodRatio) -> Self {
        v.0
    }
}

impl Setting for PeriodRatio {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let r = i64::get(value, name)?;
        u32::try_from(r)
            .map(Self)
            .map_err(|_| value_error(format!("{name} must be from 2 to 2^32, got {r}")))
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        i64::from(self.0).put(py)
    }
}

/// The parameter names of every characteristic method.
const METHOD_PARAMS: &[&[&str]] = &[
    StaLta::NAMES,
    Carl::NAMES,
    ZDetector::NAMES,
    FilterPickerParams::NAMES,
];

/// The setting names of `S` (for a value whose type is inferred).
fn names_of<S: Settings>(_: &S) -> &'static [&'static str] {
    S::NAMES
}

/// The characteristic method `name` with its parameters from `params`
/// (keyword arguments of `function`); `extra` takes the other parameters
/// the function has (returning false for a name it does not take). The
/// parameter of another method is ``ValueError``, any other name
/// ``TypeError``.
fn method(
    name: &str,
    params: Option<&Bound<'_, PyDict>>,
    function: &str,
    extra_names: impl Fn(&str) -> bool,
    mut extra: impl FnMut(&str, &Bound<'_, PyAny>) -> PyResult<bool>,
) -> PyResult<Characteristic> {
    let unknown = |p: &str| {
        if METHOD_PARAMS.iter().any(|names| names.contains(&p)) {
            value_error(format!("method {name:?} takes no parameter {p:?}"))
        } else {
            unexpected_keyword(function, p)
        }
    };
    macro_rules! with {
        ($cfg:expr) => {{
            let mut c = $cfg;
            let names = names_of(&c);
            let known = |n: &str| names.contains(&n) || extra_names(n);
            let set = |n: &str, v: &Bound<'_, PyAny>| Ok(c.set(n, v)? || extra(n, v)?);
            apply_with(params, skip_none(known, set), unknown)?;
            c
        }};
    }
    let (sta, lta, _, _) = defaults::STA_LTA;
    Ok(match name {
        "classic" => {
            let StaLta { sta, lta } = with!(StaLta { sta, lta });
            Characteristic::Classic { sta, lta }
        }
        "recursive" => {
            let StaLta { sta, lta } = with!(StaLta { sta, lta });
            Characteristic::Recursive { sta, lta }
        }
        "delayed" => {
            let StaLta { sta, lta } = with!(StaLta { sta, lta });
            Characteristic::Delayed { sta, lta }
        }
        "carl" => {
            let (sta, lta, ratio, quiet, _, _) = defaults::CARL;
            let c = with!(Carl {
                sta,
                lta,
                ratio,
                quiet
            });
            Characteristic::Carl {
                sta: c.sta,
                lta: c.lta,
                ratio: c.ratio,
                quiet: c.quiet,
            }
        }
        "z" => Characteristic::Z {
            sta: with!(ZDetector { sta: defaults::Z.0 }).sta,
        },
        "filterpicker" => Characteristic::FilterPicker(with!(FilterPickerParams::default())),
        _ => {
            return Err(value_error(format!(
                "unknown method {name:?}; use one of {METHODS:?}"
            )));
        }
    })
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

/// Default trigger thresholds of a method.
fn thresholds(name: &str) -> Thresholds {
    let (on, off) = match name {
        "carl" => (defaults::CARL.4, defaults::CARL.5),
        "z" => (defaults::Z.1, defaults::Z.2),
        "filterpicker" => {
            let d = FilterPickerParams::default();
            (d.trigger_threshold, d.trigger_threshold / 2.0)
        }
        _ => (defaults::STA_LTA.2, defaults::STA_LTA.3),
    };
    Thresholds { on, off }
}

/// The trigger settings of :func:`trigger` and of ``DEFAULTS["trigger"]``.
fn trigger_length() -> TriggerLength {
    TriggerLength {
        max_length: None,
        delete_long: false,
    }
}

/// The parameters of :func:`baer` and of ``DEFAULTS["baer"]``.
fn baer_defaults() -> Baer {
    let (max_down, min_up, trigger_threshold, update_threshold, noise_window, amplitude_window) =
        defaults::BAER;
    Baer {
        max_down,
        min_up,
        trigger_threshold,
        update_threshold,
        noise_window,
        amplitude_window,
    }
}

/// The parameters of :func:`refine` and of ``DEFAULTS["refine"]``.
fn refine_defaults() -> Refine {
    let (before, after) = defaults::REFINE;
    Refine { before, after }
}

/// Check the parameters (keyword arguments) of the section ``section`` of
/// ``DEFAULTS`` without any data: a characteristic method (its parameters
/// and the trigger thresholds ``on`` and ``off``, as :func:`trigger`
/// takes them), ``"trigger"``, ``"baer"``, ``"ar_aic"`` or ``"refine"``.
/// ``TypeError`` for an unknown name (``ValueError`` for the parameter of
/// another method or an unknown section), ``ValueError`` for a value of
/// the wrong type or out of its type's range. Windows are checked against
/// the sampling rate of each trace when the pickers run, so they are not
/// checked here.
#[pyfunction]
#[pyo3(signature = (section, **params))]
fn check_params(section: &str, params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    let function = "check_params";
    match section {
        "trigger" => apply(&mut trigger_length(), params, function),
        "baer" => apply(&mut baer_defaults(), params, function),
        "ar_aic" => apply(&mut ArParams::default(), params, function),
        "refine" => apply(&mut refine_defaults(), params, function),
        _ if METHODS.contains(&section) => {
            let mut t = thresholds(section);
            let names = |n: &str| Thresholds::NAMES.contains(&n);
            method(section, params, function, names, |n, v| t.set(n, v)).map(drop)
        }
        _ => Err(value_error(format!(
            "unknown section {section:?}; use one of {METHODS:?}, \"trigger\", \"baer\", \
             \"ar_aic\" or \"refine\""
        ))),
    }
}

/// Characteristic functions of the traces: ``method`` is one of
/// ``"classic"``, ``"recursive"``, ``"delayed"``, ``"carl"``, ``"z"`` and
/// ``"filterpicker"``, with its parameters (``**params``, those of
/// ``DEFAULTS[method]`` but ``on`` and ``off``; another method's raise
/// ``ValueError``). Returns a list of arrays, or with ``stack`` (traces of
/// one length) one 2-D array. With ``_debug_input_addresses`` returns
/// ``(result, addresses)``.
#[pyfunction]
#[pyo3(signature = (
    traces, sampling_rate, method, *, stack=false, _debug_input_addresses=false, **params
))]
fn characteristic<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    method: &str,
    stack: bool,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let m = self::method(
        method,
        params,
        "characteristic",
        |_| false,
        |_, _| Ok(false),
    )?;
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let data = t.data(&mut a, "traces")?;
    let rates = &t.rates;
    let out = if stack {
        let len = data.first().map_or(0, |d| d.len());
        if let Some((i, d)) = data.iter().enumerate().find(|(_, d)| d.len() != len) {
            return Err(value_error(format!(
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

/// The triggers of the characteristic function `cf` sampled at `rate` Hz:
/// `(on, off, strength)` with the samples of ObsPy's ``trigger_onset`` and
/// the function's maximum from on to off.
fn triggers_of(
    cf: &[f64],
    rate: f64,
    on: f64,
    off: f64,
    max_length: Option<f64>,
    delete_long: bool,
) -> Result<Vec<(i64, i64, f64)>, PickError> {
    let rate = aseis_pick::error::rate(rate)?;
    let max_len = max_length
        .map(|s| samples("max_length", s, rate, 0))
        .transpose()?;
    let trig = aseis_pick::trigger_onset(cf, on, off, max_len, delete_long)?;
    Ok(trig
        .into_iter()
        .map(|t| {
            let s = cf[t.on..=t.off]
                .iter()
                .fold(f64::NEG_INFINITY, |m, &v| m.max(v));
            (t.on as i64, t.off as i64, s)
        })
        .collect())
}

/// The triggers of every trace as a dict of columns ``trace``, ``on``,
/// ``off`` (samples) and ``strength``.
fn trigger_columns<'py>(
    py: Python<'py>,
    per_trace: Vec<Vec<(i64, i64, f64)>>,
    a: Addresses,
) -> PyResult<Bound<'py, PyDict>> {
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

/// Triggers of a characteristic function (``characteristic``'s methods and
/// parameters) by ObsPy's ``trigger_onset``: on where it reaches ``on``,
/// off at the last sample before it drops below ``off`` (``None``: the
/// method's defaults, ``DEFAULTS[method]["on"]`` and ``["off"]``);
/// ``max_length`` (s) cuts longer triggers, or with ``delete_long`` drops
/// them (``DEFAULTS["trigger"]``). The parameters are keyword arguments
/// (``**params``). Returns a dict of columns ``trace``, ``on``, ``off``
/// (samples) and ``strength`` (the function's maximum from on to off).
#[pyfunction]
#[pyo3(signature = (traces, sampling_rate, method, *, _debug_input_addresses=false, **params))]
fn trigger<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    method: &str,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut t = thresholds(method);
    let mut l = trigger_length();
    let names = |n: &str| Thresholds::NAMES.contains(&n) || TriggerLength::NAMES.contains(&n);
    let m = self::method(method, params, "trigger", names, |n, v| {
        Ok(t.set(n, v)? || l.set(n, v)?)
    })?;
    let Thresholds { on, off } = t;
    let TriggerLength {
        max_length,
        delete_long,
    } = l;
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let data = t.data(&mut a, "traces")?;
    let rates = &t.rates;
    let per_trace = detach(py, || {
        par_traces(data.len(), |i| {
            let cf = m.of(&data[i], rates[i])?;
            triggers_of(&cf, rates[i], on, off, max_length, delete_long)
        })
    })?
    .map_err(value_error)?;
    trigger_columns(py, per_trace, a)
}

/// Triggers of characteristic functions already computed (``traces``, one
/// per trace, sampled at ``sampling_rate``), as ``trigger`` returns them:
/// ObsPy's ``trigger_onset`` with the thresholds ``on`` and ``off``, and
/// ``max_length`` (s) and ``delete_long`` as keyword arguments
/// (``**params``, ``DEFAULTS["trigger"]``). NaN is below both thresholds.
/// The thresholds and ``max_length`` are checked before any trace.
#[pyfunction]
#[pyo3(signature = (traces, sampling_rate, *, on, off, _debug_input_addresses=false, **params))]
fn trigger_onset<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    on: &Bound<'py, PyAny>,
    off: &Bound<'py, PyAny>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (on, off) = (f64::get(on, "on")?, f64::get(off, "off")?);
    let mut l = trigger_length();
    apply(&mut l, params, "trigger_onset")?;
    let TriggerLength {
        max_length,
        delete_long,
    } = l;
    // The checks of every trace, without one (an empty batch).
    aseis_pick::trigger_onset(&[], on, off, None, false).map_err(value_error)?;
    if let Some(s) = max_length {
        // Finite and not negative; its samples depend on each trace's rate.
        samples("max_length", s, 0.0, 0).map_err(value_error)?;
    }
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let data = t.data(&mut a, "traces")?;
    let rates = &t.rates;
    let per_trace = detach(py, || {
        par_traces(data.len(), |i| {
            triggers_of(&data[i], rates[i], on, off, max_length, delete_long)
        })
    })?
    .map_err(value_error)?;
    trigger_columns(py, per_trace, a)
}

/// FilterPicker (Lomax et al., 2012) on each trace. Returns a dict of
/// columns per pick: ``trace``, ``index`` (pick sample), ``trigger``
/// (trigger sample), ``uncertainty`` (s), ``polarity`` (1, -1, 0),
/// ``strength``, ``band`` and ``period`` (s) of the trigger band; with
/// ``characteristic``, also ``characteristic`` (a list of the summary
/// functions). The parameters (``**params``) are those of
/// ``DEFAULTS["filterpicker"]`` but ``on`` and ``off``.
#[pyfunction]
#[pyo3(signature = (
    traces, sampling_rate, *, characteristic=false, _debug_input_addresses=false, **params
))]
fn filterpicker<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    characteristic: bool,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut p = FilterPickerParams::default();
    apply(&mut p, params, "filterpicker")?;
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
    let out = columns!(py, c;
        trace, index, trigger, uncertainty, polarity, strength, band, period,
    )
    .into_dict();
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
/// functions (up to each pick). The parameters (``**params``) are those of
/// ``DEFAULTS["baer"]``.
#[pyfunction]
#[pyo3(signature = (
    traces, sampling_rate, *, characteristic=false, _debug_input_addresses=false, **params
))]
fn baer<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    characteristic: bool,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut b = baer_defaults();
    apply(&mut b, params, "baer")?;
    let (down, up, noise, amp) = (b.max_down, b.min_up, b.noise_window, b.amplitude_window);
    let (thr1, thr2) = (b.trigger_threshold, b.update_threshold);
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
/// ``s_component`` (1: ``n``, 2: ``e``). The parameters (``**params``)
/// are those of ``DEFAULTS["ar_aic"]``.
#[pyfunction]
#[pyo3(signature = (z, n, e, sampling_rate, *, _debug_input_addresses=false, **params))]
fn ar_aic<'py>(
    py: Python<'py>,
    z: &Bound<'py, PyAny>,
    n: &Bound<'py, PyAny>,
    e: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut p = ArParams::default();
    apply(&mut p, params, "ar_aic")?;
    let t = Traces::new(z, sampling_rate, "z")?;
    let (an, ae) = (arrays(n, "n")?, arrays(e, "e")?);
    for (name, v) in [("n", &an), ("e", &ae)] {
        if v.len() != t.arrays.len() {
            return Err(value_error(format!(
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
/// traces ``trace`` (keyword ``before`` and ``after`` in seconds;
/// ``None``: the defaults, ``DEFAULTS["refine"]``). Returns the new
/// samples, -1 where none is found (a window of fewer than four samples,
/// an index outside its trace, constant data).
#[pyfunction]
#[pyo3(signature = (traces, sampling_rate, trace, index, **params))]
fn refine<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    trace: &Bound<'py, PyAny>,
    index: &Bound<'py, PyAny>,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, numpy::PyArray1<i64>>> {
    let mut w = refine_defaults();
    apply(&mut w, params, "refine")?;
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
        return Err(value_error(format!(
            "trace {bad} is not one of the {} traces",
            data.len()
        )));
    }
    let Refine { before, after } = w;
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

/// The section of a characteristic method in ``DEFAULTS``: its parameters
/// and trigger thresholds.
fn method_defaults<'py, S: Settings>(
    py: Python<'py>,
    params: &S,
    name: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = dump(py, params)?;
    thresholds(name).dump(&d)?;
    Ok(d)
}

/// The Rust defaults by method, with the Python-level ``phases`` rule.
fn defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    let (sta, lta, _, _) = defaults::STA_LTA;
    for name in ["classic", "recursive", "delayed"] {
        d.set_item(name, method_defaults(py, &StaLta { sta, lta }, name)?)?;
    }
    let (sta, lta, ratio, quiet, _, _) = defaults::CARL;
    let carl = Carl {
        sta,
        lta,
        ratio,
        quiet,
    };
    d.set_item("carl", method_defaults(py, &carl, "carl")?)?;
    let z = ZDetector { sta: defaults::Z.0 };
    d.set_item("z", method_defaults(py, &z, "z")?)?;
    let f = FilterPickerParams::default();
    d.set_item("filterpicker", method_defaults(py, &f, "filterpicker")?)?;
    d.set_item("baer", dump(py, &baer_defaults())?)?;
    d.set_item("ar_aic", dump(py, &ArParams::default())?)?;
    d.set_item("refine", dump(py, &refine_defaults())?)?;
    d.set_item("trigger", dump(py, &trigger_length())?)?;
    // Phase hint by the last letter of the channel code; other components
    // are not picked (Python API).
    let m = PyDict::new(py);
    m.set_item("Z", "P")?;
    d.set_item("phases", m)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m;
        characteristic, trigger, trigger_onset, filterpicker, baer, ar_aic, aic, refine, check_params,
    );
    m.add("METHODS", METHODS.to_vec())?;
    m.add("DEFAULTS", defaults(m.py())?)?;
    Ok(())
}
