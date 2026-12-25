//! Bindings of the pickers (``seis._seis.pick``).
//!
//! Traces are a sequence of 1-D float64 numpy arrays (any lengths),
//! borrowed without a copy when contiguous (strided ones are copied, at
//! most ``common::MAX_ROWS`` samples each); ``sampling_rate`` holds one rate
//! (Hz) per trace. Windows are in seconds; parameters are keyword
//! arguments (``**params``) and those left ``None`` take the Rust defaults
//! (``FILTERPICKER_DEFAULTS`` and so on; ``METHODS`` and
//! ``POLARITY_METHODS`` have those of each method). A run on no traces
//! checks them. Traces run in parallel on seis's pool; results do not depend on the
//! number of threads. Outputs are Rust vectors moved into numpy. Unknown
//! parameters raise ``TypeError``, other invalid input ``ValueError``.

use numpy::IntoPyArray;
use numpy::ndarray::{Array2, Ix1};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use seis_pick::error::samples;
use seis_pick::{
    ArParams, BaerParams, Characteristic, FilterPickerParams, Method, PickError, PolarityParams,
    defaults, par_traces,
};

use crate::common::settings::{
    Setting, Settings, apply, apply_with, dump, skip_none, unexpected_keyword,
};
use crate::common::traces::{Traces, arrays, slices};
use crate::common::{
    Addresses, Columns, MAX_ROWS, array_arg, columns, detach, functions, settings, slice,
    value_error,
};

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

/// The parameters of [`FilterPickerParams`] that its characteristic function
/// depends on (it is clipped at 5 times the trigger threshold).
struct FilterPickerFunction {
    filter_window: f64,
    long_window: f64,
    trigger_threshold: f64,
    period_ratio: u32,
}

/// Trigger thresholds of a characteristic function.
struct Thresholds {
    on: f64,
    off: f64,
}

/// The trigger length limit (s; infinite for none).
struct TriggerLength {
    max_length: f64,
}

/// Windows (s) and thresholds of the Baer-Kradolfer picker.
struct Baer {
    max_down: f64,
    min_up: f64,
    trigger_threshold: f64,
    update_threshold: f64,
    noise_length: f64,
    amplitude_window: f64,
}

/// The AIC refinement window (s).
struct Refine {
    pre: f64,
    post: f64,
}

settings! { StaLta { sta, lta } }
settings! { Carl { sta, lta, ratio, quiet } }
settings! { ZDetector { sta } }
settings! { FilterPickerParams {
    filter_window, long_window, up_window, trigger_threshold, pick_threshold,
    period_ratio as PeriodRatio,
} }
settings! { FilterPickerFunction {
    filter_window, long_window, trigger_threshold, period_ratio as PeriodRatio,
} }
settings! { Thresholds { on, off } }
settings! { TriggerLength { max_length } }
settings! { Baer {
    max_down, min_up, trigger_threshold, update_threshold, noise_length, amplitude_window,
} }
settings! { ArParams {
    freqmin, freqmax, p_lta, p_sta, s_lta, s_sta, p_order, s_order, p_window, s_window,
} }
settings! { Refine { pre, post } }
settings! { PolarityParams {
    min_probability, pick_uncertainty, pick_offset, noise_length, window_length,
} }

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

/// The options of each polarity method.
fn polarity_options(method: Method) -> &'static [&'static str] {
    match method {
        Method::Pugh => &[
            "min_probability",
            "pick_uncertainty",
            "pick_offset",
            "noise_length",
        ],
        Method::Sign => &["window_length"],
    }
}

/// The polarity parameters of ``method`` from the keywords of ``polarity``,
/// checked.
fn polarity_params(method: &str, params: Option<&Bound<'_, PyDict>>) -> PyResult<PolarityParams> {
    let method = Method::from_name(method).map_err(value_error)?;
    let mut p = PolarityParams {
        method,
        ..Default::default()
    };
    let own = polarity_options(method);
    let known = |n: &str| PolarityParams::NAMES.contains(&n);
    let set = |n: &str, v: &Bound<'_, PyAny>| Ok(own.contains(&n) && p.set(n, v)?);
    let unknown = |n: &str| {
        if known(n) {
            not_an_option(method.name(), n, own)
        } else {
            unexpected_keyword("polarity", n)
        }
    };
    apply_with(params, skip_none(known, set), unknown)?;
    p.validate().map_err(value_error)?;
    Ok(p)
}

/// ``ValueError`` for the option `name` of another method than `method`, which has `own`.
fn not_an_option(method: &str, name: &str, own: &[&str]) -> PyErr {
    value_error(format!(
        "method {method:?} has no option {name:?}; it has {}",
        own.join(", ")
    ))
}

/// The parameter names of every characteristic method.
const METHOD_PARAMS: &[&[&str]] = &[
    StaLta::NAMES,
    Carl::NAMES,
    ZDetector::NAMES,
    FilterPickerFunction::NAMES,
];

/// The setting names of `S` (for a value whose type is inferred).
fn names_of<S: Settings>(_: &S) -> &'static [&'static str] {
    S::NAMES
}

/// The characteristic method `name` with its parameters from `params`
/// (keyword arguments of `function`); `extra` takes the other parameters
/// the function has (returning false for a name it does not take). The
/// parameter of another method is ``ValueError`` unless it is ``None``, any
/// other name ``TypeError``.
fn method(
    name: &str,
    params: Option<&Bound<'_, PyDict>>,
    function: &str,
    extra_names: impl Fn(&str) -> bool,
    mut extra: impl FnMut(&str, &Bound<'_, PyAny>) -> PyResult<bool>,
) -> PyResult<Characteristic> {
    let of_a_method = |p: &str| METHOD_PARAMS.iter().any(|names| names.contains(&p));
    macro_rules! with {
        ($cfg:expr) => {{
            let mut c = $cfg;
            let names = names_of(&c);
            let unknown = |p: &str| {
                if of_a_method(p) {
                    not_an_option(name, p, names)
                } else {
                    unexpected_keyword(function, p)
                }
            };
            let known = |n: &str| of_a_method(n) || extra_names(n);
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
        "filterpicker" => {
            let c = with!(filterpicker_function());
            Characteristic::FilterPicker(FilterPickerParams {
                filter_window: c.filter_window,
                long_window: c.long_window,
                trigger_threshold: c.trigger_threshold,
                period_ratio: c.period_ratio,
                ..Default::default()
            })
        }
        _ => return Err(unknown_method(name, &METHODS)),
    })
}

/// The defaults of the method ``"filterpicker"`` of ``characteristic``.
fn filterpicker_function() -> FilterPickerFunction {
    let p = FilterPickerParams::default();
    FilterPickerFunction {
        filter_window: p.filter_window,
        long_window: p.long_window,
        trigger_threshold: p.trigger_threshold,
        period_ratio: p.period_ratio,
    }
}

fn unknown_method(name: &str, methods: &[&str]) -> PyErr {
    value_error(format!("unknown method {name:?}; use one of {methods:?}"))
}

/// The method names of ``characteristic``; ``trigger`` has all but the last, whose
/// triggers the function ``filterpicker`` confirms.
const METHODS: [&str; 6] = [
    "classic",
    "recursive",
    "delayed",
    "carl",
    "z",
    "filterpicker",
];

/// Default trigger thresholds of a method of ``trigger``.
fn thresholds(name: &str) -> PyResult<Thresholds> {
    let (on, off) = match name {
        "classic" | "recursive" | "delayed" => (defaults::STA_LTA.2, defaults::STA_LTA.3),
        "carl" => (defaults::CARL.4, defaults::CARL.5),
        "z" => (defaults::Z.1, defaults::Z.2),
        _ => return Err(unknown_method(name, &METHODS[..METHODS.len() - 1])),
    };
    Ok(Thresholds { on, off })
}

/// The parameters of :func:`trigger` that are not a method's.
fn trigger_length() -> TriggerLength {
    TriggerLength {
        max_length: f64::INFINITY,
    }
}

/// The parameters of :func:`baer`.
fn baer_defaults() -> Baer {
    let (max_down, min_up, trigger_threshold, update_threshold, noise_length, amplitude_window) =
        defaults::BAER;
    Baer {
        max_down,
        min_up,
        trigger_threshold,
        update_threshold,
        noise_length,
        amplitude_window,
    }
}

/// The parameters of :func:`refine`.
fn refine_defaults() -> Refine {
    let (pre, post) = defaults::REFINE;
    Refine { pre, post }
}

/// Characteristic functions of the traces: ``method`` is one of
/// ``"classic"``, ``"recursive"``, ``"delayed"``, ``"carl"``, ``"z"`` and
/// ``"filterpicker"``, with its parameters (``**params``, those of
/// ``METHODS[method]`` but ``on`` and ``off``; another method's raise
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
    let rates = t.rates(&mut a)?;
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
    max_length: f64,
) -> Result<Vec<(i64, i64, f64)>, PickError> {
    let rate = seis_pick::error::rate(rate)?;
    let max_len = if max_length == f64::INFINITY {
        None
    } else {
        Some(samples("max_length", max_length, rate, 0)?)
    };
    let trig = seis_pick::trigger_onset(cf, on, off, max_len)?;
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

/// Triggers of a characteristic function (``characteristic``'s methods but
/// ``"filterpicker"``, and their parameters) by ObsPy's ``trigger_onset``: on
/// where it reaches ``on``, off at the last sample before it drops below
/// ``off`` (``None``: the method's defaults, in ``METHODS[method]``);
/// ``max_length`` (s) cuts longer triggers. The parameters are keyword
/// arguments (``**params``). Returns a dict of columns ``trace``, ``on``, ``off``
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
    let mut t = thresholds(method)?;
    let mut l = trigger_length();
    let names = |n: &str| Thresholds::NAMES.contains(&n) || TriggerLength::NAMES.contains(&n);
    let m = self::method(method, params, "trigger", names, |n, v| {
        Ok(t.set(n, v)? || l.set(n, v)?)
    })?;
    let Thresholds { on, off } = t;
    let max_length = l.max_length;
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let data = t.data(&mut a, "traces")?;
    let rates = t.rates(&mut a)?;
    let per_trace = detach(py, || {
        par_traces(data.len(), |i| {
            let cf = m.of(&data[i], rates[i])?;
            triggers_of(&cf, rates[i], on, off, max_length)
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
/// ``FILTERPICKER_DEFAULTS``; ``legacy`` reproduces filterpicker 1.1.0.
#[pyfunction]
#[pyo3(signature = (
    traces, sampling_rate, *, characteristic=false, legacy=false, _debug_input_addresses=false,
    **params
))]
fn filterpicker<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    characteristic: bool,
    legacy: bool,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut p = FilterPickerParams {
        legacy_filterpicker110: legacy,
        ..Default::default()
    };
    apply(&mut p, params, "filterpicker")?;
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let data = t.data(&mut a, "traces")?;
    let rates = t.rates(&mut a)?;
    let results = detach(py, || {
        par_traces(data.len(), |i| {
            let delta = 1.0 / seis_pick::error::rate(rates[i])?;
            let mut cf = if characteristic {
                vec![0.0; data[i].len()]
            } else {
                Vec::new()
            };
            let cf_out = characteristic.then_some(&mut cf[..]);
            let picks = seis_pick::filterpicker(&data[i], delta, &p, cf_out)?;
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
/// ``BAER_DEFAULTS``.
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
    let (down, up, noise, amp) = (b.max_down, b.min_up, b.noise_length, b.amplitude_window);
    let (thr1, thr2) = (b.trigger_threshold, b.update_threshold);
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let data = t.data(&mut a, "traces")?;
    let rates = t.rates(&mut a)?;
    let results = detach(py, || {
        par_traces(data.len(), |i| {
            let r = seis_pick::error::rate(rates[i])?;
            let p = BaerParams {
                max_down: samples("max_down", down, r, 0)?,
                min_up: samples("min_up", up, r, 0)?,
                trigger_threshold: thr1,
                update_threshold: thr2,
                noise_length: samples("noise_length", noise, r, 0)?,
                amplitude_window: samples("amplitude_window", amp, r, 0)?,
            };
            let mut cf = if characteristic {
                vec![0.0; data[i].len()]
            } else {
                Vec::new()
            };
            let cf_out = characteristic.then_some(&mut cf[..]);
            Ok((seis_pick::baer(&data[i], r, &p, cf_out)?, cf))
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
/// are those of ``AR_AIC_DEFAULTS``; ``legacy`` reproduces ObsPy 1.5.2.
#[pyfunction]
#[pyo3(signature = (
    z, n, e, sampling_rate, *, legacy=false, _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn ar_aic<'py>(
    py: Python<'py>,
    z: &Bound<'py, PyAny>,
    n: &Bound<'py, PyAny>,
    e: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    legacy: bool,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut p = ArParams {
        legacy_obspy: legacy,
        ..Default::default()
    };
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
    let rates = t.rates(&mut a)?;
    let picks = detach(py, || {
        par_traces(dz.len(), |i| {
            seis_pick::ar_aic(&dz[i], &dn[i], &de[i], rates[i], &p)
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
            seis_pick::aic(&data[i], &mut out)?;
            Ok(out)
        })
    })?
    .map_err(value_error)?;
    list_of(py, outs)
}

/// AIC onsets (``seis_pick::refine``) near the samples ``index`` of the
/// traces ``trace`` (keyword ``pre`` and ``post`` in seconds; ``None``: the
/// defaults, ``REFINE_DEFAULTS``). Returns the new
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
    let mut a = Addresses::new(false);
    let data = t.data(&mut a, "traces")?;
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
    let Refine { pre, post } = w;
    let rates = t.rates(&mut a)?;
    let refined = |k: usize, i: usize| -> Result<i64, PickError> {
        let r = seis_pick::error::rate(rates[i])?;
        let (b, a) = (samples("pre", pre, r, 0)?, samples("post", post, r, 0)?);
        let Ok(at) = usize::try_from(ix[k]) else {
            return Ok(-1);
        };
        Ok(seis_pick::refine(&data[i], at, b, a)?.map_or(-1, |v| v as i64))
    };
    let out = detach(py, || {
        let out: Vec<Result<i64, PickError>> = (0..n)
            .into_par_iter()
            .map(|k| {
                let i = tr[k] as usize;
                refined(k, i).map_err(|e| e.in_trace(i))
            })
            .collect();
        out.into_iter().collect::<Result<Vec<i64>, _>>()
    })?
    .map_err(value_error)?;
    Ok(out.into_pyarray(py))
}

/// First-motion polarities (``seis_pick::polarities``) of the picks at
/// sample positions ``index`` (float64, fractional) of the traces
/// ``trace`` (int64), with pick-time standard deviations ``uncertainty``
/// (s, float64; NaN or ``None``: ``pick_uncertainty``). The parameters
/// (``**params``) are those of ``POLARITY_METHODS[method]``; one of the other
/// method raises ``ValueError``. Returns a dict of columns per pick: ``polarity`` (1, -1,
/// 0), ``p_up``, ``p_down`` (NaN for ``"sign"`` and picks not measured)
/// and ``status`` (``POLARITY_STATUS``); with
/// ``_debug_input_addresses`` also ``_input_addresses``.
#[pyfunction]
#[pyo3(signature = (
    traces, sampling_rate, trace, index, uncertainty=None, *, method="pugh",
    _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn polarity<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    trace: &Bound<'py, PyAny>,
    index: &Bound<'py, PyAny>,
    uncertainty: Option<&Bound<'py, PyAny>>,
    method: &str,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = polarity_params(method, params)?;
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let data = t.data(&mut a, "traces")?;
    let rates = t.rates(&mut a)?;
    let (tr, ix) = (
        array_arg::<i64, Ix1>(trace, "trace")?,
        array_arg::<f64, Ix1>(index, "index")?,
    );
    let un = uncertainty
        .filter(|u| !u.is_none())
        .map(|u| array_arg::<f64, Ix1>(u, "uncertainty"))
        .transpose()?;
    let (tr, ix, un) = (
        a.view(&tr, "trace")?,
        a.view(&ix, "index")?,
        a.view_opt(&un, "uncertainty")?,
    );
    let mut lens = vec![("trace", tr.len()), ("index", ix.len())];
    if let Some(u) = &un {
        lens.push(("uncertainty", u.len()));
    }
    crate::common::same_len(&lens, MAX_ROWS)?;
    let (tr, ix) = (slice(tr, "trace")?, slice(ix, "index")?);
    let un = un.map(|u| slice(u, "uncertainty")).transpose()?;
    let rates = slice(rates, "sampling_rate")?;
    let m = detach(py, || {
        seis_pick::polarities(&data, &rates, &tr, &ix, un.as_deref(), &p)
    })?
    .map_err(value_error)?;
    let out = Columns::new(py);
    out.put(
        "polarity",
        m.iter().map(|r| r.polarity as i64).collect::<Vec<_>>(),
    )?
    .put("p_up", m.iter().map(|r| r.p_up).collect::<Vec<_>>())?
    .put("p_down", m.iter().map(|r| r.p_down).collect::<Vec<_>>())?
    .put(
        "status",
        m.iter().map(|r| r.status as i64).collect::<Vec<_>>(),
    )?;
    let out = out.into_dict();
    a.attach(&out)?;
    Ok(out)
}

/// The defaults of `params` and, for a method of ``trigger``, its thresholds.
fn method_defaults<'py, S: Settings>(
    py: Python<'py>,
    params: &S,
    name: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = dump(py, params)?;
    if let Ok(t) = thresholds(name) {
        t.dump(&d)?;
    }
    Ok(d)
}

/// The options of every method of ``characteristic`` and ``trigger``, with
/// their defaults.
fn methods(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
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
    d.set_item("filterpicker", dump(py, &filterpicker_function())?)?;
    Ok(d)
}

/// The options of every method of ``polarity``, with their defaults.
fn polarity_methods(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    let all = dump(py, &PolarityParams::default())?;
    for name in seis_pick::polarity::METHODS {
        let own = PyDict::new(py);
        for option in polarity_options(Method::from_name(name).map_err(value_error)?) {
            own.set_item(option, all.get_item(option)?)?;
        }
        d.set_item(name, own)?;
    }
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; characteristic, trigger, filterpicker, baer, ar_aic, aic, refine, polarity);
    let py = m.py();
    m.add("METHODS", methods(py)?)?;
    m.add("TRIGGER_DEFAULTS", dump(py, &trigger_length())?)?;
    m.add(
        "FILTERPICKER_DEFAULTS",
        dump(py, &FilterPickerParams::default())?,
    )?;
    m.add("BAER_DEFAULTS", dump(py, &baer_defaults())?)?;
    m.add("AR_AIC_DEFAULTS", dump(py, &ArParams::default())?)?;
    m.add("REFINE_DEFAULTS", dump(py, &refine_defaults())?)?;
    m.add("POLARITY_METHODS", polarity_methods(py)?)?;
    m.add("POLARITY_SIGMAS", seis_pick::polarity::WINDOW_SIGMAS)?;
    let status = PyDict::new(py);
    for (code, meaning) in seis_pick::polarity::STATUS {
        status.set_item(code as i64, meaning)?;
    }
    m.add("POLARITY_STATUS", status)?;
    Ok(())
}
