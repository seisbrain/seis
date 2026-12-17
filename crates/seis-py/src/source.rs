//! Bindings of the source parameters and magnitudes
//! (``seis._seis.source``, crate ``seis-source``).
//!
//! Every quantity is in SI base units: m, s, Hz, m/s, kg/m³, N·m, J, Pa.
//! Traces are a sequence of 1-D float64 numpy arrays (any lengths),
//! borrowed without a copy when contiguous (``common::traces``), with one
//! ``sampling_rate`` (Hz) per trace. Per-row inputs are 1-D (or 2-D for
//! spectra) float64 or int64 arrays read as views. Parameters are keyword
//! arguments (``**params``); those left ``None`` take the Rust defaults
//! (``DEFAULTS``), and the ``check_*_params`` functions check them without
//! data. Rows run in parallel on seis's pool; results do not depend on
//! the number of threads. Outputs are Rust vectors moved into numpy.

use numpy::ndarray::{ArrayView1, Ix1, Ix2};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use seis_source::fit::{self, FitInputs, FitParams, Phase, SpreadingModel, Weighting};
use seis_source::local::{self, DistanceCorrection};
use seis_source::peaks as pk;
use seis_source::spectrum::{self, Motion, Rows, SpectraParams};
use seis_source::{model, stats};

use crate::common::settings::{Setting, apply, choice, choice_name, dump};
use crate::common::traces::{Traces, arrays, slices};
use crate::common::{
    Addresses, Columns, MAX_ROWS, array_arg, detach, functions, rows_checked, settings,
    value_error, view,
};

/// An enum setting by name: `$wrap` wraps `$ty` with the `(name, value)`
/// options `$options`.
macro_rules! named {
    ($wrap:ident, $ty:ty, $options:expr) => {
        #[derive(Clone)]
        struct $wrap($ty);
        impl From<$ty> for $wrap {
            fn from(v: $ty) -> Self {
                Self(v)
            }
        }
        impl From<$wrap> for $ty {
            fn from(v: $wrap) -> Self {
                v.0
            }
        }
        impl Setting for $wrap {
            fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
                choice(value, name, $options).map(Self)
            }
            fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                choice_name(&self.0, $options).to_string().put(py)
            }
        }
    };
}

const MOTIONS: &[(&str, Motion)] = &[
    ("displacement", Motion::Displacement),
    ("velocity", Motion::Velocity),
    ("acceleration", Motion::Acceleration),
];
const PHASES: &[(&str, Phase)] = &[("P", Phase::P), ("S", Phase::S)];
const WEIGHTINGS: &[(&str, Weighting)] =
    &[("noise", Weighting::Noise), ("uniform", Weighting::Uniform)];
const SPREADINGS: &[(&str, SpreadingModel)] = &[
    ("r_power_n", SpreadingModel::PowerLaw),
    ("boatwright", SpreadingModel::Boatwright),
];
const CORRECTIONS: &[(&str, DistanceCorrection)] = &[
    ("hutton_boore_1987", DistanceCorrection::HuttonBoore1987),
    ("bakun_joyner_1984", DistanceCorrection::BakunJoyner1984),
    ("iaspei_2013", DistanceCorrection::Iaspei2013),
];

named!(MotionName, Motion, MOTIONS);
named!(PhaseName, Phase, PHASES);
named!(WeightingName, Weighting, WEIGHTINGS);
named!(SpreadingName, SpreadingModel, SPREADINGS);
named!(CorrectionName, DistanceCorrection, CORRECTIONS);

settings! { SpectraParams {
    taper_halfwidth, smooth_width, freq_min, freq_max, motion as MotionName,
} }

settings! { FitParams {
    phase as PhaseName, weighting as WeightingName, geometric_spreading as SpreadingName,
    spreading_exponent, spreading_cutoff, free_surface, radiation_p, radiation_s,
    radius_constant, t_star_min, t_star_max, fc_min, fc_max, n, gamma, mw_variability,
    max_misfit, energy_freq_min, energy_freq_max,
} }

/// The parameters of the local magnitude.
#[derive(Clone)]
struct LocalParams {
    distance_correction: DistanceCorrection,
}

settings! { LocalParams { distance_correction as CorrectionName } }

/// The parameters of the Wood-Anderson simulation.
#[derive(Clone)]
struct SimulationParams {
    motion: Motion,
}

settings! { SimulationParams { motion as MotionName } }

fn spectra_params(params: Option<&Bound<'_, PyDict>>, function: &str) -> PyResult<SpectraParams> {
    let mut p = SpectraParams::default();
    apply(&mut p, params, function)?;
    p.validate().map_err(value_error)?;
    Ok(p)
}

fn fit_params(params: Option<&Bound<'_, PyDict>>, function: &str) -> PyResult<FitParams> {
    let mut p = FitParams::default();
    apply(&mut p, params, function)?;
    p.validate().map_err(value_error)?;
    Ok(p)
}

fn local_params(params: Option<&Bound<'_, PyDict>>, function: &str) -> PyResult<LocalParams> {
    let mut p = LocalParams {
        distance_correction: DistanceCorrection::HuttonBoore1987,
    };
    apply(&mut p, params, function)?;
    Ok(p)
}

/// Check the keyword parameters of ``spectra`` without data.
#[pyfunction]
#[pyo3(signature = (**params))]
fn check_spectra_params(params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    spectra_params(params, "check_spectra_params").map(drop)
}

/// Check the keyword parameters of ``fit_spectra`` without data.
#[pyfunction]
#[pyo3(signature = (**params))]
fn check_fit_params(params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    fit_params(params, "check_fit_params").map(drop)
}

/// Check the keyword parameters of ``local_magnitudes`` without data.
#[pyfunction]
#[pyo3(signature = (**params))]
fn check_local_params(params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    local_params(params, "check_local_params").map(drop)
}

/// Signal and noise displacement spectra of the windows of ``traces``
/// (see the crate ``seis-source``, module ``spectrum``): row ``i`` is
/// trace ``trace[i]`` (int64) from ``signal_start[i]`` to
/// ``signal_end[i]`` with noise from ``noise_start[i]`` to
/// ``noise_end[i]`` (s from the trace's first sample); rows of one
/// ``group`` (int64, -1 for none) are combined. Returns ``frequency``
/// (Hz), ``signal``, ``noise`` (m·s) and ``weight`` (2-D, one row per
/// spectrum: the input rows, then one per group), ``snr``, ``row``,
/// ``group``, ``status`` and ``n_samples``.
#[pyfunction]
#[pyo3(signature = (
    traces, sampling_rate, trace, signal_start, signal_end, noise_start, noise_end, group,
    _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn spectra<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    trace: &Bound<'py, PyAny>,
    signal_start: &Bound<'py, PyAny>,
    signal_end: &Bound<'py, PyAny>,
    noise_start: &Bound<'py, PyAny>,
    noise_end: &Bound<'py, PyAny>,
    group: &Bound<'py, PyAny>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = spectra_params(params, "spectra")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let data = t.data(&mut a, "traces")?;
    let (tr, ss, se, ns, ne, g) = (
        array_arg::<i64, Ix1>(trace, "trace")?,
        array_arg::<f64, Ix1>(signal_start, "signal_start")?,
        array_arg::<f64, Ix1>(signal_end, "signal_end")?,
        array_arg::<f64, Ix1>(noise_start, "noise_start")?,
        array_arg::<f64, Ix1>(noise_end, "noise_end")?,
        array_arg::<i64, Ix1>(group, "group")?,
    );
    let rows = Rows {
        trace: a.view(&tr, "trace")?,
        signal_start: a.view(&ss, "signal_start")?,
        signal_end: a.view(&se, "signal_end")?,
        noise_start: a.view(&ns, "noise_start")?,
        noise_end: a.view(&ne, "noise_end")?,
        group: a.view(&g, "group")?,
    };
    let slices: Vec<&[f64]> = data.iter().map(AsRef::as_ref).collect();
    let rates = t.rates(&mut a)?;
    let s = detach(py, || spectrum::spectra(&slices, rates, &rows, &p))?.map_err(value_error)?;
    let out = Columns::new(py);
    out.put("frequency", s.frequency)?
        .put_array("signal", s.signal)?
        .put_array("noise", s.noise)?
        .put_array("weight", s.weight)?
        .put("snr", s.snr)?
        .put("row", s.row)?
        .put("group", s.group)?
        .put("status", s.status)?
        .put("n_samples", s.n_samples)?;
    let out = out.into_dict();
    a.attach(&out)?;
    Ok(out)
}

/// Fits of the source model (Brune's by default) to displacement spectra and the source
/// parameters of each (see the crate, module ``fit``): ``frequency`` (Hz,
/// 1-D), ``signal``, ``noise`` (m·s) and ``weight`` (2-D, spectra by
/// frequencies) and per spectrum ``distance`` (m), ``travel_time`` (s),
/// ``source_density``, ``station_density`` (kg/m³), ``source_velocity``,
/// ``station_velocity`` (of the phase) and ``source_shear_velocity``
/// (m/s) and ``radiation_pattern``. Returns a dict of columns.
#[pyfunction]
#[pyo3(signature = (
    frequency, signal, noise, weight, distance, travel_time, source_density, source_velocity,
    source_shear_velocity, station_density, station_velocity, radiation_pattern,
    _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn fit_spectra<'py>(
    py: Python<'py>,
    frequency: &Bound<'py, PyAny>,
    signal: &Bound<'py, PyAny>,
    noise: &Bound<'py, PyAny>,
    weight: &Bound<'py, PyAny>,
    distance: &Bound<'py, PyAny>,
    travel_time: &Bound<'py, PyAny>,
    source_density: &Bound<'py, PyAny>,
    source_velocity: &Bound<'py, PyAny>,
    source_shear_velocity: &Bound<'py, PyAny>,
    station_density: &Bound<'py, PyAny>,
    station_velocity: &Bound<'py, PyAny>,
    radiation_pattern: &Bound<'py, PyAny>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = fit_params(params, "fit_spectra")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let two = |o: &Bound<'py, PyAny>, n: &str| array_arg::<f64, Ix2>(o, n);
    let one = |o: &Bound<'py, PyAny>, n: &str| array_arg::<f64, Ix1>(o, n);
    let (f, s, ns, w) = (
        one(frequency, "frequency")?,
        two(signal, "signal")?,
        two(noise, "noise")?,
        two(weight, "weight")?,
    );
    let per = [
        one(distance, "distance")?,
        one(travel_time, "travel_time")?,
        one(source_density, "source_density")?,
        one(source_velocity, "source_velocity")?,
        one(source_shear_velocity, "source_shear_velocity")?,
        one(station_density, "station_density")?,
        one(station_velocity, "station_velocity")?,
        one(radiation_pattern, "radiation_pattern")?,
    ];
    let names = [
        "distance",
        "travel_time",
        "source_density",
        "source_velocity",
        "source_shear_velocity",
        "station_density",
        "station_velocity",
        "radiation_pattern",
    ];
    let mut v = Vec::with_capacity(per.len());
    for (arr, name) in per.iter().zip(names) {
        v.push(a.view(arr, name)?);
    }
    let x = FitInputs {
        frequency: a.view(&f, "frequency")?,
        signal: a.view(&s, "signal")?,
        noise: a.view(&ns, "noise")?,
        weight: a.view(&w, "weight")?,
        distance: v[0],
        travel_time: v[1],
        source_density: v[2],
        source_velocity: v[3],
        source_shear_velocity: v[4],
        station_density: v[5],
        station_velocity: v[6],
        radiation: v[7],
    };
    let fits = detach(py, || fit::fit_spectra(&x, &p))?.map_err(value_error)?;
    let out = Columns::new(py);
    let col = |get: &dyn Fn(&fit::Fit) -> f64| fits.iter().map(get).collect::<Vec<f64>>();
    out.put(
        "status",
        fits.iter().map(|f| f.status).collect::<Vec<i64>>(),
    )?
    .put(
        "n_frequencies",
        fits.iter().map(|f| f.n_frequencies).collect::<Vec<i64>>(),
    )?
    .put("misfit", col(&|f| f.misfit))?
    .put("energy", col(&|f| f.energy))?
    .put(
        "energy_status",
        fits.iter().map(|f| f.energy_status).collect::<Vec<i64>>(),
    )?
    .put("me", col(&|f| f.me))?;
    type Get = fn(&fit::Fit) -> fit::Bounded;
    let bounded: [(&str, Get); 8] = [
        ("mw", |f| f.mw),
        ("fc", |f| f.fc),
        ("t_star", |f| f.t_star),
        ("m0", |f| f.m0),
        ("radius", |f| f.radius),
        ("stress_drop", |f| f.stress_drop),
        ("quality_factor", |f| f.quality_factor),
        ("apparent_stress", |f| f.apparent_stress),
    ];
    for (name, get) in &bounded {
        out.put(name, col(&|f| get(f).value))?
            .put(&format!("{name}_lower"), col(&|f| get(f).lower))?
            .put(&format!("{name}_upper"), col(&|f| get(f).upper))?;
    }
    let out = out.into_dict();
    a.attach(&out)?;
    Ok(out)
}

/// Averages of the groups ``offsets[g]:offsets[g + 1]`` of ``values``
/// with their ``lower`` and ``upper`` uncertainties (NaN for none), with
/// outlier rejection (``n_iqr``, None for none); ``logarithmic`` averages
/// log10 values. Returns per group ``value``, ``lower``, ``upper`` and
/// ``n``, and per value ``outlier`` and ``weight`` (its share of the
/// average).
#[pyfunction]
#[pyo3(signature = (values, lower, upper, offsets, *, logarithmic=false, n_iqr=None))]
fn summarize<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    offsets: &Bound<'py, PyAny>,
    logarithmic: bool,
    n_iqr: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let (v, l, u, o) = (
        array_arg::<f64, Ix1>(values, "values")?,
        array_arg::<f64, Ix1>(lower, "lower")?,
        array_arg::<f64, Ix1>(upper, "upper")?,
        array_arg::<i64, Ix1>(offsets, "offsets")?,
    );
    let (v, l, u, o) = (
        view(&v, "values")?,
        view(&l, "lower")?,
        view(&u, "upper")?,
        view(&o, "offsets")?,
    );
    let (sums, flags, shares) = py
        .detach(|| stats::summarize_groups(v, l, u, o, logarithmic, n_iqr))
        .map_err(value_error)?;
    let out = Columns::new(py);
    out.put("value", sums.iter().map(|s| s.value).collect::<Vec<f64>>())?
        .put("lower", sums.iter().map(|s| s.lower).collect::<Vec<f64>>())?
        .put("upper", sums.iter().map(|s| s.upper).collect::<Vec<f64>>())?
        .put("n", sums.iter().map(|s| s.n).collect::<Vec<i64>>())?
        .put("outlier", flags)?
        .put("weight", shares)?;
    Ok(out.into_dict())
}

/// The largest absolute value of each trace and its sample (``peak``,
/// ``index``; NaN and -1 for an empty trace or one with NaN).
#[pyfunction]
#[pyo3(signature = (traces, _debug_input_addresses=false))]
fn peaks<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mut a = Addresses::new(_debug_input_addresses);
    let arrs = arrays(traces, "traces")?;
    let data = slices(&arrs, &mut a, "traces")?;
    let refs: Vec<&[f64]> = data.iter().map(AsRef::as_ref).collect();
    let (peak, index) = detach(py, || pk::peaks(&refs))?;
    let out = Columns::new(py);
    out.put("peak", peak)?.put("index", index)?;
    let out = out.into_dict();
    a.attach(&out)?;
    Ok(out)
}

/// The horizontal combinations of the pairs ``(first[i], second[i])`` of
/// equally long components: ``larger``, ``geometric_mean``,
/// ``vector_sum``, ``rotd50`` and ``rotd100``.
#[pyfunction]
fn horizontals<'py>(
    py: Python<'py>,
    first: &Bound<'py, PyAny>,
    second: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut a = Addresses::new(false);
    let (x, y) = (arrays(first, "first")?, arrays(second, "second")?);
    let (dx, dy) = (slices(&x, &mut a, "first")?, slices(&y, &mut a, "second")?);
    let rx: Vec<&[f64]> = dx.iter().map(AsRef::as_ref).collect();
    let ry: Vec<&[f64]> = dy.iter().map(AsRef::as_ref).collect();
    let h = detach(py, || pk::horizontals(&rx, &ry))?.map_err(value_error)?;
    let out = Columns::new(py);
    let col = |get: fn(&pk::Horizontal) -> f64| h.iter().map(get).collect::<Vec<f64>>();
    out.put("larger", col(|h| h.larger))?
        .put("geometric_mean", col(|h| h.geometric_mean))?
        .put("vector_sum", col(|h| h.vector_sum))?
        .put("rotd50", col(|h| h.rotd50))?
        .put("rotd100", col(|h| h.rotd100))?;
    Ok(out.into_dict())
}

/// The Wood-Anderson displacement (m) of each trace (``motion`` its
/// ground motion), as a list of new arrays.
#[pyfunction]
#[pyo3(signature = (traces, sampling_rate, **params))]
fn wood_anderson<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyList>> {
    let mut p = SimulationParams {
        motion: Motion::Velocity,
    };
    apply(&mut p, params, "wood_anderson")?;
    let mut a = Addresses::new(false);
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let data = t.data(&mut a, "traces")?;
    let refs: Vec<&[f64]> = data.iter().map(AsRef::as_ref).collect();
    let rates = t.rates(&mut a)?;
    let out =
        detach(py, || local::wood_anderson_traces(&refs, rates, p.motion))?.map_err(value_error)?;
    let arrays: Vec<Bound<'py, PyArray1<f64>>> =
        out.into_iter().map(|v| v.into_pyarray(py)).collect();
    PyList::new(py, arrays)
}

/// The peak absolute amplitude (m) of each row's window from ``start`` to
/// ``end`` (s from the first sample of trace ``trace[i]``) of Wood-Anderson
/// ``traces`` and its local magnitude at hypocentral ``distance`` (m):
/// ``amplitude``, ``index``, ``ml`` and ``status``.
#[pyfunction]
#[pyo3(signature = (
    traces, sampling_rate, trace, start, end, distance, _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn local_magnitudes<'py>(
    py: Python<'py>,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    trace: &Bound<'py, PyAny>,
    start: &Bound<'py, PyAny>,
    end: &Bound<'py, PyAny>,
    distance: &Bound<'py, PyAny>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = local_params(params, "local_magnitudes")?;
    let mut a = Addresses::new(_debug_input_addresses);
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let data = t.data(&mut a, "traces")?;
    let (tr, s, e, d) = (
        array_arg::<i64, Ix1>(trace, "trace")?,
        array_arg::<f64, Ix1>(start, "start")?,
        array_arg::<f64, Ix1>(end, "end")?,
        array_arg::<f64, Ix1>(distance, "distance")?,
    );
    let (tr, s, e, d) = (
        a.view(&tr, "trace")?,
        a.view(&s, "start")?,
        a.view(&e, "end")?,
        a.view(&d, "distance")?,
    );
    let refs: Vec<&[f64]> = data.iter().map(AsRef::as_ref).collect();
    let rates = t.rates(&mut a)?;
    let m = detach(py, || {
        local::local_magnitudes(&refs, rates, tr, s, e, d, p.distance_correction)
    })?
    .map_err(value_error)?;
    let out = Columns::new(py);
    out.put("amplitude", m.amplitude)?
        .put("index", m.index)?
        .put("ml", m.ml)?
        .put("status", m.status)?;
    let out = out.into_dict();
    a.attach(&out)?;
    Ok(out)
}

/// Element-wise over 1-D float64 inputs of one length (or broadcast).
fn elementwise<'py, const N: usize>(
    py: Python<'py>,
    inputs: [(&Bound<'py, PyAny>, &str); N],
    f: impl Fn([f64; N]) -> f64 + Sync,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let arrays = inputs
        .iter()
        .map(|(o, n)| array_arg::<f64, Ix1>(o, n))
        .collect::<PyResult<Vec<_>>>()?;
    let views = arrays
        .iter()
        .zip(&inputs)
        .map(|(a, (_, n))| view(a, n))
        .collect::<PyResult<Vec<ArrayView1<'_, f64>>>>()?;
    let named: Vec<(&str, &dyn crate::common::Rows)> = views
        .iter()
        .zip(&inputs)
        .map(|(v, (_, n))| (*n, v as &dyn crate::common::Rows))
        .collect();
    let n = rows_checked(&named, MAX_ROWS)?;
    let out: Vec<f64> = py.detach(|| {
        (0..n)
            .map(|i| f(std::array::from_fn(|k| views[k][i])))
            .collect()
    });
    Ok(out.into_pyarray(py))
}

/// The decomposition of moment tensors (rows of ``Mrr, Mtt, Mpp, Mrt,
/// Mrp, Mtp``, N·m): a dict of columns, NaN for a zero or non-finite
/// tensor.
#[pyfunction]
fn decompose_moment_tensors<'py>(
    py: Python<'py>,
    moment_tensor: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    use rayon::prelude::*;
    use seis_source::tensor::decompose;
    let arr = array_arg::<f64, Ix2>(moment_tensor, "moment_tensor")?;
    let v = view(&arr, "moment_tensor")?;
    if v.ncols() != 6 {
        return Err(value_error(format!(
            "moment_tensor must have 6 columns (Mrr, Mtt, Mpp, Mrt, Mrp, Mtp), not {}",
            v.ncols()
        )));
    }
    let n = crate::common::limit("moment_tensor", v.nrows(), MAX_ROWS)?;
    let rows: Vec<[f64; 20]> = detach(py, || {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let m: [f64; 6] = std::array::from_fn(|k| v[[i, k]]);
                decompose(&m).map_or([f64::NAN; 20], |d| {
                    let [p1, p2] = d.planes;
                    let [t, p, b] = d.axes;
                    [
                        d.scalar_moment,
                        d.moment_magnitude,
                        d.iso,
                        d.clvd,
                        d.double_couple,
                        p1.strike,
                        p1.dip,
                        p1.rake,
                        p2.strike,
                        p2.dip,
                        p2.rake,
                        t.azimuth,
                        t.plunge,
                        t.length,
                        p.azimuth,
                        p.plunge,
                        p.length,
                        b.azimuth,
                        b.plunge,
                        b.length,
                    ]
                })
            })
            .collect()
    })?;
    const NAMES: [&str; 20] = [
        "scalar_moment",
        "moment_magnitude",
        "iso",
        "clvd",
        "double_couple",
        "strike_1",
        "dip_1",
        "rake_1",
        "strike_2",
        "dip_2",
        "rake_2",
        "t_azimuth",
        "t_plunge",
        "t_length",
        "p_azimuth",
        "p_plunge",
        "p_length",
        "n_azimuth",
        "n_plunge",
        "n_length",
    ];
    let out = Columns::new(py);
    for (k, name) in NAMES.into_iter().enumerate() {
        out.put(name, rows.iter().map(|r| r[k]).collect::<Vec<f64>>())?;
    }
    Ok(out.into_dict())
}

/// Moment tensors (rows of ``Mrr..Mtp``, N·m) of double couples:
/// ``strike``, ``dip``, ``rake`` (degrees) and ``scalar_moment`` (N·m),
/// broadcast.
#[pyfunction]
fn double_couple_tensors<'py>(
    py: Python<'py>,
    strike: &Bound<'py, PyAny>,
    dip: &Bound<'py, PyAny>,
    rake: &Bound<'py, PyAny>,
    scalar_moment: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    use seis_source::tensor::tensor_from_plane;
    let inputs = [
        (strike, "strike"),
        (dip, "dip"),
        (rake, "rake"),
        (scalar_moment, "scalar_moment"),
    ];
    let out = Columns::new(py);
    for (k, name) in ["mrr", "mtt", "mpp", "mrt", "mrp", "mtp"]
        .into_iter()
        .enumerate()
    {
        let col = elementwise(py, inputs, move |[s, d, r, m]| {
            tensor_from_plane(s, d, r, m)[k]
        })?;
        out.put_value(name, col)?;
    }
    Ok(out.into_dict())
}

/// Moment magnitude of seismic moments (N·m), IASPEI (2013).
#[pyfunction]
fn moment_magnitude<'py>(
    py: Python<'py>,
    m0: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    elementwise(py, [(m0, "m0")], |[m]| model::moment_magnitude(m))
}

/// Seismic moment (N·m) of moment magnitudes.
#[pyfunction]
fn seismic_moment<'py>(
    py: Python<'py>,
    mw: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    elementwise(py, [(mw, "mw")], |[m]| model::seismic_moment(m))
}

/// Energy magnitude of radiated energies (J), IASPEI (2013).
#[pyfunction]
fn energy_magnitude<'py>(
    py: Python<'py>,
    energy: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    elementwise(py, [(energy, "energy")], |[e]| model::energy_magnitude(e))
}

/// The source spectrum of shape ``(n, gamma)`` (default Brune's) in
/// magnitude units at ``frequency`` (Hz).
#[pyfunction]
#[pyo3(signature = (frequency, mw, fc, t_star, *, n=None, gamma=None))]
fn source_magnitude<'py>(
    py: Python<'py>,
    frequency: &Bound<'py, PyAny>,
    mw: &Bound<'py, PyAny>,
    fc: &Bound<'py, PyAny>,
    t_star: &Bound<'py, PyAny>,
    n: Option<f64>,
    gamma: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = model::Shape {
        n: n.unwrap_or(model::Shape::BRUNE.n),
        gamma: gamma.unwrap_or(model::Shape::BRUNE.gamma),
    };
    shape.validate().map_err(value_error)?;
    elementwise(
        py,
        [
            (frequency, "frequency"),
            (mw, "mw"),
            (fc, "fc"),
            (t_star, "t_star"),
        ],
        move |[f, m, c, t]| shape.magnitude(f, m, c, t),
    )
}

/// Local magnitude of peak Wood-Anderson amplitudes (m) at hypocentral
/// distances (m).
#[pyfunction]
#[pyo3(signature = (amplitude, distance, **params))]
fn local_magnitude<'py>(
    py: Python<'py>,
    amplitude: &Bound<'py, PyAny>,
    distance: &Bound<'py, PyAny>,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let c = local_params(params, "local_magnitude")?.distance_correction;
    elementwise(
        py,
        [(amplitude, "amplitude"), (distance, "distance")],
        move |[a, d]| local::local_magnitude(a, d, c),
    )
}

/// Absolute double-couple radiation patterns: returns ``(P, SV, SH, S)``.
#[pyfunction]
fn radiation_pattern<'py>(
    py: Python<'py>,
    strike: &Bound<'py, PyAny>,
    dip: &Bound<'py, PyAny>,
    rake: &Bound<'py, PyAny>,
    takeoff: &Bound<'py, PyAny>,
    azimuth: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let inputs = [
        (strike, "strike"),
        (dip, "dip"),
        (rake, "rake"),
        (takeoff, "takeoff"),
        (azimuth, "azimuth"),
    ];
    let out = Columns::new(py);
    for (k, name) in ["p", "sv", "sh", "s"].into_iter().enumerate() {
        let col = elementwise(py, inputs, move |[s, d, r, i, a]| {
            model::radiation_pattern(s, d, r, i, a)[k]
        })?;
        out.put_value(name, col)?;
    }
    Ok(out.into_dict())
}

/// The Rust defaults by Python name, with the catalog layer's.
fn defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = dump(py, &SpectraParams::default())?;
    let fit = dump(py, &FitParams::default())?;
    d.update(fit.as_mapping())?;
    d.update(
        dump(
            py,
            &LocalParams {
                distance_correction: DistanceCorrection::HuttonBoore1987,
            },
        )?
        .as_mapping(),
    )?;
    d.set_item("window_length", spectrum::WINDOW_LENGTH)?;
    d.set_item("signal_pre_time", spectrum::SIGNAL_PRE_TIME)?;
    d.set_item("noise_pre_time", spectrum::NOISE_PRE_TIME)?;
    d.set_item("density", fit::DENSITY)?;
    d.set_item("n_iqr", stats::N_IQR)?;
    d.set_item("ml_window_length", local::ML_WINDOW_LENGTH)?;
    Ok(d)
}

fn status_dict<'py>(py: Python<'py>, codes: &[(i64, &str)]) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (code, meaning) in codes {
        d.set_item(code, meaning)?;
    }
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m;
        spectra, fit_spectra, summarize, peaks, horizontals, wood_anderson, local_magnitudes,
        moment_magnitude, seismic_moment, energy_magnitude, source_magnitude, local_magnitude,
        radiation_pattern, check_spectra_params, check_fit_params, check_local_params,
        decompose_moment_tensors, double_couple_tensors,
    );
    let py = m.py();
    m.add("DEFAULTS", defaults(py)?)?;
    m.add("SPECTRUM_STATUS", status_dict(py, &spectrum::STATUS)?)?;
    m.add("FIT_STATUS", status_dict(py, &fit::STATUS)?)?;
    m.add("ENERGY_STATUS", status_dict(py, &fit::ENERGY_STATUS)?)?;
    m.add("LOCAL_STATUS", status_dict(py, &local::STATUS)?)?;
    let limits = PyDict::new(py);
    limits.set_item("max_rows", spectrum::MAX_ROWS)?;
    limits.set_item("max_window", spectrum::MAX_WINDOW)?;
    limits.set_item("max_frequencies", spectrum::MAX_FREQUENCIES)?;
    limits.set_item("max_cells", spectrum::MAX_CELLS)?;
    limits.set_item("max_samples", local::MAX_SAMPLES)?;
    m.add("LIMITS", limits)?;
    Ok(())
}
