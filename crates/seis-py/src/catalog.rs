//! Bindings of the statistics of catalogs (``seis._seis.catalog``, crate
//! ``seis-catalog``).
//!
//! Each function takes the magnitudes, and declustering also the times and
//! places of the events (1-D float64), read as views without a copy.
//! Parameters are keyword arguments (``**params``); those left ``None`` take
//! the Rust defaults. ``DEFAULTS`` has a section for each function, with the
//! parameters it reads, and for ``completeness_magnitude`` one for each
//! method; a function ignores the others. ``check_params`` checks those of
//! the statistics without data, and ``check_decluster_params`` those of
//! declustering. The work does not hold the GIL. It is serial except in
//! ``decluster_nearest_neighbors``. Outputs are floats, ints and Rust
//! vectors moved into numpy.
//!
//! ``event_planes`` and ``fault_planes`` take a dict of the columns of the
//! events, have checks of their own, ``check_planes_params`` and
//! ``check_faults_params``, and run on seis's threads.
//!
//! ``fit_etas`` runs on seis's threads, ``simulate_etas`` is serial. Both take
//! the region as a list of corners, and ``ETAS_PARAMETERS`` names the
//! parameters that a simulation needs.

use numpy::Ix1;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seis_catalog::decluster::{self, Clusters, Events, Params as DeclusterParams};
use seis_catalog::etas::{self, Estimate, Model, Params as EtasParams, Region, SimulationParams};
use seis_catalog::faults::{self, Params as FaultsParams};
use seis_catalog::planes::{self, Params as PlanesParams};
use seis_catalog::{Method, Params, Result};

use crate::common::settings::{Settings, apply, choice, dump};
use crate::common::{
    self, Addresses, Columns, Table, array_arg, columns, functions, settings, slice, value_error,
};

settings! { Params {
    magnitude_bin, correction, min_goodness, stability_range, min_difference,
} }

settings! { DeclusterParams {
    tau_min, tau_max, p, xk, radius_factor, fractal_dimension, b_value, threshold,
} }

settings! { EtasParams {
    start, end, magnitude_bin, as_original,
} }

settings! { Model {
    background_rate, k, alpha, c, p, tau, d, gamma, q, b_value, reference_magnitude,
} }

settings! { SimulationParams { max_magnitude, seed } }

settings! { PlanesParams {
    max_time_difference, min_events, min_planarity, n_trials, seed,
    confidence_level,
} }

settings! { FaultsParams {
    max_neighbors, max_separation, min_events, min_planarity, n_trials, min_plane_fraction, seed,
    confidence_level, as_original,
} }

/// The parameters of each section of ``DEFAULTS``.
const SECTIONS: &[(&str, &[&str])] = &[
    ("maximum_curvature", &["magnitude_bin", "correction"]),
    ("goodness_of_fit", &["magnitude_bin", "min_goodness"]),
    ("b_value_stability", &["magnitude_bin", "stability_range"]),
    ("b_value", &["magnitude_bin"]),
    ("b_positive", &["magnitude_bin", "min_difference"]),
    (
        "decluster_links",
        &["tau_min", "tau_max", "p", "xk", "radius_factor"],
    ),
    (
        "decluster_nearest_neighbors",
        &["fractal_dimension", "b_value", "threshold"],
    ),
    ("fit_etas", &["magnitude_bin"]),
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

fn decluster_params(
    params: Option<&Bound<'_, PyDict>>,
    function: &str,
) -> PyResult<DeclusterParams> {
    let mut p = DeclusterParams::default();
    apply(&mut p, params, function)?;
    p.validate().map_err(value_error)?;
    Ok(p)
}

/// Check keyword parameters of declustering without data: ``TypeError`` for
/// an unknown name, ``ValueError`` for a bad value.
#[pyfunction]
#[pyo3(signature = (**params))]
fn check_decluster_params(params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    decluster_params(params, "check_decluster_params").map(drop)
}

/// The result of `run`, on seis's threads, on the columns of the events
/// (time, latitude, longitude, magnitude and, if it reads it, depth), as a
/// dict of the columns `fill` puts.
fn on_catalog<'py, T: Send>(
    columns: &[&Bound<'py, PyAny>],
    addresses: bool,
    run: impl FnOnce(&Events, &[f64]) -> Result<T> + Send,
    fill: impl FnOnce(&Columns<'py>, T) -> PyResult<()>,
) -> PyResult<Bound<'py, PyDict>> {
    const NAMES: [&str; 5] = ["time", "latitude", "longitude", "magnitude", "depth"];
    let py = columns[0].py();
    let mut a = Addresses::new(addresses);
    let arrays = columns
        .iter()
        .zip(NAMES)
        .map(|(x, name)| array_arg::<f64, Ix1>(x, name))
        .collect::<PyResult<Vec<_>>>()?;
    let values = arrays
        .iter()
        .zip(NAMES)
        .map(|(x, name)| slice(a.view(x, name)?, name))
        .collect::<PyResult<Vec<_>>>()?;
    let events = Events {
        time: &values[0],
        latitude: &values[1],
        longitude: &values[2],
        magnitude: &values[3],
    };
    let depth = values.get(4).map_or(&[][..], |z| z);
    let result = common::detach(py, || run(&events, depth))?.map_err(value_error)?;
    let columns = Columns::new(py);
    fill(&columns, result)?;
    let out = columns.into_dict();
    a.attach(&out)?;
    Ok(out)
}

fn put_clusters(out: &Columns<'_>, clusters: Clusters) -> PyResult<()> {
    columns!(into *out, clusters; cluster_id, is_mainshock);
    Ok(())
}

/// Clusters by the windows of Gardner and Knopoff, from times (s), epicentres
/// (degrees) and magnitudes. Returns a dict of ``cluster_id`` (int64) and
/// ``is_mainshock`` (bool), one value per event.
#[pyfunction]
#[pyo3(signature = (time, latitude, longitude, magnitude, _debug_input_addresses=false))]
fn decluster_windows<'py>(
    time: &Bound<'py, PyAny>,
    latitude: &Bound<'py, PyAny>,
    longitude: &Bound<'py, PyAny>,
    magnitude: &Bound<'py, PyAny>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    on_catalog(
        &[time, latitude, longitude, magnitude],
        _debug_input_addresses,
        |events, _| decluster::windows(events),
        put_clusters,
    )
}

/// Clusters by the links of Reasenberg, with depths (m, NaN if unknown).
/// Returns what ``decluster_windows`` does.
#[pyfunction]
#[pyo3(signature = (
    time, latitude, longitude, magnitude, depth, completeness_magnitude,
    _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn decluster_links<'py>(
    time: &Bound<'py, PyAny>,
    latitude: &Bound<'py, PyAny>,
    longitude: &Bound<'py, PyAny>,
    magnitude: &Bound<'py, PyAny>,
    depth: &Bound<'py, PyAny>,
    completeness_magnitude: f64,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = decluster_params(params, "decluster_links")?;
    on_catalog(
        &[time, latitude, longitude, magnitude, depth],
        _debug_input_addresses,
        |events, depth| decluster::links(events, depth, completeness_magnitude, &p),
        put_clusters,
    )
}

/// Clusters by nearest neighbours. Returns what ``decluster_windows`` does
/// and ``parent`` (int64, the position of the nearest earlier event, -1 for
/// none), ``nearest_neighbor_distance`` (years km^d), ``rescaled_time``
/// (years), ``rescaled_distance`` (km^d), the float ``threshold`` and
/// ``threshold_doubt``: why a fitted one may divide nothing, else None.
#[pyfunction]
#[pyo3(signature = (
    time, latitude, longitude, magnitude, _debug_input_addresses=false, **params
))]
fn decluster_nearest_neighbors<'py>(
    time: &Bound<'py, PyAny>,
    latitude: &Bound<'py, PyAny>,
    longitude: &Bound<'py, PyAny>,
    magnitude: &Bound<'py, PyAny>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = decluster_params(params, "decluster_nearest_neighbors")?;
    on_catalog(
        &[time, latitude, longitude, magnitude],
        _debug_input_addresses,
        |events, _| decluster::nearest_neighbors(events, &p),
        |out, r| {
            put_clusters(out, r.clusters)?;
            columns!(into *out, r; parent, nearest_neighbor_distance, rescaled_time,
                rescaled_distance, scalar threshold, scalar threshold_doubt);
            Ok(())
        },
    )
}

/// The ETAS model that explains the events of a region best, from times (s),
/// epicentres (degrees) and magnitudes.
///
/// ``region`` is a list of corners, each a latitude and a longitude
/// (degrees). The parameters ``start`` and ``end`` (s) are those of the first
/// and the last event given by default; ``as_original`` fits as the original does,
/// for the tests. Returns a dict of ``parameters``, a list of tuples of the
/// name, the value, its uncertainty, the ends of its 95 % interval and its
/// resolution; the float ``area`` (m^2) and the bool ``converged``; and, for
/// each event used, its position ``event``
/// (int64), ``background_probability``, ``parent`` (int64, the position of
/// the event that most probably triggered it, -1 for none),
/// ``parent_probability``, ``n_aftershocks`` and ``expected_aftershocks``.
#[pyfunction]
#[pyo3(signature = (
    time, latitude, longitude, magnitude, completeness_magnitude, region,
    _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn fit_etas<'py>(
    time: &Bound<'py, PyAny>,
    latitude: &Bound<'py, PyAny>,
    longitude: &Bound<'py, PyAny>,
    magnitude: &Bound<'py, PyAny>,
    completeness_magnitude: f64,
    region: Vec<[f64; 2]>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut p = EtasParams::default();
    apply(&mut p, params, "fit_etas")?;
    let region = Region::new(&region).map_err(value_error)?;
    on_catalog(
        &[time, latitude, longitude, magnitude],
        _debug_input_addresses,
        |events, _| etas::fit(events, completeness_magnitude, &region, &p),
        |out, r| {
            let row = |x: &Estimate| {
                (
                    x.name,
                    x.value,
                    x.uncertainty,
                    x.lower,
                    x.upper,
                    x.resolution,
                )
            };
            let parameters: Vec<_> = r.parameters.iter().map(row).collect();
            out.put_value("parameters", parameters)?;
            columns!(into *out, r; scalar converged, scalar area,
                event, background_probability, parent, parent_probability, n_aftershocks,
                expected_aftershocks);
            Ok(())
        },
    )
}

/// A random catalog of the ETAS model of a dict of parameters, from
/// ``start`` to ``end`` (s) in ``region``, with the aftershocks of the events
/// given up to the start.
///
/// Returns a dict of ``time`` (s), ``latitude``, ``longitude``, ``magnitude``,
/// ``parent`` (int64: the position of the event that triggered it among the
/// events given, followed by these; -1 for a background event) and
/// ``in_region`` (bool), one value per event in the order of time.
#[pyfunction]
#[pyo3(signature = (
    time, latitude, longitude, magnitude, model, region, start, end,
    _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn simulate_etas<'py>(
    time: &Bound<'py, PyAny>,
    latitude: &Bound<'py, PyAny>,
    longitude: &Bound<'py, PyAny>,
    magnitude: &Bound<'py, PyAny>,
    model: &Bound<'py, PyDict>,
    region: Vec<[f64; 2]>,
    start: f64,
    end: f64,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut m = Model::default();
    apply(&mut m, Some(model), "simulate_etas")?;
    let mut p = SimulationParams::default();
    apply(&mut p, params, "simulate_etas")?;
    let region = Region::new(&region).map_err(value_error)?;
    on_catalog(
        &[time, latitude, longitude, magnitude],
        _debug_input_addresses,
        |events, _| etas::simulate(&m, &region, start, end, events, &p),
        |out, r| {
            columns!(into *out, r; time, latitude, longitude, magnitude, parent, in_region);
            Ok(())
        },
    )
}

fn planes_params(
    max_separation: f64,
    params: Option<&Bound<'_, PyDict>>,
    function: &str,
) -> PyResult<PlanesParams> {
    let mut p = PlanesParams::default();
    apply(&mut p, params, function)?;
    p.validate(max_separation).map_err(value_error)?;
    Ok(p)
}

/// Check the parameters of ``event_planes`` without data: ``TypeError`` for
/// an unknown name, ``ValueError`` for a bad value.
#[pyfunction]
#[pyo3(signature = (max_separation, **params))]
fn check_planes_params(max_separation: f64, params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    planes_params(max_separation, params, "check_planes_params").map(drop)
}

/// The result of `run`, on seis's threads, on the columns of `events`, as a
/// dict of the columns `fill` puts.
fn on_events<'py, T: Send>(
    events: &Bound<'py, PyDict>,
    addresses: bool,
    run: impl FnOnce(&planes::Events) -> Result<T> + Send,
    fill: impl FnOnce(&Columns<'py>, T) -> PyResult<()>,
) -> PyResult<Bound<'py, PyDict>> {
    let py = events.py();
    let table = Table::new("events", events);
    let column = |name| slice(table.f64(name)?, name);
    let events = planes::Events {
        time: &column("time")?,
        latitude: &column("latitude")?,
        longitude: &column("longitude")?,
        depth: &column("depth")?,
        major_error: &column("major_error")?,
        minor_error: &column("minor_error")?,
        error_azimuth: &column("error_azimuth")?,
        depth_error: &column("depth_error")?,
    };
    let result = common::detach(py, || run(&events))?.map_err(value_error)?;
    let columns = Columns::new(py);
    fill(&columns, result)?;
    let out = columns.into_dict();
    let mut a = Addresses::new(addresses);
    table.record(&mut a);
    a.attach(&out)?;
    Ok(out)
}

/// The plane at each event through those up to ``max_separation`` (m) from it.
///
/// ``events`` is a dict of columns (float64): ``time`` (s, read with a
/// ``max_time_difference`` only), ``latitude``, ``longitude``, ``depth`` (m)
/// and one standard deviation of the location: the semi-axes ``major_error``
/// and ``minor_error`` (m) of the epicentre's ellipse, the ``error_azimuth``
/// (degrees) of the major one, and ``depth_error`` (m). Returns a dict of
/// ``strike``, ``dip``, ``normal_uncertainty``, ``planarity``, ``n_events``
/// (int64) and ``plane_fraction``, one value per event.
#[pyfunction]
#[pyo3(signature = (events, max_separation, _debug_input_addresses=false, **params))]
fn event_planes<'py>(
    events: &Bound<'py, PyDict>,
    max_separation: f64,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = planes_params(max_separation, params, "event_planes")?;
    on_events(
        events,
        _debug_input_addresses,
        |events| planes::event_planes(events, max_separation, &p),
        |out, r| {
            columns!(into *out, r; strike, dip, normal_uncertainty, planarity, n_events,
                plane_fraction);
            Ok(())
        },
    )
}

fn faults_params(params: Option<&Bound<'_, PyDict>>, function: &str) -> PyResult<FaultsParams> {
    let mut p = FaultsParams::default();
    apply(&mut p, params, function)?;
    p.validate().map_err(value_error)?;
    Ok(p)
}

/// Check the parameters of ``fault_planes`` without data: ``TypeError`` for
/// an unknown name, ``ValueError`` for a bad value.
#[pyfunction]
#[pyo3(signature = (**params))]
fn check_faults_params(params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    faults_params(params, "check_faults_params").map(drop)
}

/// The planes that the events lie on, from the columns that ``event_planes``
/// takes. Returns a dict of, one value per plane, ``latitude``, ``longitude``,
/// ``depth`` (m), ``strike``, ``dip``, ``length``, ``width`` (m), ``n_events``
/// (int64), ``planarity``, ``thickness`` (m), ``normal_uncertainty`` and
/// ``plane_fraction``; one value per event, ``plane_id`` (int64, -1 for none) and
/// ``membership``; and, one per group that too few trials found again,
/// ``left_out_events`` (int64) and ``left_out_fraction``.
/// ``as_original`` takes the groups of the original, for the comparison with it.
#[pyfunction]
#[pyo3(signature = (events, _debug_input_addresses=false, **params))]
fn fault_planes<'py>(
    events: &Bound<'py, PyDict>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = faults_params(params, "fault_planes")?;
    on_events(
        events,
        _debug_input_addresses,
        |events| faults::fault_planes(events, &p),
        |out, r| {
            columns!(into *out, r; latitude, longitude, depth, strike, dip, length, width,
                n_events, planarity, thickness, normal_uncertainty, plane_fraction, plane_id,
                membership, left_out_events, left_out_fraction);
            Ok(())
        },
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; completeness_magnitude, b_value, b_positive, check_params, decluster_windows,
        decluster_links, decluster_nearest_neighbors, check_decluster_params);
    functions!(m; event_planes, check_planes_params, fault_planes, check_faults_params);
    functions!(m; fit_etas, simulate_etas);
    let all = dump(m.py(), &Params::default())?;
    all.update(dump(m.py(), &DeclusterParams::default())?.as_mapping())?;
    let defaults = PyDict::new(m.py());
    for (section, names) in SECTIONS {
        let values = PyDict::new(m.py());
        for name in *names {
            values.set_item(name, all.as_any().get_item(name)?)?;
        }
        defaults.set_item(section, values)?;
    }
    let planes = dump(m.py(), &PlanesParams::default())?;
    defaults.set_item("event_planes", planes)?;
    let faults = dump(m.py(), &FaultsParams::default())?;
    faults.del_item("as_original")?;
    defaults.set_item("fault_planes", faults)?;
    let simulation = dump(m.py(), &SimulationParams::default())?;
    defaults.set_item("simulate_etas", simulation)?;
    m.add("ETAS_PARAMETERS", <Model as Settings>::NAMES.to_vec())?;
    m.add("DEFAULTS", defaults)?;
    // The largest inputs of a call (``seis.catalog.LIMITS``).
    let limits = PyDict::new(m.py());
    limits.set_item("max_trials", planes::MAX_TRIALS)?;
    limits.set_item("max_simulated_events", etas::MAX_EVENTS)?;
    m.add("LIMITS", limits)?;
    let methods: Vec<&str> = COMPLETENESS_METHODS.iter().map(|(name, _)| *name).collect();
    m.add("COMPLETENESS_METHODS", methods)?;
    Ok(())
}
