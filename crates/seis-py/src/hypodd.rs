//! Bindings of the HypoDD rewrite (``seis._seis.hypodd``).
//!
//! Tables are dicts of one-dimensional numpy columns: float64 values and
//! int64 row indices, ids and codes. They are borrowed without copying
//! (any strides, but aligned and with strides of whole items). Results are
//! dicts of columns moved into numpy without copying; text (station codes,
//! cluster messages) comes as pyarrow ``large_string`` arrays, as in every
//! seis binding (``common::Columns::put_text``). Station ``codes`` are
//! taken as such arrays (e.g. the ``code`` column of ``parse_stations``),
//! pandas ``str`` Series or sequences of ``str``. Rows refer to each
//! other by index (a pick's ``event`` is a row of the event table). Phase
//! codes are 0 (P) and 1 (S). Depths are m (positive down, from the
//! model's datum), elevations m, times s, distances m, velocities m/s.
//! The crate keeps the original's km and km/s: lengths are converted here,
//! scalars as they are read or written, event, residual and model columns
//! by a bounded Rust-side km copy (one value per row, made after the table
//! recorded the caller's arrays, so inputs stay borrowed), ray coordinates
//! at their point of use and result columns in place before they move into
//! numpy (`to_metres`). Parameters are
//! keyword arguments (``**params``) that default to ``None``, which takes
//! the Rust default (``DEFAULTS``); ``check_params`` and
//! ``check_ph2dt_params`` check them without data. Unknown parameters
//! raise ``TypeError``; invalid parameters and inconsistent tables raise
//! ``ValueError`` (naming a column as ``table['column']``); bad values of
//! single events (NaN, out-of-range coordinates) fail only those events,
//! as the status columns report.

use numpy::ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use seis_hypodd::cluster::DataTypes;
use seis_hypodd::control::{self, HypoddControl, HypoddFiles, Ph2dtControl};
use seis_hypodd::data::{
    CatalogDt, CatalogDtRef, CrossDt, CrossDtRef, Events, EventsRef, PicksRef, StationsRef,
};
use seis_hypodd::output::{self, EventColumns, ResidualColumns, StationColumns};
use seis_hypodd::ph2dt::{Ph2dtConfig, Ph2dtResult, Ph2dtStatus};
use seis_hypodd::relocate::{
    EventStatus, HypoddConfig, IterationSet, MAX_SVD_EVENTS, PhaseSelection, Relocation, Solver,
    StartLocations, default_iterations,
};
use seis_hypodd::velocity::Ray;
use seis_hypodd::{Phase, io, velocity::LayeredModel};

use crate::common::settings::{
    Setting, Settings, apply, apply_with, choice, choice_name, dump, skip_none, unexpected_keyword,
};
use crate::common::units::{M_PER_KM, Metres, km, km_bounded, m, to_m};
use crate::common::{
    Addresses, Columns, MAX_ROWS, Strings, Table, Text, columns, detach, detach_serial,
    detach_with, functions, rows_checked, settings, value_error, view, view_opt,
};

/// A float64 column (m) of `t` as km, copied (at most `max` rows).
fn km_column(t: &Table<'_>, name: &str, max: usize) -> PyResult<Array1<f64>> {
    km_bounded(
        &format!("the length of {}", t.label(name)),
        t.f64(name)?,
        max,
    )
}

/// An optional float64 column (m) of `t` as km, copied (at most `max`
/// rows).
fn km_column_opt(t: &Table<'_>, name: &str, max: usize) -> PyResult<Option<Array1<f64>>> {
    t.f64_opt(name)?
        .map(|v| km_bounded(&format!("the length of {}", t.label(name)), v, max))
        .transpose()
}

/// The lengths of an event table in the crate's km: ``depth`` and the
/// optional ``horizontal_error`` and ``depth_error``.
struct EventKm {
    depth: Array1<f64>,
    eh: Option<Array1<f64>>,
    ez: Option<Array1<f64>>,
}

impl EventKm {
    fn of(t: &Table<'_>) -> PyResult<Self> {
        let max = seis_hypodd::MAX_EVENTS;
        Ok(Self {
            depth: km_column(t, "depth", max)?,
            eh: km_column_opt(t, "horizontal_error", max)?,
            ez: km_column_opt(t, "depth_error", max)?,
        })
    }
}

fn events_ref<'a>(t: &'a Table<'_>, km: &'a EventKm) -> PyResult<EventsRef<'a>> {
    Ok(EventsRef {
        time: t.f64("time")?,
        lat: t.f64("latitude")?,
        lon: t.f64("longitude")?,
        depth: km.depth.view(),
        mag: t.f64_opt("magnitude")?,
        eh: km.eh.as_ref().map(|a| a.view()),
        ez: km.ez.as_ref().map(|a| a.view()),
        rms: t.f64_opt("rms")?,
        id: t.i64("id")?,
    })
}

fn stations_ref<'a>(t: &'a Table<'_>) -> PyResult<StationsRef<'a>> {
    Ok(StationsRef {
        lat: t.f64("latitude")?,
        lon: t.f64("longitude")?,
        elev: t.f64("elevation")?,
    })
}

fn picks_ref<'a>(t: &'a Table<'_>) -> PyResult<PicksRef<'a>> {
    Ok(PicksRef {
        time: t.f64("time")?,
        weight: t.f64("weight")?,
        event: t.i64("event")?,
        station: t.i64("station")?,
        phase: t.i64("phase")?,
    })
}

fn catalog_dt_ref<'a>(t: &'a Table<'_>) -> PyResult<CatalogDtRef<'a>> {
    Ok(CatalogDtRef {
        tt1: t.f64("travel_time_1")?,
        tt2: t.f64("travel_time_2")?,
        weight: t.f64("weight")?,
        ev1: t.i64("event_1")?,
        ev2: t.i64("event_2")?,
        station: t.i64("station")?,
        phase: t.i64("phase")?,
    })
}

fn cross_dt_ref<'a>(t: &'a Table<'_>) -> PyResult<CrossDtRef<'a>> {
    Ok(CrossDtRef {
        dt: t.f64("dt")?,
        weight: t.f64("weight")?,
        otc: t.f64_opt("origin_time_correction")?,
        ev1: t.i64("event_1")?,
        ev2: t.i64("event_2")?,
        station: t.i64("station")?,
        phase: t.i64("phase")?,
    })
}

fn catalog_dt_dict<'py>(py: Python<'py>, dt: CatalogDt) -> PyResult<Bound<'py, PyDict>> {
    Ok(columns!(py, dt;
        "event_1" => ev1, "event_2" => ev2, station, "travel_time_1" => tt1,
        "travel_time_2" => tt2, weight, phase, "pick_1" => pick1, "pick_2" => pick2,
    )
    .into_dict())
}

fn cross_dt_dict<'py>(py: Python<'py>, dt: CrossDt) -> PyResult<Bound<'py, PyDict>> {
    Ok(columns!(py, dt;
        "event_1" => ev1, "event_2" => ev2, station, dt, weight, phase,
        "origin_time_correction" => otc,
    )
    .into_dict())
}

fn events_dict<'py>(py: Python<'py>, mut e: Events) -> PyResult<Bound<'py, PyDict>> {
    for v in [&mut e.depth, &mut e.eh, &mut e.ez] {
        to_m(v);
    }
    Ok(columns!(py, e;
        id, time, "latitude" => lat, "longitude" => lon, depth, "magnitude" => mag,
        "horizontal_error" => eh, "depth_error" => ez, rms,
    )
    .into_dict())
}

// The ph2dt parameters (keyword arguments of :func:`ph2dt`).
settings! { Ph2dtConfig {
    min_weight, "max_distance" => max_dist as Metres, "max_separation" => max_sep as Metres,
    "max_neighbors" => max_ngh, "min_links" => min_lnk, "min_observations" => min_obs,
    "max_observations" => max_obs,
} }

/// The ph2dt configuration from the keyword parameters of `function`,
/// validated.
fn ph2dt_config(params: Option<&Bound<'_, PyDict>>, function: &str) -> PyResult<Ph2dtConfig> {
    let mut c = Ph2dtConfig::default();
    apply(&mut c, params, function)?;
    c.validate().map_err(value_error)?;
    Ok(c)
}

/// Check the parameters of :func:`ph2dt` (keyword arguments) without any
/// data: ``TypeError`` for an unknown name, ``ValueError`` for a bad value.
#[pyfunction]
#[pyo3(signature = (**params))]
fn check_ph2dt_params(params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    ph2dt_config(params, "check_ph2dt_params").map(drop)
}

fn ph2dt_result<'py>(py: Python<'py>, mut r: Ph2dtResult) -> PyResult<Bound<'py, PyDict>> {
    to_m(&mut r.outliers.separation);
    let s = &mut r.stats;
    for v in [
        &mut s.avg_offset,
        &mut s.avg_offset_strong,
        &mut s.max_offset_strong,
    ] {
        *v = m(*v);
    }
    let out = Columns::new(py);
    out.put("status", r.status)?
        .put("invalid_row", r.invalid_row)?
        .put_value("dt", catalog_dt_dict(py, r.dt)?)?;
    let outliers = columns!(py, r.outliers;
        "event_1" => ev1, "event_2" => ev2, station, phase, separation,
        "travel_time_1" => tt1, "travel_time_2" => tt2, "pick_1" => pick1, "pick_2" => pick2,
    );
    out.put_value("outliers", outliers.into_dict())?;
    let stats = columns!(py, r.stats;
        scalar low_weight_picks, scalar duplicate_picks, scalar bad_station_picks,
        scalar failed_events, scalar p_pairs_total, scalar s_pairs_total, scalar outliers,
        scalar far_observations, scalar p_selected, scalar s_selected,
        scalar weakly_linked_events, scalar linked_pairs, scalar avg_links_per_pair,
        scalar avg_offset, scalar avg_offset_strong, scalar max_offset_strong,
    );
    out.put_value("stats", stats.into_dict())?;
    Ok(out.into_dict())
}

/// Catalog differential times from absolute picks (ph2dt).
///
/// ``events`` (id, time, latitude, longitude, depth in m), ``stations``
/// (latitude, longitude, elevation in m) and ``picks`` (event and station
/// rows, time: travel time in s, weight, phase) are dicts of columns.
/// Returns a dict with ``dt`` (event_1, event_2, station, travel_time_1,
/// travel_time_2, weight, phase, pick_1, pick_2: rows of the input
/// tables), ``outliers`` (the same without the weight, plus the
/// separation in m), ``status`` (per event; see ``PH2DT_STATUS``),
/// ``invalid_row`` (the invalid pick of an event with status 3, else -1)
/// and ``stats``. The parameters (``**params``) are those of
/// ``DEFAULTS["ph2dt"]``.
#[pyfunction]
#[pyo3(signature = (events, stations, picks, *, _debug_input_addresses=false, **params))]
fn ph2dt<'py>(
    py: Python<'py>,
    events: &Bound<'py, PyDict>,
    stations: &Bound<'py, PyDict>,
    picks: &Bound<'py, PyDict>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let config = ph2dt_config(params, "ph2dt")?;
    let e = Table::new("events", events);
    let s = Table::new("stations", stations);
    let p = Table::new("picks", picks);
    let ekm = EventKm::of(&e)?;
    let (ev, st, pk) = (events_ref(&e, &ekm)?, stations_ref(&s)?, picks_ref(&p)?);
    let mut a = Addresses::new(_debug_input_addresses);
    for t in [&e, &s, &p] {
        t.record(&mut a);
    }
    let r = detach(py, || seis_hypodd::ph2dt(ev, st, pk, &config))?.map_err(value_error)?;
    let out = ph2dt_result(py, r)?;
    a.attach(&out)?;
    Ok(out)
}

/// The layered model of layer tops (m) and velocities (m/s), in the
/// crate's km and km/s.
fn model(
    top: &PyReadonlyArray1<'_, f64>,
    vp: &PyReadonlyArray1<'_, f64>,
    vs: &PyReadonlyArray1<'_, f64>,
) -> PyResult<LayeredModel> {
    let column =
        |a, name: &str| km_bounded(&format!("the length of {name}"), view(a, name)?, MAX_ROWS);
    let (t, p, s) = (
        column(top, "model_top")?,
        column(vp, "model_vp")?,
        column(vs, "model_vs")?,
    );
    LayeredModel::from_velocities(t.view(), p.view(), s.view()).map_err(value_error)
}

/// The names of the phase selections (``phases``).
const PHASES: &[(&str, PhaseSelection)] = &[
    ("P", PhaseSelection::P),
    ("S", PhaseSelection::S),
    ("PS", PhaseSelection::Both),
];

/// The names of the start locations (``start``).
const STARTS: &[(&str, StartLocations)] = &[
    ("catalog", StartLocations::Catalog),
    ("centroid", StartLocations::Centroid),
];

/// The names of the solvers (``solver``).
const SOLVERS: &[(&str, Solver)] = &[("svd", Solver::Svd), ("lsqr", Solver::Lsqr)];

/// The names of the data types (``data``).
const DATA: &[(&str, DataTypes)] = &[
    ("cc", DataTypes::Cross),
    ("ct", DataTypes::Catalog),
    ("both", DataTypes::Both),
];

macro_rules! named {
    ($t:ty, $names:expr) => {
        impl Setting for $t {
            fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
                choice(value, name, $names)
            }
            fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                choice_name(self, $names).to_string().put(py)
            }
        }
    };
}
named!(PhaseSelection, PHASES);
named!(StartLocations, STARTS);
named!(Solver, SOLVERS);

/// The data types named `s` (``data``).
fn data_of(s: &str) -> PyResult<DataTypes> {
    DATA.iter()
        .find(|(n, _)| *n == s)
        .map(|(_, d)| *d)
        .ok_or_else(|| value_error(format!("data must be 'cc', 'ct' or 'both', got {s:?}")))
}

/// Most iterations accepted over all sets: the iteration log grows with
/// them, and far fewer are ever useful.
const MAX_ITERATIONS: f64 = 1e5;

/// Iteration sets of an (n, 10) array (NITER WTCCP WTCCS WRCC WDCC WTCTP
/// WTCTS WRCT WDCT DAMP; the distance cutoffs WDCC and WDCT in m).
/// A WDCC/WDCT distance cutoff (m) in km; one that is not positive is off,
/// hypoDD's -9 (which reads other negative values, e.g. -0.009, as cutoffs).
fn cutoff_km(x: f64) -> f64 {
    if x > 0.0 { km(x) } else { -9.0 }
}

fn iteration_sets(a: ArrayView2<'_, f64>) -> PyResult<Vec<IterationSet>> {
    if a.ncols() != 10 || a.nrows() == 0 {
        return Err(value_error(format!(
            "iterations must be an (n, 10) array with n > 0, got shape ({}, {})",
            a.nrows(),
            a.ncols()
        )));
    }
    let mut total = 0.0;
    let mut sets = Vec::with_capacity(a.nrows().min(1024));
    for (k, r) in a.rows().into_iter().enumerate() {
        let n = r[0];
        if !(n >= 0.0 && n.fract() == 0.0) {
            // Sets are numbered from 1, as in the crate's errors.
            return Err(value_error(format!(
                "iteration set {}: NITER must be a whole number >= 0, got {n}",
                k + 1
            )));
        }
        total += n;
        if total > MAX_ITERATIONS {
            return Err(value_error(format!(
                "the iteration counts must add up to at most {MAX_ITERATIONS}"
            )));
        }
        sets.push(IterationSet {
            niter: n as usize,
            wt_ccp: r[1],
            wt_ccs: r[2],
            wr_cc: r[3],
            wd_cc: cutoff_km(r[4]),
            wt_ctp: r[5],
            wt_cts: r[6],
            wr_ct: r[7],
            wd_ct: cutoff_km(r[8]),
            damp: r[9],
        });
    }
    Ok(sets)
}

fn iteration_array(sets: &[IterationSet]) -> Array2<f64> {
    let mut a = Array2::zeros((sets.len(), 10));
    for (k, s) in sets.iter().enumerate() {
        let v = [
            s.niter as f64,
            s.wt_ccp,
            s.wt_ccs,
            s.wr_cc,
            m(s.wd_cc),
            s.wt_ctp,
            s.wt_cts,
            s.wr_ct,
            m(s.wd_ct),
            s.damp,
        ];
        for (j, x) in v.into_iter().enumerate() {
            a[[k, j]] = x;
        }
    }
    a
}

// The hypoDD parameters (keyword arguments of :func:`relocate`).
settings! { HypoddConfig {
    phases, "max_distance" => max_dist as Metres, "min_obs_cc" => obs_cc,
    "min_obs_ct" => obs_ct, "min_pair_station_distance" => min_ds as Metres,
    "max_pair_station_distance" => max_ds as Metres, max_gap,
    start, solver, remove_airquakes, cluster, lsqr_errors,
} }

/// The hypoDD configuration for `data` and `model` from the keyword
/// parameters `params` (applied with `set`, which returns false for a name
/// it does not take; unknown names are ``TypeError`` of `function`), the
/// ``iterations`` sets (default: those of `data`) and ``event_ids``,
/// validated.
fn hypodd_config(
    data: DataTypes,
    model: LayeredModel,
    iterations: Option<ArrayView2<'_, f64>>,
    event_ids: Option<ArrayView1<'_, i64>>,
    params: Option<&Bound<'_, PyDict>>,
    function: &str,
    takes: impl Fn(&str) -> bool,
) -> PyResult<HypoddConfig> {
    let mut c = HypoddConfig::new(model);
    c.data = data;
    apply_with(
        params,
        skip_none(
            |n| takes(n) && HypoddConfig::NAMES.contains(&n),
            |n, v| if takes(n) { c.set(n, v) } else { Ok(false) },
        ),
        |n| unexpected_keyword(function, n),
    )?;
    c.iterations = match iterations {
        Some(a) => iteration_sets(a)?,
        None => default_iterations(data),
    };
    c.event_ids = match event_ids {
        Some(a) if a.len() > seis_hypodd::MAX_EVENTS => {
            return Err(value_error(format!(
                "event_ids has {} entries, more than the limit of {}",
                a.len(),
                seis_hypodd::MAX_EVENTS
            )));
        }
        Some(a) => a.to_vec(),
        None => Vec::new(),
    };
    c.validate().map_err(value_error)?;
    Ok(c)
}

/// The model of :func:`defaults` and :func:`check_params` (no model given).
fn placeholder_model() -> PyResult<LayeredModel> {
    LayeredModel::new(&[0.0], &[6.0], &[1.73]).map_err(value_error)
}

/// Check the parameters of :func:`relocate` (keyword arguments, with the
/// ``iterations`` sets and ``event_ids`` arrays it takes) without any data:
/// ``TypeError`` for an unknown name, ``ValueError`` for a bad value or an
/// invalid combination (``HypoddConfig::validate``). ``data`` (``"cc"``,
/// ``"ct"`` or ``"both"``, the differential times that will be given)
/// chooses the default iteration sets. ``model``, the ``(model_top,
/// model_vp, model_vs)`` arrays of :func:`relocate`, is checked first, as
/// :func:`relocate` checks it; by default no model is checked.
#[pyfunction]
#[pyo3(signature = (*, data="both", model=None, iterations=None, event_ids=None, **params))]
fn check_params(
    data: &str,
    model: Option<(
        PyReadonlyArray1<'_, f64>,
        PyReadonlyArray1<'_, f64>,
        PyReadonlyArray1<'_, f64>,
    )>,
    iterations: Option<PyReadonlyArray2<'_, f64>>,
    event_ids: Option<PyReadonlyArray1<'_, i64>>,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let data = data_of(data)?;
    let model = match &model {
        Some((top, vp, vs)) => self::model(top, vp, vs)?,
        None => placeholder_model()?,
    };
    hypodd_config(
        data,
        model,
        view_opt(&iterations, "iterations")?,
        view_opt(&event_ids, "event_ids")?,
        params,
        "check_params",
        |_| true,
    )
    .map(drop)
}

fn relocation<'py>(
    py: Python<'py>,
    mut r: Relocation,
    detail: seis_hypodd::SelectionDetail,
    message: Text,
) -> PyResult<Bound<'py, PyDict>> {
    // The offsets, errors and adjustments are the crate's m already.
    to_m(&mut r.events.depth);
    to_m(&mut r.clusters.depth);
    to_m(&mut r.residuals.separation);
    let out = Columns::new(py);
    let events = columns!(py, r.events;
        status, invalid_row, cluster, "latitude" => lat, "longitude" => lon, depth, time,
        x, y, z, initial_x, initial_y, initial_z, "x_error" => ex, "y_error" => ey,
        "z_error" => ez, "time_error" => et, n_cc_p, n_cc_s, n_ct_p, n_ct_s, rms_cc, rms_ct,
    );
    out.put_value("events", events.into_dict())?;
    let clusters = columns!(py, r.clusters;
        number, n_events, status, "latitude" => lat, "longitude" => lon, depth,
        text "message" = message,
    );
    out.put_value("clusters", clusters.into_dict())?;
    let stations = columns!(py, r.stations;
        station, n_cc_p, n_cc_s, n_ct_p, n_ct_s, rms_cc, rms_ct, cluster,
    );
    out.put_value("stations", stations.into_dict())?;
    let residuals = columns!(py, r.residuals;
        station, "event_1" => ev1, "event_2" => ev2, kind, input_row, dt, weight_apriori,
        residual, weight, separation, cluster,
    );
    out.put_value("residuals", residuals.into_dict())?;
    let iterations = columns!(py, r.iterations;
        cluster, iteration, successful, events_pct, ct_pct, cc_pct, rms_ct, rms_ct_change,
        rms_cc, rms_cc_change, rms_station, rms_station_row, dx, dy, dz, dt, os, airquakes,
        cnd, "mean_x_error" => mean_ex, "mean_y_error" => mean_ey, "mean_z_error" => mean_ez,
        "mean_time_error" => mean_et,
    );
    out.put_value("iterations", iterations.into_dict())?;
    let selection = columns!(py, r.selection;
        scalar stations_used, scalar cc_read, scalar ct_read, scalar cc_kept, scalar ct_kept,
        scalar cc_unknown_otc, scalar bad_station, scalar pair_station_distance, scalar gap,
    )
    .into_dict();
    selection.set_item("station_distance", detail.station_distance)?;
    out.put_value("selection", selection)?;
    Ok(out.into_dict())
}

/// Double-difference relocation (hypoDD).
///
/// ``events`` (id, time, latitude, longitude, depth in m; optional
/// magnitude, horizontal_error and depth_error in m, rms) and ``stations``
/// (latitude, longitude, elevation in m) are dicts of columns;
/// ``catalog_dt`` (event_1, event_2, station, travel_time_1,
/// travel_time_2, weight, phase) and ``cross_dt`` (event_1, event_2,
/// station, dt, weight, phase, optional origin_time_correction with NaN
/// for unknown) hold the differential times (give at least one). The
/// layered model has layer tops ``model_top`` (m) and velocities
/// ``model_vp`` and ``model_vs`` (m/s). ``iterations`` is an (n, 10)
/// array of sets (NITER WTCCP WTCCS WRCC WDCC WTCTP WTCTS WRCT WDCT DAMP);
/// by default the ``iterations_<data>`` of ``DEFAULTS`` for the data
/// given. The other parameters (``**params``) are those of ``DEFAULTS``
/// (see :func:`check_params`). Returns a dict of tables (dicts of
/// columns): ``events`` (one row per input event; see ``seis.locate.hypodd.STATUS``),
/// ``clusters``, ``stations``, ``residuals``, ``iterations``, and the
/// ``selection`` counts.
#[pyfunction]
#[pyo3(signature = (
    events, stations, model_top, model_vp, model_vs, *, catalog_dt=None, cross_dt=None,
    iterations=None, event_ids=None, _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn relocate<'py>(
    py: Python<'py>,
    events: &Bound<'py, PyDict>,
    stations: &Bound<'py, PyDict>,
    model_top: PyReadonlyArray1<'py, f64>,
    model_vp: PyReadonlyArray1<'py, f64>,
    model_vs: PyReadonlyArray1<'py, f64>,
    catalog_dt: Option<Bound<'py, PyDict>>,
    cross_dt: Option<Bound<'py, PyDict>>,
    iterations: Option<PyReadonlyArray2<'py, f64>>,
    event_ids: Option<PyReadonlyArray1<'py, i64>>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let data = match (&catalog_dt, &cross_dt) {
        (Some(_), Some(_)) => DataTypes::Both,
        (Some(_), None) => DataTypes::Catalog,
        (None, Some(_)) => DataTypes::Cross,
        (None, None) => {
            return Err(value_error("give catalog_dt, cross_dt or both"));
        }
    };
    let config = hypodd_config(
        data,
        model(&model_top, &model_vp, &model_vs)?,
        view_opt(&iterations, "iterations")?,
        view_opt(&event_ids, "event_ids")?,
        params,
        "relocate",
        |_| true,
    )?;
    let e = Table::new("events", events);
    let s = Table::new("stations", stations);
    let ct = catalog_dt.as_ref().map(|d| Table::new("catalog_dt", d));
    let cc = cross_dt.as_ref().map(|d| Table::new("cross_dt", d));
    let ekm = EventKm::of(&e)?;
    let (ev, st) = (events_ref(&e, &ekm)?, stations_ref(&s)?);
    let ctv = ct.as_ref().map(catalog_dt_ref).transpose()?;
    let ccv = cc.as_ref().map(cross_dt_ref).transpose()?;
    let mut a = Addresses::new(_debug_input_addresses);
    for t in [Some(&e), Some(&s), ct.as_ref(), cc.as_ref()]
        .into_iter()
        .flatten()
    {
        t.record(&mut a);
    }
    let (r, detail, message) = detach_with(py, |u| {
        let (mut r, detail) = seis_hypodd::relocate_counted(ev, st, ctv, ccv, &config)?;
        let [message] = u.take([&mut r.clusters.message]);
        Ok::<_, seis_hypodd::Error>((r, detail, message))
    })?
    .map_err(value_error)?;
    let out = relocation(py, r, detail, message)?;
    a.attach(&out)?;
    Ok(out)
}

/// First-arrival rays of ``phase`` (0 P, 1 S) through the layered model
/// (layer tops ``model_top`` in m, ``model_vp`` and ``model_vs`` in m/s)
/// from sources to receivers given by east and north offsets (m) and
/// depths (m, positive down from the model's datum; a receiver at
/// elevation e m is at depth -e). Returns a dict of ``time`` (s),
/// ``dtdx``, ``dtdy``, ``dtdz`` (derivatives of the time with respect to
/// the source position, s/m), ``takeoff`` (degrees from the downward
/// vertical), ``azimuth`` (degrees clockwise from north, from the source
/// to the receiver) and ``refracted`` (a head wave). Unlike ``relocate``,
/// sources are not moved off layer tops or below the surface.
#[pyfunction]
#[pyo3(signature = (
    model_top, model_vp, model_vs, phase, source_x, source_y, source_depth,
    receiver_x, receiver_y, receiver_depth
))]
#[allow(clippy::too_many_arguments)]
fn travel_times<'py>(
    py: Python<'py>,
    model_top: PyReadonlyArray1<'py, f64>,
    model_vp: PyReadonlyArray1<'py, f64>,
    model_vs: PyReadonlyArray1<'py, f64>,
    phase: PyReadonlyArray1<'py, i64>,
    source_x: PyReadonlyArray1<'py, f64>,
    source_y: PyReadonlyArray1<'py, f64>,
    source_depth: PyReadonlyArray1<'py, f64>,
    receiver_x: PyReadonlyArray1<'py, f64>,
    receiver_y: PyReadonlyArray1<'py, f64>,
    receiver_depth: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let model = model(&model_top, &model_vp, &model_vs)?;
    let ph = view(&phase, "phase")?;
    let c = [
        view(&source_x, "source_x")?,
        view(&source_y, "source_y")?,
        view(&source_depth, "source_depth")?,
        view(&receiver_x, "receiver_x")?,
        view(&receiver_y, "receiver_y")?,
        view(&receiver_depth, "receiver_depth")?,
    ];
    // Limited only when every input is broadcast (no memory behind its
    // rows): stored inputs already bound the outputs.
    let n = rows_checked(
        &[
            ("phase", &ph),
            ("source_x", &c[0]),
            ("source_y", &c[1]),
            ("source_depth", &c[2]),
            ("receiver_x", &c[3]),
            ("receiver_y", &c[4]),
            ("receiver_depth", &c[5]),
        ],
        MAX_ROWS,
    )?;
    let phases = ph
        .iter()
        .enumerate()
        .map(|(k, &p)| {
            Phase::from_code(p).ok_or_else(|| {
                value_error(format!(
                    "phase codes must be 0 (P) or 1 (S); row {k} is {p}"
                ))
            })
        })
        .collect::<PyResult<Vec<Phase>>>()?;
    if let Some(k) = (0..n).find(|&k| c.iter().any(|a| !a[k].is_finite())) {
        return Err(value_error(format!(
            "coordinates must be finite; row {k} is not"
        )));
    }
    let (columns, refracted) = detach(py, || {
        let rays: Vec<Ray> = (0..n)
            .into_par_iter()
            .map(|k| {
                model.ray(
                    phases[k],
                    [km(c[0][k]), km(c[1][k]), km(c[2][k])],
                    [km(c[3][k]), km(c[4][k]), km(c[5][k])],
                )
            })
            .collect();
        let col = |f: fn(&Ray) -> f64| rays.iter().map(f).collect::<Vec<f64>>();
        (
            [
                ("time", col(|r| r.time)),
                // s/km to s/m
                ("dtdx", col(|r| r.dtdx / M_PER_KM)),
                ("dtdy", col(|r| r.dtdy / M_PER_KM)),
                ("dtdz", col(|r| r.dtdz / M_PER_KM)),
                ("takeoff", col(|r| r.takeoff)),
                ("azimuth", col(|r| r.azimuth)),
            ],
            rays.iter().map(|r| r.refracted).collect::<Vec<bool>>(),
        )
    })?;
    let out = Columns::new(py);
    for (name, v) in columns {
        out.put(name, v)?;
    }
    out.put("refracted", refracted)?;
    Ok(out.into_dict())
}

/// Station codes, a text column without nulls ([`Strings::extract_valid`]:
/// an Arrow string array or stream, such as the ``code`` and ``station``
/// columns the parsers return, or a sequence of ``str``), as the owned
/// strings the I/O functions index (station lists are short).
fn codes(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<String>> {
    let column = Strings::extract_valid(obj, name)?;
    let out: Vec<String> = column.iter().flatten().map(str::to_owned).collect();
    debug_assert_eq!(out.len(), column.len());
    Ok(out)
}

/// Read station.dat: dict with ``code`` (pyarrow large_string array), ``latitude``,
/// ``longitude`` and ``elevation`` (m).
#[pyfunction]
fn parse_stations<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let (s, [code]) = detach_serial(py, |u| {
        let mut s = io::parse_stations(text)?;
        let t = u.take([&mut s.code]);
        Ok::<_, seis_hypodd::Error>((s, t))
    })
    .map_err(value_error)?;
    Ok(columns!(py, s;
        "latitude" => lat, "longitude" => lon, "elevation" => elev, text "code" = code,
    )
    .into_dict())
}

/// Write station.dat from the station ``codes`` and ``stations`` columns.
#[pyfunction]
fn format_stations(
    py: Python<'_>,
    codes_: &Bound<'_, PyAny>,
    stations: &Bound<'_, PyDict>,
) -> PyResult<String> {
    let c = codes(codes_, "codes")?;
    let s = Table::new("stations", stations);
    let s = stations_ref(&s)?;
    py.detach(|| io::format_stations(&c, s))
        .map_err(value_error)
}

/// Read phase.dat with the station ``codes`` (picks at other stations are
/// counted and dropped): dict with ``events``, ``picks`` and
/// ``unknown_station_picks``.
#[pyfunction]
fn parse_phase<'py>(
    py: Python<'py>,
    text: &str,
    codes_: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let c = codes(codes_, "codes")?;
    let p = py
        .detach(|| io::parse_phase(text, &c))
        .map_err(value_error)?;
    let out = Columns::new(py);
    out.put_value("events", events_dict(py, p.events)?)?
        .put_value(
            "picks",
            columns!(py, p.picks; event, station, time, weight, phase).into_dict(),
        )?
        .put_value("unknown_station_picks", p.unknown_station_picks)?
        .put_value("unknown_stations", p.unknown_stations)?;
    Ok(out.into_dict())
}

/// Write phase.dat from ``events``, ``picks`` and the station ``codes``.
#[pyfunction]
fn format_phase(
    py: Python<'_>,
    events: &Bound<'_, PyDict>,
    picks: &Bound<'_, PyDict>,
    codes_: &Bound<'_, PyAny>,
) -> PyResult<String> {
    let c = codes(codes_, "codes")?;
    let (e, p) = (Table::new("events", events), Table::new("picks", picks));
    let ekm = EventKm::of(&e)?;
    let (e, p) = (events_ref(&e, &ekm)?, picks_ref(&p)?);
    py.detach(|| io::format_phase(e, p, &c))
        .map_err(value_error)
}

/// Read event.dat: dict of event columns.
#[pyfunction]
fn parse_events<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let e = py.detach(|| io::parse_events(text)).map_err(value_error)?;
    events_dict(py, e)
}

/// Write event.dat from ``events``.
#[pyfunction]
fn format_events(py: Python<'_>, events: &Bound<'_, PyDict>) -> PyResult<String> {
    let e = Table::new("events", events);
    let ekm = EventKm::of(&e)?;
    let e = events_ref(&e, &ekm)?;
    py.detach(|| io::format_events(e)).map_err(value_error)
}

fn skips<'py>(py: Python<'py>, s: io::DtSkips) -> PyResult<Bound<'py, PyDict>> {
    Ok(columns!(py, s; scalar unknown_event, scalar unknown_station).into_dict())
}

/// Read dt.ct with the event ``ids`` and station ``codes`` (rows of other
/// events or stations are counted in ``skipped`` and dropped).
#[pyfunction]
fn parse_dt_ct<'py>(
    py: Python<'py>,
    text: &str,
    ids: PyReadonlyArray1<'py, i64>,
    codes_: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let c = codes(codes_, "codes")?;
    let ids = view(&ids, "ids")?;
    let (dt, s) = py
        .detach(|| io::parse_dt_ct(text, ids, &c))
        .map_err(value_error)?;
    let out = catalog_dt_dict(py, dt)?;
    out.set_item("skipped", skips(py, s)?)?;
    Ok(out)
}

/// Read dt.cc with the event ``ids`` and station ``codes`` (an origin
/// time correction of -999 is NaN).
#[pyfunction]
fn parse_dt_cc<'py>(
    py: Python<'py>,
    text: &str,
    ids: PyReadonlyArray1<'py, i64>,
    codes_: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let c = codes(codes_, "codes")?;
    let ids = view(&ids, "ids")?;
    let (dt, s) = py
        .detach(|| io::parse_dt_cc(text, ids, &c))
        .map_err(value_error)?;
    let out = cross_dt_dict(py, dt)?;
    out.set_item("skipped", skips(py, s)?)?;
    Ok(out)
}

/// Write dt.ct from its columns, the event ``ids`` and station ``codes``.
#[pyfunction]
fn format_dt_ct(
    py: Python<'_>,
    dt: &Bound<'_, PyDict>,
    ids: PyReadonlyArray1<'_, i64>,
    codes_: &Bound<'_, PyAny>,
) -> PyResult<String> {
    let c = codes(codes_, "codes")?;
    let d = Table::new("catalog_dt", dt);
    let (t, i) = (catalog_dt_ref(&d)?, view(&ids, "ids")?);
    // The pairs are formatted in parallel.
    detach(py, || io::format_dt_ct(t, i, &c))?.map_err(value_error)
}

/// Write dt.cc from its columns, the event ``ids`` and station ``codes``
/// (a NaN origin time correction as -999).
#[pyfunction]
fn format_dt_cc(
    py: Python<'_>,
    dt: &Bound<'_, PyDict>,
    ids: PyReadonlyArray1<'_, i64>,
    codes_: &Bound<'_, PyAny>,
) -> PyResult<String> {
    let c = codes(codes_, "codes")?;
    let d = Table::new("cross_dt", dt);
    let (t, i) = (cross_dt_ref(&d)?, view(&ids, "ids")?);
    py.detach(|| io::format_dt_cc(t, i, &c))
        .map_err(value_error)
}

/// Read ph2dt.inp: dict with ``station_file``, ``phase_file`` and the
/// parameters by their names in :func:`ph2dt`.
#[pyfunction]
fn parse_ph2dt_inp<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let c = control::parse_ph2dt_inp(text).map_err(value_error)?;
    let d = dump(py, &c.config)?;
    d.set_item("station_file", c.station_file)?;
    d.set_item("phase_file", c.phase_file)?;
    Ok(d)
}

fn file_name(name: &str, s: String) -> PyResult<String> {
    if s.chars().count() < 2 || s.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(value_error(format!(
            "{name} must have at least two characters and no white space, got {s:?}"
        )));
    }
    Ok(s)
}

/// Write ph2dt.inp; the parameters (``**params``) are those of
/// :func:`ph2dt`.
#[pyfunction]
#[pyo3(signature = (station_file, phase_file, **params))]
fn format_ph2dt_inp(
    station_file: String,
    phase_file: String,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<String> {
    let config = ph2dt_config(params, "format_ph2dt_inp")?;
    Ok(control::format_ph2dt_inp(&Ph2dtControl {
        station_file: file_name("station_file", station_file)?,
        phase_file: file_name("phase_file", phase_file)?,
        config,
    }))
}

/// Keys of the file names of hypoDD.inp, in their order there.
const FILE_KEYS: [&str; 9] = [
    "dt_cc", "dt_ct", "events", "stations", "loc", "reloc", "sta", "res", "src",
];

/// Read hypoDD.inp (version 2): dict with ``files`` (dt_cc, dt_ct, events,
/// stations, loc, reloc, sta, res, src; None when not given), ``data``
/// ('cc', 'ct' or 'both'), the model columns and the other parameters by
/// their names in :func:`relocate` (``iterations`` an (n, 10) array).
#[pyfunction]
fn parse_hypodd_inp<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let c = control::parse_hypodd_inp(text).map_err(value_error)?;
    let f = c.files;
    let files = PyDict::new(py);
    for (k, v) in FILE_KEYS.iter().zip([
        f.dt_cc, f.dt_ct, f.events, f.stations, f.loc, f.reloc, f.sta, f.res, f.src,
    ]) {
        files.set_item(k, v)?;
    }
    let p = c.config;
    let d = PyDict::new(py);
    d.set_item("files", files)?;
    d.set_item("data", choice_name(&p.data, DATA))?;
    let metres = |v: &[f64]| v.iter().map(|&x| m(x)).collect::<Vec<f64>>();
    d.set_item("model_top", metres(p.model.top()).into_pyarray(py))?;
    d.set_item("model_vp", metres(p.model.vp()).into_pyarray(py))?;
    d.set_item("model_vs", metres(p.model.vs()).into_pyarray(py))?;
    d.set_item("phases", p.phases.put(py)?)?;
    d.set_item("max_distance", m(p.max_dist))?;
    d.set_item("min_obs_cc", p.obs_cc)?;
    d.set_item("min_obs_ct", p.obs_ct)?;
    d.set_item("min_pair_station_distance", m(p.min_ds))?;
    d.set_item("max_pair_station_distance", m(p.max_ds))?;
    d.set_item("max_gap", p.max_gap)?;
    d.set_item("start", p.start.put(py)?)?;
    d.set_item("solver", p.solver.put(py)?)?;
    d.set_item("remove_airquakes", p.remove_airquakes)?;
    d.set_item(
        "iterations",
        iteration_array(&p.iterations).into_pyarray(py),
    )?;
    d.set_item("cluster", p.cluster)?;
    d.set_item("event_ids", p.event_ids.into_pyarray(py))?;
    Ok(d)
}

/// Write hypoDD.inp (version 2, the model as IMOD 1). ``files`` maps the
/// keys of :func:`parse_hypodd_inp` to file names (missing or None: not
/// given); ``data`` is 'cc', 'ct' or 'both' (IDAT); the other arguments
/// are those of :func:`relocate` (except ``lsqr_errors``, which the file
/// has no place for).
#[pyfunction]
#[pyo3(signature = (
    files, model_top, model_vp, model_vs, *, data, iterations=None, event_ids=None, **params
))]
#[allow(clippy::too_many_arguments)]
fn format_hypodd_inp(
    files: &Bound<'_, PyDict>,
    model_top: PyReadonlyArray1<'_, f64>,
    model_vp: PyReadonlyArray1<'_, f64>,
    model_vs: PyReadonlyArray1<'_, f64>,
    data: &str,
    iterations: Option<PyReadonlyArray2<'_, f64>>,
    event_ids: Option<PyReadonlyArray1<'_, i64>>,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<String> {
    let config = hypodd_config(
        data_of(data)?,
        model(&model_top, &model_vp, &model_vs)?,
        view_opt(&iterations, "iterations")?,
        view_opt(&event_ids, "event_ids")?,
        params,
        "format_hypodd_inp",
        |n| n != "lsqr_errors",
    )?;
    for (k, _) in files.iter() {
        let k: String = k
            .extract()
            .map_err(|_| value_error("files keys must be str"))?;
        if !FILE_KEYS.contains(&k.as_str()) {
            return Err(value_error(format!(
                "unknown file key {k:?}; expected one of {FILE_KEYS:?}"
            )));
        }
    }
    let name = |k: &str| -> PyResult<Option<String>> {
        match files.get_item(k)? {
            Some(v) if !v.is_none() => {
                let s: String = v
                    .extract()
                    .map_err(|_| value_error(format!("files[{k:?}] must be a str")))?;
                file_name(&format!("files[{k:?}]"), s).map(Some)
            }
            _ => Ok(None),
        }
    };
    let files = HypoddFiles {
        dt_cc: name("dt_cc")?,
        dt_ct: name("dt_ct")?,
        events: name("events")?,
        stations: name("stations")?,
        loc: name("loc")?,
        reloc: name("reloc")?,
        sta: name("sta")?,
        res: name("res")?,
        src: name("src")?,
    };
    Ok(control::format_hypodd_inp(&HypoddControl { files, config }))
}

/// The result columns of `t`, with `depth` its ``depth`` in km
/// (`km_column`); offsets and errors are m, as in the crate.
fn event_columns<'a>(t: &'a Table<'_>, depth: &'a Array1<f64>) -> PyResult<EventColumns<'a>> {
    Ok(EventColumns {
        lat: t.f64("latitude")?,
        lon: t.f64("longitude")?,
        depth: depth.view(),
        time: t.f64("time")?,
        x: t.f64("x")?,
        y: t.f64("y")?,
        z: t.f64("z")?,
        ex: t.f64("x_error")?,
        ey: t.f64("y_error")?,
        ez: t.f64("z_error")?,
        initial_x: t.f64("initial_x")?,
        initial_y: t.f64("initial_y")?,
        initial_z: t.f64("initial_z")?,
        rms_cc: t.f64("rms_cc")?,
        rms_ct: t.f64("rms_ct")?,
        status: t.i64("status")?,
        cluster: t.i64("cluster")?,
        n_cc_p: t.i64("n_cc_p")?,
        n_cc_s: t.i64("n_cc_s")?,
        n_ct_p: t.i64("n_ct_p")?,
        n_ct_s: t.i64("n_ct_s")?,
    })
}

/// Write hypoDD.reloc from ``results`` (``relocate()['events']``) and the
/// input ``events``.
#[pyfunction]
fn format_reloc(
    py: Python<'_>,
    results: &Bound<'_, PyDict>,
    events: &Bound<'_, PyDict>,
) -> PyResult<String> {
    let (r, e) = (Table::new("results", results), Table::new("events", events));
    let (depth, ekm) = (
        km_column(&r, "depth", seis_hypodd::MAX_EVENTS)?,
        EventKm::of(&e)?,
    );
    let (r, e) = (event_columns(&r, &depth)?, events_ref(&e, &ekm)?);
    py.detach(|| output::format_reloc(&r, e))
        .map_err(value_error)
}

/// Write hypoDD.loc from ``results`` (``relocate()['events']``) and the
/// input ``events``.
#[pyfunction]
fn format_loc(
    py: Python<'_>,
    results: &Bound<'_, PyDict>,
    events: &Bound<'_, PyDict>,
) -> PyResult<String> {
    let (r, e) = (Table::new("results", results), Table::new("events", events));
    let (depth, ekm) = (
        km_column(&r, "depth", seis_hypodd::MAX_EVENTS)?,
        EventKm::of(&e)?,
    );
    let (r, e) = (event_columns(&r, &depth)?, events_ref(&e, &ekm)?);
    py.detach(|| output::format_loc(&r, e)).map_err(value_error)
}

/// Write hypoDD.res from ``residuals`` (``relocate()['residuals']``), the
/// event ``ids`` and station ``codes``.
#[pyfunction]
fn format_res(
    py: Python<'_>,
    residuals: &Bound<'_, PyDict>,
    ids: PyReadonlyArray1<'_, i64>,
    codes_: &Bound<'_, PyAny>,
) -> PyResult<String> {
    let c = codes(codes_, "codes")?;
    let t = Table::new("residuals", residuals);
    let separation = km_column(&t, "separation", seis_hypodd::MAX_DIFF_TIMES)?;
    let cols = ResidualColumns {
        dt: t.f64("dt")?,
        weight_apriori: t.f64("weight_apriori")?,
        residual: t.f64("residual")?,
        weight: t.f64("weight")?,
        separation: separation.view(),
        station: t.i64("station")?,
        ev1: t.i64("event_1")?,
        ev2: t.i64("event_2")?,
        kind: t.i64("kind")?,
    };
    let ids = view(&ids, "ids")?;
    py.detach(|| output::format_res(&cols, ids, &c))
        .map_err(value_error)
}

/// Write hypoDD.sta from ``residuals`` (``relocate()['stations']``), the
/// station ``codes`` and the ``stations`` columns.
#[pyfunction]
fn format_sta(
    py: Python<'_>,
    residuals: &Bound<'_, PyDict>,
    codes_: &Bound<'_, PyAny>,
    stations: &Bound<'_, PyDict>,
) -> PyResult<String> {
    let c = codes(codes_, "codes")?;
    let t = Table::new("station_residuals", residuals);
    let cols = StationColumns {
        rms_cc: t.f64("rms_cc")?,
        rms_ct: t.f64("rms_ct")?,
        station: t.i64("station")?,
        n_cc_p: t.i64("n_cc_p")?,
        n_cc_s: t.i64("n_cc_s")?,
        n_ct_p: t.i64("n_ct_p")?,
        n_ct_s: t.i64("n_ct_s")?,
        cluster: t.i64("cluster")?,
    };
    let s = Table::new("stations", stations);
    let s = stations_ref(&s)?;
    py.detach(|| output::format_sta(&cols, &c, s))
        .map_err(value_error)
}

/// Read hypoDD.reloc or hypoDD.loc: dict of columns (time in s since
/// 1970, depth, offsets and errors in m, RMS in s; NaN when not written).
#[pyfunction]
fn parse_reloc<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let mut t = py
        .detach(|| output::parse_reloc(text))
        .map_err(value_error)?;
    to_m(&mut t.depth);
    Ok(columns!(py, t;
        id, "latitude" => lat, "longitude" => lon, depth, x, y, z, "x_error" => ex,
        "y_error" => ey, "z_error" => ez, time, "magnitude" => mag, n_cc_p, n_cc_s, n_ct_p,
        n_ct_s, rms_cc, rms_ct, cluster,
    )
    .into_dict())
}

/// Read hypoDD.res: dict of columns (residual in s, separation in m;
/// ``station`` a pyarrow large_string array, ``id_1`` and ``id_2`` event ids).
#[pyfunction]
fn parse_res<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let (mut t, [station]) = detach_serial(py, |u| {
        let mut t = output::parse_res(text)?;
        let s = u.take([&mut t.station]);
        Ok::<_, seis_hypodd::Error>((t, s))
    })
    .map_err(value_error)?;
    to_m(&mut t.separation);
    Ok(columns!(py, t;
        dt, "id_1" => id1, "id_2" => id2, kind, weight_apriori, residual, weight, separation,
        text "station" = station,
    )
    .into_dict())
}

/// Read hypoDD.sta: dict of columns (``station`` a pyarrow large_string array).
#[pyfunction]
fn parse_sta<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let (t, [station]) = detach_serial(py, |u| {
        let mut t = output::parse_sta(text)?;
        let s = u.take([&mut t.station]);
        Ok::<_, seis_hypodd::Error>((t, s))
    })
    .map_err(value_error)?;
    Ok(columns!(py, t;
        "latitude" => lat, "longitude" => lon, n_cc_p, n_cc_s, n_ct_p, n_ct_s, rms_cc,
        rms_ct, cluster, text "station" = station,
    )
    .into_dict())
}

/// The Rust defaults of the parameters: ph2dt's under ``ph2dt``, the
/// others hypoDD's, with the default iteration sets for each kind of data
/// as ``iterations_cc``, ``iterations_ct`` and ``iterations_both``.
fn defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("ph2dt", dump(py, &Ph2dtConfig::default())?)?;
    HypoddConfig::new(placeholder_model()?).dump(&d)?;
    for (name, data) in DATA {
        d.set_item(
            format!("iterations_{name}"),
            iteration_array(&default_iterations(*data)).into_pyarray(py),
        )?;
    }
    Ok(d)
}

/// Descriptions of the status codes of :func:`relocate`.
fn event_status(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    for (s, name) in [
        (EventStatus::Relocated, "relocated"),
        (
            EventStatus::NotSelected,
            "not selected (cluster or event ids)",
        ),
        (EventStatus::InvalidEvent, "invalid event values"),
        (
            EventStatus::InvalidCatalogDt,
            "invalid catalog differential time",
        ),
        (
            EventStatus::InvalidCrossDt,
            "invalid cross-correlation differential time",
        ),
        (EventStatus::Unlinked, "no usable differential times"),
        (EventStatus::Isolated, "too few links to other events"),
        (
            EventStatus::RemovedByCutoff,
            "all data removed by the cutoffs",
        ),
        (EventStatus::AirQuake, "relocated above the surface"),
        (EventStatus::ClusterFailed, "its cluster failed"),
        (EventStatus::PartnersRemoved, "no linked events left"),
    ] {
        d.set_item(s.code(), name)?;
    }
    Ok(d)
}

/// Descriptions of the per-cluster status codes of :func:`relocate`.
fn cluster_status(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    use seis_hypodd::relocate::cluster_status::{FAILED, NOT_SELECTED, RELOCATED};
    let d = PyDict::new(py);
    for (code, name) in [
        (RELOCATED, "relocated"),
        (NOT_SELECTED, "not selected (cluster)"),
        (FAILED, "failed (see its message)"),
    ] {
        d.set_item(code, name)?;
    }
    Ok(d)
}

/// Descriptions of the per-event status codes of :func:`ph2dt`.
fn ph2dt_status(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    for (s, name) in [
        (Ph2dtStatus::Linked, "linked"),
        (Ph2dtStatus::Unlinked, "no linked neighbor"),
        (Ph2dtStatus::InvalidEvent, "invalid event values"),
        (Ph2dtStatus::InvalidPick, "invalid pick"),
    ] {
        d.set_item(s.code(), name)?;
    }
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m;
        ph2dt, check_ph2dt_params, relocate, check_params, travel_times, parse_stations,
        format_stations, parse_phase, format_phase, parse_events, format_events, parse_dt_ct,
        parse_dt_cc, format_dt_ct, format_dt_cc, parse_ph2dt_inp, format_ph2dt_inp,
        parse_hypodd_inp, format_hypodd_inp, format_reloc, format_loc, format_res,
        format_sta, parse_reloc, parse_res, parse_sta,
    );
    m.add("DEFAULTS", defaults(m.py())?)?;
    // The largest inputs of a call (``seis.locate.hypodd.LIMITS``).
    let limits = PyDict::new(m.py());
    limits.set_item("max_events", seis_hypodd::MAX_EVENTS)?;
    limits.set_item("max_stations", seis_hypodd::MAX_STATIONS)?;
    limits.set_item("max_picks", seis_hypodd::MAX_PICKS)?;
    limits.set_item("max_diff_times", seis_hypodd::MAX_DIFF_TIMES)?;
    limits.set_item("max_broadcast_rays", MAX_ROWS)?;
    limits.set_item("max_svd_events", MAX_SVD_EVENTS)?;
    m.add("LIMITS", limits)?;
    m.add("EVENT_STATUS", event_status(m.py())?)?;
    m.add("PH2DT_STATUS", ph2dt_status(m.py())?)?;
    m.add("CLUSTER_STATUS", cluster_status(m.py())?)?;
    Ok(())
}
