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
//! recorded the caller's arrays, so inputs stay borrowed) and result columns in place before they move into
//! numpy (`to_metres`). Parameters are
//! keyword arguments (``**params``) that default to ``None``, which takes
//! the Rust default (``DEFAULTS``, ``PH2DT_DEFAULTS``); ``check_params`` and
//! ``check_ph2dt_params`` check them without data. Unknown parameters
//! raise ``TypeError``; invalid parameters and inconsistent tables raise
//! ``ValueError`` (naming a column as ``table['column']``); bad values of
//! single events (NaN, out-of-range coordinates) fail only those events,
//! as the status columns report.

use numpy::ndarray::{Array1, Array2, ArrayView2};
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seis_hypodd::cluster::DataTypes;
use seis_hypodd::control::{self, HypoddControl, HypoddFiles, Ph2dtControl};
use seis_hypodd::data::{
    CatalogDt, CatalogDtRef, CrossDt, CrossDtRef, Events, EventsRef, PicksRef, StationsRef,
};
use seis_hypodd::output;
use seis_hypodd::ph2dt::Ph2dtConfig;
use seis_hypodd::relocate::{
    EventStatus, HypoddConfig, IterationSet, PhaseSelection, Relocation, Solver, StartLocations,
    default_iterations,
};
use seis_hypodd::{io, velocity::LayeredModel};

use crate::common::settings::{Setting, Settings, apply, choice, choice_name, dump};
use crate::common::units::{Metres, km, km_bounded, m, to_m};
use crate::common::{
    Addresses, Columns, MAX_ROWS, Strings, Table, Text, columns, detach, detach_serial,
    detach_with, functions, settings, value_error, view, view_opt,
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
    "max_separation" => max_sep as Metres, "max_neighbors" => max_ngh, min_obs, max_obs,
    "minwght" => min_weight, "maxdist" => max_dist as Metres, "minlnk" => min_lnk,
} }

/// Error unless the limit `value` is above 0: only infinity is no limit.
fn above_zero(name: &str, value: f64) -> PyResult<()> {
    if value > 0.0 {
        return Ok(());
    }
    Err(value_error(format!(
        "{name}: must be above 0 (inf for no limit), got {value}"
    )))
}

/// Error unless the count `value` is at least 1.
fn at_least_one(name: &str, value: usize) -> PyResult<()> {
    if value > 0 {
        return Ok(());
    }
    Err(value_error(format!("{name}: must be at least 1, got 0")))
}

/// The ph2dt configuration from the keyword parameters of `function`,
/// validated.
fn ph2dt_config(params: Option<&Bound<'_, PyDict>>, function: &str) -> PyResult<Ph2dtConfig> {
    let mut c = Ph2dtConfig::default();
    apply(&mut c, params, function)?;
    for (name, value) in [("max_separation", c.max_sep), ("maxdist", c.max_dist)] {
        above_zero(name, m(value))?;
    }
    for (name, value) in [
        ("max_neighbors", c.max_ngh),
        ("min_obs", c.min_obs),
        ("max_obs", c.max_obs),
    ] {
        at_least_one(name, value)?;
    }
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

/// Catalog differential times from absolute picks (ph2dt).
///
/// ``events`` (id, time, latitude, longitude, depth in m), ``stations``
/// (latitude, longitude, elevation in m) and ``picks`` (event and station
/// rows, time: travel time in s, weight, phase) are dicts of columns.
/// Returns a dict of the columns event_1, event_2, station, travel_time_1,
/// travel_time_2, weight, phase, pick_1 and pick_2 (rows of the input
/// tables). The parameters (``**params``) are those of ``PH2DT_DEFAULTS``.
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
    let out = catalog_dt_dict(py, r.dt)?;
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

/// The names of the start locations (``start_from``).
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
        .ok_or_else(|| value_error(format!("data: must be 'cc', 'ct' or 'both', got {s:?}")))
}

/// Most iterations accepted over all sets: the iteration log grows with
/// them, and far fewer are ever useful.
const MAX_ITERATIONS: f64 = 1e5;

/// The iteration sets of a ``schedule``, an (n, 10) array (NITER WTCCP WTCCS
/// WRCC WDCC WTCTP WTCTS WRCT WDCT DAMP; the distance cutoffs WDCC and WDCT
/// in m).
fn iteration_sets(a: ArrayView2<'_, f64>) -> PyResult<Vec<IterationSet>> {
    if a.ncols() != 10 || a.nrows() == 0 {
        return Err(value_error(format!(
            "schedule: must have at least one row and 10 columns, got shape ({}, {})",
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
                "iteration set {}: n_iterations must be a whole number >= 0, got {n}",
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
            wd_cc: km(r[4]),
            wt_ctp: r[5],
            wt_cts: r[6],
            wr_ct: r[7],
            wd_ct: km(r[8]),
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
    "max_station_distance" => max_dist as Metres, min_obs, solver, "start_from" => start,
    "minds" => min_ds as Metres, "maxds" => max_ds as Metres, "maxgap" => max_gap,
    "iaq" => remove_airquakes,
} }

/// The hypoDD configuration for `data` and `model` from the keyword
/// parameters `params` (unknown names are ``TypeError`` of `function`) and
/// the iteration sets of `schedule` (by default `default_iterations`).
fn hypodd_config(
    data: DataTypes,
    model: LayeredModel,
    schedule: Option<ArrayView2<'_, f64>>,
    params: Option<&Bound<'_, PyDict>>,
    function: &str,
) -> PyResult<HypoddConfig> {
    let mut c = HypoddConfig::new(model);
    c.data = data;
    apply(&mut c, params, function)?;
    c.iterations = match schedule {
        Some(a) => iteration_sets(a)?,
        None => default_iterations(),
    };
    Ok(c)
}

/// Error where the crate, as the original, takes a limit that is not
/// positive for none.
fn check_limits(c: &HypoddConfig) -> PyResult<()> {
    for (name, value) in [
        ("max_station_distance", m(c.max_dist)),
        ("maxds", m(c.max_ds)),
        ("maxgap", c.max_gap),
    ] {
        above_zero(name, value)?;
    }
    if !(c.min_ds >= 0.0 && c.min_ds.is_finite()) {
        return Err(value_error(format!(
            "minds: must be finite and not negative, got {}",
            m(c.min_ds)
        )));
    }
    for (k, s) in c.iterations.iter().enumerate() {
        for (name, value) in [
            ("max_residual_cc", s.wr_cc),
            ("max_separation_cc", m(s.wd_cc)),
            ("max_residual_ct", s.wr_ct),
            ("max_separation_ct", m(s.wd_ct)),
        ] {
            above_zero(&format!("iteration set {}: {name}", k + 1), value)?;
        }
    }
    Ok(())
}

/// The model of :func:`defaults` (none is given).
fn placeholder_model() -> PyResult<LayeredModel> {
    LayeredModel::new(&[0.0], &[6.0], &[1.73]).map_err(value_error)
}

/// Check the parameters of :func:`relocate` (keyword arguments and the
/// ``schedule``) and its ``model``, the ``(model_top, model_vp, model_vs)``
/// arrays, without any data: ``TypeError`` for an unknown name,
/// ``ValueError`` for a bad value or an invalid combination. ``data`` is
/// ``"cc"``, ``"ct"`` or ``"both"``, the differential times that will be
/// given.
#[pyfunction]
#[pyo3(signature = (*, data, model, schedule=None, **params))]
fn check_params(
    data: &str,
    model: (
        PyReadonlyArray1<'_, f64>,
        PyReadonlyArray1<'_, f64>,
        PyReadonlyArray1<'_, f64>,
    ),
    schedule: Option<PyReadonlyArray2<'_, f64>>,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let model = self::model(&model.0, &model.1, &model.2)?;
    let schedule = view_opt(&schedule, "schedule")?;
    let c = hypodd_config(data_of(data)?, model, schedule, params, "check_params")?;
    check_limits(&c)?;
    at_least_one("min_obs", c.min_obs)?;
    c.validate().map_err(value_error)
}

fn relocation<'py>(
    py: Python<'py>,
    mut r: Relocation,
    message: Text,
) -> PyResult<Bound<'py, PyDict>> {
    // The errors are the crate's m already.
    to_m(&mut r.events.depth);
    let out = Columns::new(py);
    let events = columns!(py, r.events;
        status, cluster, "latitude" => lat, "longitude" => lon, depth, time,
        "x_error" => ex, "y_error" => ey, "z_error" => ez, "time_error" => et, n_cc_p, n_cc_s, n_ct_p, n_ct_s, rms_cc, rms_ct,
        x, y, z, initial_x, initial_y, initial_z,
    );
    out.put_value("events", events.into_dict())?;
    let clusters = columns!(py, r.clusters; number, text "message" = message);
    out.put_value("clusters", clusters.into_dict())?;
    let residuals = columns!(py, r.residuals;
        station, "event_1" => ev1, "event_2" => ev2, kind, residual, weight,
    );
    out.put_value("residuals", residuals.into_dict())?;
    let iterations = columns!(py, r.iterations; cluster, cnd);
    out.put_value("iterations", iterations.into_dict())?;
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
/// ``model_vp`` and ``model_vs`` (m/s). ``schedule`` is an (n, 10)
/// array of iteration sets (NITER WTCCP WTCCS WRCC WDCC WTCTP WTCTS WRCT
/// WDCT DAMP), by default ``SCHEDULE``. The other parameters
/// (``**params``) are those of ``DEFAULTS``. Returns a dict of tables (dicts
/// of columns): ``events`` (one row per input event; ``status`` as in
/// ``EVENT_STATUS``), ``clusters``, ``residuals`` (those of the last
/// iteration) and ``iterations``.
#[pyfunction]
#[pyo3(signature = (
    events, stations, model_top, model_vp, model_vs, *, catalog_dt=None, cross_dt=None,
    schedule=None, _debug_input_addresses=false, **params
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
    schedule: Option<PyReadonlyArray2<'py, f64>>,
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
        view_opt(&schedule, "schedule")?,
        params,
        "relocate",
    )?;
    check_limits(&config)?;
    at_least_one("min_obs", config.min_obs)?;
    config.validate().map_err(value_error)?;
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
    let (r, message) = detach_with(py, |u| {
        let mut r = seis_hypodd::relocate(ev, st, ctv, ccv, &config)?;
        let [message] = u.take([&mut r.clusters.message]);
        Ok::<_, seis_hypodd::Error>((r, message))
    })?
    .map_err(value_error)?;
    let out = relocation(py, r, message)?;
    a.attach(&out)?;
    Ok(out)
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
            "{name}: must have at least two characters and no white space, got {s:?}"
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
    let mut config = ph2dt_config(params, "format_ph2dt_inp")?;
    // As `ph2dt` counts; the original makes other pairs with less (PORTING.md,
    // *Strong neighbours*).
    if params.is_none_or(|p| !p.contains("minlnk").unwrap_or(false)) {
        config.min_lnk = config.min_obs;
    }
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
/// their names in :func:`relocate` (``schedule`` an (n, 10) array), with
/// ``phases``, ``cluster`` and ``event_ids``, which only the file has.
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
    p.dump(&d)?;
    d.set_item("schedule", iteration_array(&p.iterations).into_pyarray(py))?;
    d.set_item("phases", p.phases.put(py)?)?;
    d.set_item("cluster", p.cluster)?;
    d.set_item("event_ids", p.event_ids.into_pyarray(py))?;
    Ok(d)
}

/// Write hypoDD.inp (version 2, the model as IMOD 1). ``files`` maps the
/// keys of :func:`parse_hypodd_inp` to file names (missing or None: not
/// given); ``data`` is 'cc', 'ct' or 'both' (IDAT); ``phases`` 'P', 'S' or
/// 'PS' (IPHA), ``cluster`` one cluster (CID; 0 for all) and ``event_ids``
/// the events (ID; none for all); the other arguments are those of
/// :func:`relocate`.
#[pyfunction]
#[pyo3(signature = (
    files, model_top, model_vp, model_vs, *, data, phases=None, cluster=0, event_ids=None,
    schedule=None, **params
))]
#[allow(clippy::too_many_arguments)]
fn format_hypodd_inp(
    files: &Bound<'_, PyDict>,
    model_top: PyReadonlyArray1<'_, f64>,
    model_vp: PyReadonlyArray1<'_, f64>,
    model_vs: PyReadonlyArray1<'_, f64>,
    data: &str,
    phases: Option<Bound<'_, PyAny>>,
    cluster: usize,
    event_ids: Option<PyReadonlyArray1<'_, i64>>,
    schedule: Option<PyReadonlyArray2<'_, f64>>,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<String> {
    let mut config = hypodd_config(
        data_of(data)?,
        model(&model_top, &model_vp, &model_vs)?,
        view_opt(&schedule, "schedule")?,
        params,
        "format_hypodd_inp",
    )?;
    if let Some(name) = phases {
        config.phases = PhaseSelection::get(&name, "phases")?;
    }
    config.cluster = cluster;
    if let Some(ids) = view_opt(&event_ids, "event_ids")? {
        config.event_ids = ids.to_vec();
    }
    // (not of min_obs: a file may have 0)
    check_limits(&config)?;
    config.validate().map_err(value_error)?;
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

/// The Rust defaults of the parameters of :func:`relocate`.
fn defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    dump(py, &HypoddConfig::new(placeholder_model()?))
}

/// Descriptions of the status codes of :func:`relocate`.
fn event_status(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    for (s, name) in [
        (EventStatus::Relocated, "relocated"),
        (EventStatus::InvalidEvent, "invalid event values"),
        (
            EventStatus::Unlinked,
            "no time of this event was left after the selection",
        ),
        (
            EventStatus::Isolated,
            "no pair with min_obs differential times",
        ),
        (
            EventStatus::RemovedByCutoff,
            "fewer than 4 differential times remain",
        ),
        (EventStatus::AirQuake, "relocated above the surface"),
        (EventStatus::ClusterFailed, "its cluster failed"),
        (EventStatus::PartnersRemoved, "no linked events left"),
        (
            EventStatus::Lost,
            "moved beyond the range of the local projection",
        ),
    ] {
        d.set_item(s.code(), name)?;
    }
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m;
        ph2dt, check_ph2dt_params, relocate, check_params, parse_stations,
        format_stations, parse_phase, format_phase, parse_events, format_events, parse_dt_ct,
        parse_dt_cc, format_dt_ct, format_dt_cc, parse_ph2dt_inp, format_ph2dt_inp,
        parse_hypodd_inp, format_hypodd_inp, parse_reloc, parse_res, parse_sta,
    );
    m.add("DEFAULTS", defaults(m.py())?)?;
    m.add("PH2DT_DEFAULTS", dump(m.py(), &Ph2dtConfig::default())?)?;
    m.add(
        "SCHEDULE",
        iteration_array(&default_iterations()).into_pyarray(m.py()),
    )?;
    m.add("EVENT_STATUS", event_status(m.py())?)?;
    Ok(())
}
