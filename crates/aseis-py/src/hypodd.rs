//! Bindings of the HypoDD rewrite (``aseis._aseis.hypodd``).
//!
//! Tables are dicts of one-dimensional numpy columns: float64 values and
//! int64 row indices, ids and codes. They are borrowed without copying
//! (any strides, but aligned and with strides of whole items). Results are
//! dicts of columns moved into numpy without copying; text (station codes,
//! cluster messages) comes as pyarrow ``large_string`` arrays, as in every
//! aseis binding (``common::Columns::put_str``). Station ``codes`` are
//! taken as such arrays (e.g. the ``code`` column of ``parse_stations``),
//! pandas ``str`` Series or sequences of ``str``. Rows refer to each
//! other by index (a pick's ``event`` is a row of the event table). Phase
//! codes are 0 (P) and 1 (S). Depths are km (positive down, from the
//! model's datum), elevations m, times s, distances km. Parameters default
//! to ``None``, which takes the Rust default (``DEFAULTS``). Invalid
//! parameters and inconsistent tables raise ``ValueError``; bad values of
//! single events (NaN, out-of-range coordinates) fail only those events,
//! as the status columns report.

use aseis_hypodd::cluster::DataTypes;
use aseis_hypodd::control::{self, HypoddControl, HypoddFiles, Ph2dtControl};
use aseis_hypodd::data::{
    CatalogDt, CatalogDtRef, CrossDt, CrossDtRef, Events, EventsRef, PicksRef, StationsRef,
};
use aseis_hypodd::output::{self, EventColumns, ResidualColumns, StationColumns};
use aseis_hypodd::ph2dt::{Ph2dtConfig, Ph2dtResult, Ph2dtStatus};
use aseis_hypodd::relocate::{
    EventStatus, HypoddConfig, IterationSet, MAX_SVD_EVENTS, PhaseSelection, Relocation, Solver,
    StartLocations, default_iterations,
};
use aseis_hypodd::{Phase, io, velocity::LayeredModel};
use numpy::ndarray::{Array2, ArrayView1, ArrayView2};
use numpy::{Element, IntoPyArray, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use crate::common::{
    Addresses, Columns, MAX_ROWS, Strings, count, detach, rows_checked, value_error, view, view_opt,
};

/// Borrowed columns of a table passed as a dict: the float64 columns
/// `f_names` and the int64 columns `i_names`, in that order. Names
/// starting with `?` are optional.
struct InputTable<'py> {
    table: &'static str,
    f_names: &'static [&'static str],
    i_names: &'static [&'static str],
    f: Vec<Option<PyReadonlyArray1<'py, f64>>>,
    i: Vec<Option<PyReadonlyArray1<'py, i64>>>,
}

fn column<'py, T: Element>(
    table: &str,
    dict: &Bound<'py, PyDict>,
    name: &str,
    dtype: &str,
) -> PyResult<Option<PyReadonlyArray1<'py, T>>> {
    let (key, optional) = match name.strip_prefix('?') {
        Some(k) => (k, true),
        None => (name, false),
    };
    match dict.get_item(key)? {
        Some(v) if !v.is_none() => v.extract().map(Some).map_err(|_| {
            PyValueError::new_err(format!(
                "{table}['{key}'] must be a one-dimensional {dtype} array"
            ))
        }),
        _ if optional => Ok(None),
        _ => Err(PyValueError::new_err(format!(
            "{table} needs the column '{key}'"
        ))),
    }
}

impl<'py> InputTable<'py> {
    fn new(
        table: &'static str,
        dict: &Bound<'py, PyDict>,
        f_names: &'static [&'static str],
        i_names: &'static [&'static str],
    ) -> PyResult<Self> {
        Ok(Self {
            table,
            f_names,
            i_names,
            f: f_names
                .iter()
                .map(|n| column(table, dict, n, "float64"))
                .collect::<PyResult<_>>()?,
            i: i_names
                .iter()
                .map(|n| column(table, dict, n, "int64"))
                .collect::<PyResult<_>>()?,
        })
    }

    fn name(&self, n: &str) -> String {
        format!("{}['{}']", self.table, n.trim_start_matches('?'))
    }

    /// An optional float column.
    fn fo(&self, k: usize) -> PyResult<Option<ArrayView1<'_, f64>>> {
        view_opt(&self.f[k], &self.name(self.f_names[k]))
    }

    /// A required float column ([`InputTable::new`] checked that it is there).
    fn f(&self, k: usize) -> PyResult<ArrayView1<'_, f64>> {
        let a = self.f[k].as_ref().expect("required column");
        view(a, &self.name(self.f_names[k]))
    }

    /// An int column (int columns are all required).
    fn i(&self, k: usize) -> PyResult<ArrayView1<'_, i64>> {
        let a = self.i[k].as_ref().expect("required column");
        view(a, &self.name(self.i_names[k]))
    }

    /// Record the data address of each column given, as
    /// ``table['column']`` (for the zero-copy tests).
    fn record(&self, a: &mut Addresses) -> PyResult<()> {
        for (n, c) in self.f_names.iter().zip(&self.f) {
            a.view_opt(c, &self.name(n))?;
        }
        for (n, c) in self.i_names.iter().zip(&self.i) {
            a.view_opt(c, &self.name(n))?;
        }
        Ok(())
    }
}

const EVENT_F: &[&str] = &[
    "time",
    "latitude",
    "longitude",
    "depth",
    "?magnitude",
    "?horizontal_error",
    "?depth_error",
    "?rms",
];
const EVENT_I: &[&str] = &["id"];

fn events_cols<'py>(d: &Bound<'py, PyDict>) -> PyResult<InputTable<'py>> {
    InputTable::new("events", d, EVENT_F, EVENT_I)
}

fn events_ref<'a>(c: &'a InputTable<'_>) -> PyResult<EventsRef<'a>> {
    Ok(EventsRef {
        id: c.i(0)?,
        time: c.f(0)?,
        lat: c.f(1)?,
        lon: c.f(2)?,
        depth: c.f(3)?,
        mag: c.fo(4)?,
        eh: c.fo(5)?,
        ez: c.fo(6)?,
        rms: c.fo(7)?,
    })
}

const STATION_F: &[&str] = &["latitude", "longitude", "elevation"];

fn stations_cols<'py>(d: &Bound<'py, PyDict>) -> PyResult<InputTable<'py>> {
    InputTable::new("stations", d, STATION_F, &[])
}

fn stations_ref<'a>(c: &'a InputTable<'_>) -> PyResult<StationsRef<'a>> {
    Ok(StationsRef {
        lat: c.f(0)?,
        lon: c.f(1)?,
        elev: c.f(2)?,
    })
}

const PICK_F: &[&str] = &["time", "weight"];
const PICK_I: &[&str] = &["event", "station", "phase"];

fn picks_ref<'a>(c: &'a InputTable<'_>) -> PyResult<PicksRef<'a>> {
    Ok(PicksRef {
        event: c.i(0)?,
        station: c.i(1)?,
        phase: c.i(2)?,
        time: c.f(0)?,
        weight: c.f(1)?,
    })
}

const CT_F: &[&str] = &["travel_time_1", "travel_time_2", "weight"];
const CT_I: &[&str] = &["event_1", "event_2", "station", "phase"];

fn catalog_dt_ref<'a>(c: &'a InputTable<'_>) -> PyResult<CatalogDtRef<'a>> {
    Ok(CatalogDtRef {
        ev1: c.i(0)?,
        ev2: c.i(1)?,
        station: c.i(2)?,
        phase: c.i(3)?,
        tt1: c.f(0)?,
        tt2: c.f(1)?,
        weight: c.f(2)?,
    })
}

const CC_F: &[&str] = &["dt", "weight", "?origin_time_correction"];
const CC_I: &[&str] = &["event_1", "event_2", "station", "phase"];

fn cross_dt_ref<'a>(c: &'a InputTable<'_>) -> PyResult<CrossDtRef<'a>> {
    Ok(CrossDtRef {
        ev1: c.i(0)?,
        ev2: c.i(1)?,
        station: c.i(2)?,
        phase: c.i(3)?,
        dt: c.f(0)?,
        weight: c.f(1)?,
        otc: c.fo(2)?,
    })
}

/// Move fields (Vec) of a struct into numpy arrays of a new dict, under
/// the given names (``Columns``: no copy).
macro_rules! columns {
    ($py:expr, $src:expr; $($name:literal => $f:ident),* $(,)?) => {{
        let c = Columns::new($py);
        $(c.put($name, $src.$f)?;)*
        c
    }};
}

/// Put plain fields of a struct into a new dict.
macro_rules! scalars {
    ($py:expr, $src:expr; $($f:ident),* $(,)?) => {{
        let d = PyDict::new($py);
        $(d.set_item(stringify!($f), $src.$f)?;)*
        d
    }};
}

fn catalog_dt_dict<'py>(py: Python<'py>, dt: CatalogDt) -> PyResult<Bound<'py, PyDict>> {
    Ok(columns!(py, dt;
        "event_1" => ev1, "event_2" => ev2, "station" => station,
        "travel_time_1" => tt1, "travel_time_2" => tt2, "weight" => weight,
        "phase" => phase, "pick_1" => pick1, "pick_2" => pick2,
    )
    .into_dict())
}

fn cross_dt_dict<'py>(py: Python<'py>, dt: CrossDt) -> PyResult<Bound<'py, PyDict>> {
    Ok(columns!(py, dt;
        "event_1" => ev1, "event_2" => ev2, "station" => station, "dt" => dt,
        "weight" => weight, "phase" => phase, "origin_time_correction" => otc,
    )
    .into_dict())
}

fn events_dict<'py>(py: Python<'py>, e: Events) -> PyResult<Bound<'py, PyDict>> {
    Ok(columns!(py, e;
        "id" => id, "time" => time, "latitude" => lat, "longitude" => lon,
        "depth" => depth, "magnitude" => mag, "horizontal_error" => eh,
        "depth_error" => ez, "rms" => rms,
    )
    .into_dict())
}

#[allow(clippy::too_many_arguments)]
fn ph2dt_config(
    min_weight: Option<f64>,
    max_distance: Option<f64>,
    max_separation: Option<f64>,
    max_neighbors: Option<i64>,
    min_links: Option<i64>,
    min_observations: Option<i64>,
    max_observations: Option<i64>,
) -> PyResult<Ph2dtConfig> {
    let d = Ph2dtConfig::default();
    let n = |name, v: Option<i64>, default| v.map_or(Ok(default), |v| count(name, v));
    let c = Ph2dtConfig {
        min_weight: min_weight.unwrap_or(d.min_weight),
        max_dist: max_distance.unwrap_or(d.max_dist),
        max_sep: max_separation.unwrap_or(d.max_sep),
        max_ngh: n("max_neighbors", max_neighbors, d.max_ngh)?,
        min_lnk: n("min_links", min_links, d.min_lnk)?,
        min_obs: n("min_observations", min_observations, d.min_obs)?,
        max_obs: n("max_observations", max_observations, d.max_obs)?,
    };
    c.validate().map_err(value_error)?;
    Ok(c)
}

fn ph2dt_result<'py>(py: Python<'py>, r: Ph2dtResult) -> PyResult<Bound<'py, PyDict>> {
    let out = Columns::new(py);
    out.put("status", r.status)?
        .put("invalid_row", r.invalid_row)?;
    let out = out.into_dict();
    out.set_item("dt", catalog_dt_dict(py, r.dt)?)?;
    let o = r.outliers;
    out.set_item(
        "outliers",
        columns!(py, o;
            "event_1" => ev1, "event_2" => ev2, "station" => station, "phase" => phase,
            "separation" => separation, "travel_time_1" => tt1, "travel_time_2" => tt2,
            "pick_1" => pick1, "pick_2" => pick2,
        )
        .into_dict(),
    )?;
    let s = r.stats;
    out.set_item(
        "stats",
        scalars!(py, s;
            low_weight_picks, duplicate_picks, bad_station_picks, failed_events,
            p_pairs_total, s_pairs_total, outliers, far_observations, p_selected,
            s_selected, weakly_linked_events, linked_pairs, avg_links_per_pair,
            avg_offset, avg_offset_strong, max_offset_strong,
        ),
    )?;
    Ok(out)
}

/// Catalog differential times from absolute picks (ph2dt).
///
/// ``events`` (id, time, latitude, longitude, depth in km), ``stations``
/// (latitude, longitude, elevation in m) and ``picks`` (event and station
/// rows, time: travel time in s, weight, phase) are dicts of columns.
/// Returns a dict with ``dt`` (event_1, event_2, station, travel_time_1,
/// travel_time_2, weight, phase, pick_1, pick_2: rows of the input
/// tables), ``outliers`` (the same without the weight, plus the
/// separation in km), ``status`` (per event; see ``PH2DT_STATUS``),
/// ``invalid_row`` (the invalid pick of an event with status 3, else -1)
/// and ``stats``.
#[pyfunction]
#[pyo3(signature = (
    events, stations, picks, *, min_weight=None, max_distance=None, max_separation=None,
    max_neighbors=None, min_links=None, min_observations=None, max_observations=None,
    _debug_input_addresses=false
))]
#[allow(clippy::too_many_arguments)]
fn ph2dt<'py>(
    py: Python<'py>,
    events: &Bound<'py, PyDict>,
    stations: &Bound<'py, PyDict>,
    picks: &Bound<'py, PyDict>,
    min_weight: Option<f64>,
    max_distance: Option<f64>,
    max_separation: Option<f64>,
    max_neighbors: Option<i64>,
    min_links: Option<i64>,
    min_observations: Option<i64>,
    max_observations: Option<i64>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let config = ph2dt_config(
        min_weight,
        max_distance,
        max_separation,
        max_neighbors,
        min_links,
        min_observations,
        max_observations,
    )?;
    let e = events_cols(events)?;
    let s = stations_cols(stations)?;
    let p = InputTable::new("picks", picks, PICK_F, PICK_I)?;
    let (ev, st, pk) = (events_ref(&e)?, stations_ref(&s)?, picks_ref(&p)?);
    let mut a = Addresses::new(_debug_input_addresses);
    for t in [&e, &s, &p] {
        t.record(&mut a)?;
    }
    let r = detach(py, || aseis_hypodd::ph2dt(ev, st, pk, &config))?.map_err(value_error)?;
    let out = ph2dt_result(py, r)?;
    a.attach(&out)?;
    Ok(out)
}

fn model(
    top: &PyReadonlyArray1<'_, f64>,
    vp: &PyReadonlyArray1<'_, f64>,
    vs: &PyReadonlyArray1<'_, f64>,
) -> PyResult<LayeredModel> {
    let (t, p, s) = (
        view(top, "model_top")?,
        view(vp, "model_vp")?,
        view(vs, "model_vs")?,
    );
    LayeredModel::from_velocities(t, p, s).map_err(value_error)
}

fn phases_of(s: &str) -> PyResult<PhaseSelection> {
    match s {
        "P" => Ok(PhaseSelection::P),
        "S" => Ok(PhaseSelection::S),
        "PS" => Ok(PhaseSelection::Both),
        _ => Err(PyValueError::new_err(format!(
            "phases must be 'P', 'S' or 'PS', got {s:?}"
        ))),
    }
}

fn phases_name(p: PhaseSelection) -> &'static str {
    match p {
        PhaseSelection::P => "P",
        PhaseSelection::S => "S",
        PhaseSelection::Both => "PS",
    }
}

fn data_of(s: &str) -> PyResult<DataTypes> {
    match s {
        "cc" => Ok(DataTypes::Cross),
        "ct" => Ok(DataTypes::Catalog),
        "both" => Ok(DataTypes::Both),
        _ => Err(PyValueError::new_err(format!(
            "data must be 'cc', 'ct' or 'both', got {s:?}"
        ))),
    }
}

fn data_name(d: DataTypes) -> &'static str {
    match d {
        DataTypes::Cross => "cc",
        DataTypes::Catalog => "ct",
        DataTypes::Both => "both",
    }
}

fn start_name(s: StartLocations) -> &'static str {
    match s {
        StartLocations::Catalog => "catalog",
        StartLocations::Centroid => "centroid",
    }
}

fn solver_name(s: Solver) -> &'static str {
    match s {
        Solver::Svd => "svd",
        Solver::Lsqr => "lsqr",
    }
}

/// Most iterations accepted over all sets: the iteration log grows with
/// them, and far fewer are ever useful.
const MAX_ITERATIONS: f64 = 1e5;

/// Iteration sets of an (n, 10) array (NITER WTCCP WTCCS WRCC WDCC WTCTP
/// WTCTS WRCT WDCT DAMP).
fn iteration_sets(a: ArrayView2<'_, f64>) -> PyResult<Vec<IterationSet>> {
    if a.ncols() != 10 || a.nrows() == 0 {
        return Err(PyValueError::new_err(format!(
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
            return Err(PyValueError::new_err(format!(
                "iteration set {}: NITER must be a whole number >= 0, got {n}",
                k + 1
            )));
        }
        total += n;
        if total > MAX_ITERATIONS {
            return Err(PyValueError::new_err(format!(
                "the iteration counts must add up to at most {MAX_ITERATIONS}"
            )));
        }
        sets.push(IterationSet {
            niter: n as usize,
            wt_ccp: r[1],
            wt_ccs: r[2],
            wr_cc: r[3],
            wd_cc: r[4],
            wt_ctp: r[5],
            wt_cts: r[6],
            wr_ct: r[7],
            wd_ct: r[8],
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
            s.wd_cc,
            s.wt_ctp,
            s.wt_cts,
            s.wr_ct,
            s.wd_ct,
            s.damp,
        ];
        for (j, x) in v.into_iter().enumerate() {
            a[[k, j]] = x;
        }
    }
    a
}

/// Optional hypoDD parameters, as passed from Python.
struct HypoddArgs<'a> {
    data: DataTypes,
    model: LayeredModel,
    phases: Option<&'a str>,
    max_distance: Option<f64>,
    min_obs_cc: Option<i64>,
    min_obs_ct: Option<i64>,
    min_pair_station_distance: Option<f64>,
    max_pair_station_distance: Option<f64>,
    max_gap: Option<f64>,
    start: Option<&'a str>,
    solver: Option<&'a str>,
    remove_airquakes: Option<bool>,
    iterations: Option<ArrayView2<'a, f64>>,
    cluster: Option<i64>,
    event_ids: Option<ArrayView1<'a, i64>>,
    lsqr_errors: Option<bool>,
}

impl HypoddArgs<'_> {
    fn config(self) -> PyResult<HypoddConfig> {
        let d = HypoddConfig::new(self.model.clone());
        let n = |name, v: Option<i64>, default| v.map_or(Ok(default), |v| count(name, v));
        let c = HypoddConfig {
            data: self.data,
            phases: self.phases.map_or(Ok(d.phases), phases_of)?,
            max_dist: self.max_distance.unwrap_or(d.max_dist),
            obs_cc: n("min_obs_cc", self.min_obs_cc, d.obs_cc)?,
            obs_ct: n("min_obs_ct", self.min_obs_ct, d.obs_ct)?,
            min_ds: self.min_pair_station_distance.unwrap_or(d.min_ds),
            max_ds: self.max_pair_station_distance.unwrap_or(d.max_ds),
            max_gap: self.max_gap.unwrap_or(d.max_gap),
            start: match self.start {
                None => d.start,
                Some("catalog") => StartLocations::Catalog,
                Some("centroid") => StartLocations::Centroid,
                Some(s) => {
                    return Err(PyValueError::new_err(format!(
                        "start must be 'catalog' or 'centroid', got {s:?}"
                    )));
                }
            },
            solver: match self.solver {
                None => d.solver,
                Some("svd") => Solver::Svd,
                Some("lsqr") => Solver::Lsqr,
                Some(s) => {
                    return Err(PyValueError::new_err(format!(
                        "solver must be 'svd' or 'lsqr', got {s:?}"
                    )));
                }
            },
            remove_airquakes: self.remove_airquakes.unwrap_or(d.remove_airquakes),
            iterations: match self.iterations {
                Some(a) => iteration_sets(a)?,
                None => default_iterations(self.data),
            },
            model: self.model,
            cluster: n("cluster", self.cluster, d.cluster)?,
            event_ids: match self.event_ids {
                Some(a) if a.len() > aseis_hypodd::MAX_EVENTS => {
                    return Err(PyValueError::new_err(format!(
                        "event_ids has {} entries, more than the limit of {}",
                        a.len(),
                        aseis_hypodd::MAX_EVENTS
                    )));
                }
                Some(a) => a.to_vec(),
                None => Vec::new(),
            },
            lsqr_errors: self.lsqr_errors.unwrap_or(d.lsqr_errors),
        };
        c.validate().map_err(value_error)?;
        Ok(c)
    }
}

fn relocation<'py>(py: Python<'py>, r: Relocation) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let e = r.events;
    out.set_item(
        "events",
        columns!(py, e;
            "status" => status, "invalid_row" => invalid_row, "cluster" => cluster,
            "latitude" => lat, "longitude" => lon, "depth" => depth, "time" => time,
            "x" => x, "y" => y, "z" => z, "initial_x" => initial_x,
            "initial_y" => initial_y, "initial_z" => initial_z, "x_error" => ex,
            "y_error" => ey, "z_error" => ez, "time_error" => et, "n_cc_p" => n_cc_p,
            "n_cc_s" => n_cc_s, "n_ct_p" => n_ct_p, "n_ct_s" => n_ct_s,
            "rms_cc" => rms_cc, "rms_ct" => rms_ct,
        )
        .into_dict(),
    )?;
    let c = r.clusters;
    let clusters = columns!(py, c;
        "number" => number, "n_events" => n_events, "status" => status,
        "latitude" => lat, "longitude" => lon, "depth" => depth,
    );
    clusters.put_str("message", &c.message)?;
    out.set_item("clusters", clusters.into_dict())?;
    let s = r.stations;
    out.set_item(
        "stations",
        columns!(py, s;
            "station" => station, "n_cc_p" => n_cc_p, "n_cc_s" => n_cc_s,
            "n_ct_p" => n_ct_p, "n_ct_s" => n_ct_s, "rms_cc" => rms_cc,
            "rms_ct" => rms_ct, "cluster" => cluster,
        )
        .into_dict(),
    )?;
    let d = r.residuals;
    out.set_item(
        "residuals",
        columns!(py, d;
            "station" => station, "event_1" => ev1, "event_2" => ev2, "kind" => kind,
            "input_row" => input_row, "dt" => dt, "weight_apriori" => weight_apriori,
            "residual" => residual, "weight" => weight, "separation" => separation,
            "cluster" => cluster,
        )
        .into_dict(),
    )?;
    let i = r.iterations;
    out.set_item(
        "iterations",
        columns!(py, i;
            "cluster" => cluster, "iteration" => iteration, "successful" => successful,
            "events_pct" => events_pct, "ct_pct" => ct_pct, "cc_pct" => cc_pct,
            "rms_ct" => rms_ct, "rms_ct_change" => rms_ct_change, "rms_cc" => rms_cc,
            "rms_cc_change" => rms_cc_change, "rms_station" => rms_station,
            "rms_station_row" => rms_station_row, "dx" => dx, "dy" => dy, "dz" => dz,
            "dt" => dt, "os" => os, "airquakes" => airquakes, "cnd" => cnd,
            "mean_x_error" => mean_ex, "mean_y_error" => mean_ey,
            "mean_z_error" => mean_ez, "mean_time_error" => mean_et,
        )
        .into_dict(),
    )?;
    let s = r.selection;
    out.set_item(
        "selection",
        scalars!(py, s;
            stations_used, cc_read, ct_read, cc_kept, ct_kept, cc_unknown_otc,
            bad_station, pair_station_distance, gap,
        ),
    )?;
    Ok(out)
}

/// Double-difference relocation (hypoDD).
///
/// ``events`` (id, time, latitude, longitude, depth in km; optional
/// magnitude, horizontal_error, depth_error, rms) and ``stations``
/// (latitude, longitude, elevation in m) are dicts of columns;
/// ``catalog_dt`` (event_1, event_2, station, travel_time_1,
/// travel_time_2, weight, phase) and ``cross_dt`` (event_1, event_2,
/// station, dt, weight, phase, optional origin_time_correction with NaN
/// for unknown) hold the differential times (give at least one). The
/// layered model has layer tops ``model_top`` (km) and velocities
/// ``model_vp`` and ``model_vs`` (km/s). ``iterations`` is an (n, 10)
/// array of sets (NITER WTCCP WTCCS WRCC WDCC WTCTP WTCTS WRCT WDCT DAMP);
/// by default the ``iterations_<data>`` of ``DEFAULTS`` for the data
/// given. Returns a dict of tables (dicts of columns): ``events`` (one row
/// per input event; see ``EVENT_STATUS``), ``clusters``, ``stations``,
/// ``residuals``, ``iterations``, and the ``selection`` counts.
#[pyfunction]
#[pyo3(signature = (
    events, stations, model_top, model_vp, model_vs, *, catalog_dt=None, cross_dt=None,
    phases=None, max_distance=None, min_obs_cc=None, min_obs_ct=None,
    min_pair_station_distance=None, max_pair_station_distance=None, max_gap=None,
    start=None, solver=None, remove_airquakes=None, iterations=None, cluster=None,
    event_ids=None, lsqr_errors=None, _debug_input_addresses=false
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
    phases: Option<&str>,
    max_distance: Option<f64>,
    min_obs_cc: Option<i64>,
    min_obs_ct: Option<i64>,
    min_pair_station_distance: Option<f64>,
    max_pair_station_distance: Option<f64>,
    max_gap: Option<f64>,
    start: Option<&str>,
    solver: Option<&str>,
    remove_airquakes: Option<bool>,
    iterations: Option<PyReadonlyArray2<'py, f64>>,
    cluster: Option<i64>,
    event_ids: Option<PyReadonlyArray1<'py, i64>>,
    lsqr_errors: Option<bool>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let data = match (&catalog_dt, &cross_dt) {
        (Some(_), Some(_)) => DataTypes::Both,
        (Some(_), None) => DataTypes::Catalog,
        (None, Some(_)) => DataTypes::Cross,
        (None, None) => {
            return Err(PyValueError::new_err("give catalog_dt, cross_dt or both"));
        }
    };
    let config = HypoddArgs {
        data,
        model: model(&model_top, &model_vp, &model_vs)?,
        phases,
        max_distance,
        min_obs_cc,
        min_obs_ct,
        min_pair_station_distance,
        max_pair_station_distance,
        max_gap,
        start,
        solver,
        remove_airquakes,
        iterations: iterations
            .as_ref()
            .map(|a| view(a, "iterations"))
            .transpose()?,
        cluster,
        event_ids: view_opt(&event_ids, "event_ids")?,
        lsqr_errors,
    }
    .config()?;
    let e = events_cols(events)?;
    let s = stations_cols(stations)?;
    let ct = catalog_dt
        .as_ref()
        .map(|d| InputTable::new("catalog_dt", d, CT_F, CT_I))
        .transpose()?;
    let cc = cross_dt
        .as_ref()
        .map(|d| InputTable::new("cross_dt", d, CC_F, CC_I))
        .transpose()?;
    let (ev, st) = (events_ref(&e)?, stations_ref(&s)?);
    let ctv = ct.as_ref().map(catalog_dt_ref).transpose()?;
    let ccv = cc.as_ref().map(cross_dt_ref).transpose()?;
    let mut a = Addresses::new(_debug_input_addresses);
    for t in [Some(&e), Some(&s), ct.as_ref(), cc.as_ref()]
        .into_iter()
        .flatten()
    {
        t.record(&mut a)?;
    }
    let r =
        detach(py, || aseis_hypodd::relocate(ev, st, ctv, ccv, &config))?.map_err(value_error)?;
    let out = relocation(py, r)?;
    a.attach(&out)?;
    Ok(out)
}

/// First-arrival rays of ``phase`` (0 P, 1 S) through the layered model
/// (layer tops ``model_top`` in km, ``model_vp`` and ``model_vs`` in km/s)
/// from sources to receivers given by east and north offsets (km) and
/// depths (km, positive down from the model's datum; a receiver at
/// elevation e m is at depth -e/1000). Returns a dict of ``time`` (s),
/// ``dtdx``, ``dtdy``, ``dtdz`` (derivatives of the time with respect to
/// the source position, s/km), ``takeoff`` (degrees from the downward
/// vertical), ``azimuth`` (degrees clockwise from north, from the source
/// to the receiver) and ``refracted`` (a head wave). Unlike ``relocate``,
/// sources are not moved off layer tops or below the surface.
#[pyfunction]
#[pyo3(signature = (
    model_top, model_vp, model_vs, phase, source_x, source_y, source_z,
    receiver_x, receiver_y, receiver_z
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
    source_z: PyReadonlyArray1<'py, f64>,
    receiver_x: PyReadonlyArray1<'py, f64>,
    receiver_y: PyReadonlyArray1<'py, f64>,
    receiver_z: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let m = model(&model_top, &model_vp, &model_vs)?;
    let ph = view(&phase, "phase")?;
    let c = [
        view(&source_x, "source_x")?,
        view(&source_y, "source_y")?,
        view(&source_z, "source_z")?,
        view(&receiver_x, "receiver_x")?,
        view(&receiver_y, "receiver_y")?,
        view(&receiver_z, "receiver_z")?,
    ];
    // Limited only when every input is broadcast (no memory behind its
    // rows): stored inputs already bound the outputs.
    let n = rows_checked(
        &[
            ("phase", &ph),
            ("source_x", &c[0]),
            ("source_y", &c[1]),
            ("source_z", &c[2]),
            ("receiver_x", &c[3]),
            ("receiver_y", &c[4]),
            ("receiver_z", &c[5]),
        ],
        MAX_ROWS,
    )?;
    let phases = ph
        .iter()
        .enumerate()
        .map(|(k, &p)| {
            Phase::from_code(p).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "phase codes must be 0 (P) or 1 (S); row {k} is {p}"
                ))
            })
        })
        .collect::<PyResult<Vec<Phase>>>()?;
    if let Some(k) = (0..n).find(|&k| c.iter().any(|a| !a[k].is_finite())) {
        return Err(PyValueError::new_err(format!(
            "coordinates must be finite; row {k} is not"
        )));
    }
    let rays: Vec<_> = detach(py, || {
        (0..n)
            .into_par_iter()
            .map(|k| {
                m.ray(
                    phases[k],
                    [c[0][k], c[1][k], c[2][k]],
                    [c[3][k], c[4][k], c[5][k]],
                )
            })
            .collect()
    })?;
    let out = Columns::new(py);
    macro_rules! field {
        ($($f:ident),*) => {
            $(out.put(stringify!($f), rays.iter().map(|r| r.$f).collect::<Vec<_>>())?;)*
        };
    }
    field!(time, dtdx, dtdy, dtdz, takeoff, azimuth, refracted);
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
    let s = py
        .detach(|| io::parse_stations(text))
        .map_err(value_error)?;
    let out = Columns::new(py);
    out.put("latitude", s.lat)?
        .put("longitude", s.lon)?
        .put("elevation", s.elev)?
        .put_str("code", &s.code)?;
    Ok(out.into_dict())
}

/// Write station.dat from the station ``codes`` and ``stations`` columns.
#[pyfunction]
fn format_stations(
    py: Python<'_>,
    codes_: &Bound<'_, PyAny>,
    stations: &Bound<'_, PyDict>,
) -> PyResult<String> {
    let c = codes(codes_, "codes")?;
    let s = stations_cols(stations)?;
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
    let out = PyDict::new(py);
    out.set_item("events", events_dict(py, p.events)?)?;
    let pk = p.picks;
    out.set_item(
        "picks",
        columns!(py, pk;
            "event" => event, "station" => station, "time" => time, "weight" => weight,
            "phase" => phase,
        )
        .into_dict(),
    )?;
    out.set_item("unknown_station_picks", p.unknown_station_picks)?;
    Ok(out)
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
    let e = events_cols(events)?;
    let p = InputTable::new("picks", picks, PICK_F, PICK_I)?;
    let (e, p) = (events_ref(&e)?, picks_ref(&p)?);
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
    let e = events_cols(events)?;
    let e = events_ref(&e)?;
    py.detach(|| io::format_events(e)).map_err(value_error)
}

fn skips<'py>(py: Python<'py>, s: io::DtSkips) -> PyResult<Bound<'py, PyDict>> {
    Ok(scalars!(py, s; unknown_event, unknown_station))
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
    let d = InputTable::new("catalog_dt", dt, CT_F, CT_I)?;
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
    let d = InputTable::new("cross_dt", dt, CC_F, CC_I)?;
    let (t, i) = (cross_dt_ref(&d)?, view(&ids, "ids")?);
    py.detach(|| io::format_dt_cc(t, i, &c))
        .map_err(value_error)
}

fn ph2dt_config_dict<'py>(py: Python<'py>, c: &Ph2dtConfig) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("min_weight", c.min_weight)?;
    d.set_item("max_distance", c.max_dist)?;
    d.set_item("max_separation", c.max_sep)?;
    d.set_item("max_neighbors", c.max_ngh)?;
    d.set_item("min_links", c.min_lnk)?;
    d.set_item("min_observations", c.min_obs)?;
    d.set_item("max_observations", c.max_obs)?;
    Ok(d)
}

/// Read ph2dt.inp: dict with ``station_file``, ``phase_file`` and the
/// parameters by their names in :func:`ph2dt`.
#[pyfunction]
fn parse_ph2dt_inp<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let c = control::parse_ph2dt_inp(text).map_err(value_error)?;
    let d = ph2dt_config_dict(py, &c.config)?;
    d.set_item("station_file", c.station_file)?;
    d.set_item("phase_file", c.phase_file)?;
    Ok(d)
}

fn file_name(name: &str, s: String) -> PyResult<String> {
    if s.chars().count() < 2 || s.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(PyValueError::new_err(format!(
            "{name} must have at least two characters and no white space, got {s:?}"
        )));
    }
    Ok(s)
}

/// Write ph2dt.inp.
#[pyfunction]
#[pyo3(signature = (
    station_file, phase_file, *, min_weight=None, max_distance=None, max_separation=None,
    max_neighbors=None, min_links=None, min_observations=None, max_observations=None
))]
#[allow(clippy::too_many_arguments)]
fn format_ph2dt_inp(
    station_file: String,
    phase_file: String,
    min_weight: Option<f64>,
    max_distance: Option<f64>,
    max_separation: Option<f64>,
    max_neighbors: Option<i64>,
    min_links: Option<i64>,
    min_observations: Option<i64>,
    max_observations: Option<i64>,
) -> PyResult<String> {
    let config = ph2dt_config(
        min_weight,
        max_distance,
        max_separation,
        max_neighbors,
        min_links,
        min_observations,
        max_observations,
    )?;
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
    d.set_item("data", data_name(p.data))?;
    d.set_item("model_top", p.model.top().to_vec().into_pyarray(py))?;
    d.set_item("model_vp", p.model.vp().to_vec().into_pyarray(py))?;
    d.set_item("model_vs", p.model.vs().to_vec().into_pyarray(py))?;
    d.set_item("phases", phases_name(p.phases))?;
    d.set_item("max_distance", p.max_dist)?;
    d.set_item("min_obs_cc", p.obs_cc)?;
    d.set_item("min_obs_ct", p.obs_ct)?;
    d.set_item("min_pair_station_distance", p.min_ds)?;
    d.set_item("max_pair_station_distance", p.max_ds)?;
    d.set_item("max_gap", p.max_gap)?;
    d.set_item("start", start_name(p.start))?;
    d.set_item("solver", solver_name(p.solver))?;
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
/// are those of :func:`relocate`.
#[pyfunction]
#[pyo3(signature = (
    files, model_top, model_vp, model_vs, *, data, phases=None, max_distance=None,
    min_obs_cc=None, min_obs_ct=None, min_pair_station_distance=None,
    max_pair_station_distance=None, max_gap=None, start=None, solver=None,
    remove_airquakes=None, iterations=None, cluster=None, event_ids=None
))]
#[allow(clippy::too_many_arguments)]
fn format_hypodd_inp(
    files: &Bound<'_, PyDict>,
    model_top: PyReadonlyArray1<'_, f64>,
    model_vp: PyReadonlyArray1<'_, f64>,
    model_vs: PyReadonlyArray1<'_, f64>,
    data: &str,
    phases: Option<&str>,
    max_distance: Option<f64>,
    min_obs_cc: Option<i64>,
    min_obs_ct: Option<i64>,
    min_pair_station_distance: Option<f64>,
    max_pair_station_distance: Option<f64>,
    max_gap: Option<f64>,
    start: Option<&str>,
    solver: Option<&str>,
    remove_airquakes: Option<bool>,
    iterations: Option<PyReadonlyArray2<'_, f64>>,
    cluster: Option<i64>,
    event_ids: Option<PyReadonlyArray1<'_, i64>>,
) -> PyResult<String> {
    let config = HypoddArgs {
        data: data_of(data)?,
        model: model(&model_top, &model_vp, &model_vs)?,
        phases,
        max_distance,
        min_obs_cc,
        min_obs_ct,
        min_pair_station_distance,
        max_pair_station_distance,
        max_gap,
        start,
        solver,
        remove_airquakes,
        iterations: iterations
            .as_ref()
            .map(|a| view(a, "iterations"))
            .transpose()?,
        cluster,
        event_ids: view_opt(&event_ids, "event_ids")?,
        lsqr_errors: None,
    }
    .config()?;
    for (k, _) in files.iter() {
        let k: String = k
            .extract()
            .map_err(|_| PyValueError::new_err("files keys must be str"))?;
        if !FILE_KEYS.contains(&k.as_str()) {
            return Err(PyValueError::new_err(format!(
                "unknown file key {k:?}; expected one of {FILE_KEYS:?}"
            )));
        }
    }
    let name = |k: &str| -> PyResult<Option<String>> {
        match files.get_item(k)? {
            Some(v) if !v.is_none() => {
                let s: String = v
                    .extract()
                    .map_err(|_| PyValueError::new_err(format!("files[{k:?}] must be a str")))?;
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

const RESULT_F: &[&str] = &[
    "latitude",
    "longitude",
    "depth",
    "time",
    "x",
    "y",
    "z",
    "x_error",
    "y_error",
    "z_error",
    "initial_x",
    "initial_y",
    "initial_z",
    "rms_cc",
    "rms_ct",
];
const RESULT_I: &[&str] = &["status", "cluster", "n_cc_p", "n_cc_s", "n_ct_p", "n_ct_s"];

fn event_columns<'a>(c: &'a InputTable<'_>) -> PyResult<EventColumns<'a>> {
    Ok(EventColumns {
        status: c.i(0)?,
        cluster: c.i(1)?,
        n_cc_p: c.i(2)?,
        n_cc_s: c.i(3)?,
        n_ct_p: c.i(4)?,
        n_ct_s: c.i(5)?,
        lat: c.f(0)?,
        lon: c.f(1)?,
        depth: c.f(2)?,
        time: c.f(3)?,
        x: c.f(4)?,
        y: c.f(5)?,
        z: c.f(6)?,
        ex: c.f(7)?,
        ey: c.f(8)?,
        ez: c.f(9)?,
        initial_x: c.f(10)?,
        initial_y: c.f(11)?,
        initial_z: c.f(12)?,
        rms_cc: c.f(13)?,
        rms_ct: c.f(14)?,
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
    let r = InputTable::new("results", results, RESULT_F, RESULT_I)?;
    let e = events_cols(events)?;
    let (r, e) = (event_columns(&r)?, events_ref(&e)?);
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
    let r = InputTable::new("results", results, RESULT_F, RESULT_I)?;
    let e = events_cols(events)?;
    let (r, e) = (event_columns(&r)?, events_ref(&e)?);
    py.detach(|| output::format_loc(&r, e)).map_err(value_error)
}

const RES_F: &[&str] = &["dt", "weight_apriori", "residual", "weight", "separation"];
const RES_I: &[&str] = &["station", "event_1", "event_2", "kind"];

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
    let t = InputTable::new("residuals", residuals, RES_F, RES_I)?;
    let cols = ResidualColumns {
        station: t.i(0)?,
        ev1: t.i(1)?,
        ev2: t.i(2)?,
        kind: t.i(3)?,
        dt: t.f(0)?,
        weight_apriori: t.f(1)?,
        residual: t.f(2)?,
        weight: t.f(3)?,
        separation: t.f(4)?,
    };
    let ids = view(&ids, "ids")?;
    py.detach(|| output::format_res(&cols, ids, &c))
        .map_err(value_error)
}

const STA_F: &[&str] = &["rms_cc", "rms_ct"];
const STA_I: &[&str] = &["station", "n_cc_p", "n_cc_s", "n_ct_p", "n_ct_s", "cluster"];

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
    let t = InputTable::new("station_residuals", residuals, STA_F, STA_I)?;
    let cols = StationColumns {
        station: t.i(0)?,
        n_cc_p: t.i(1)?,
        n_cc_s: t.i(2)?,
        n_ct_p: t.i(3)?,
        n_ct_s: t.i(4)?,
        cluster: t.i(5)?,
        rms_cc: t.f(0)?,
        rms_ct: t.f(1)?,
    };
    let s = stations_cols(stations)?;
    let s = stations_ref(&s)?;
    py.detach(|| output::format_sta(&cols, &c, s))
        .map_err(value_error)
}

/// Read hypoDD.reloc or hypoDD.loc: dict of columns (time in s since
/// 1970, offsets and errors in m, RMS in s; NaN when not written).
#[pyfunction]
fn parse_reloc<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let t = py
        .detach(|| output::parse_reloc(text))
        .map_err(value_error)?;
    Ok(columns!(py, t;
        "id" => id, "latitude" => lat, "longitude" => lon, "depth" => depth, "x" => x,
        "y" => y, "z" => z, "x_error" => ex, "y_error" => ey, "z_error" => ez,
        "time" => time, "magnitude" => mag, "n_cc_p" => n_cc_p, "n_cc_s" => n_cc_s,
        "n_ct_p" => n_ct_p, "n_ct_s" => n_ct_s, "rms_cc" => rms_cc, "rms_ct" => rms_ct,
        "cluster" => cluster,
    )
    .into_dict())
}

/// Read hypoDD.res: dict of columns (residual in s, separation in km;
/// ``station`` a pyarrow large_string array, ``id_1`` and ``id_2`` event ids).
#[pyfunction]
fn parse_res<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let t = py.detach(|| output::parse_res(text)).map_err(value_error)?;
    let out = columns!(py, t;
        "dt" => dt, "id_1" => id1, "id_2" => id2, "kind" => kind,
        "weight_apriori" => weight_apriori, "residual" => residual, "weight" => weight,
        "separation" => separation,
    );
    out.put_str("station", &t.station)?;
    Ok(out.into_dict())
}

/// Read hypoDD.sta: dict of columns (``station`` a pyarrow large_string array).
#[pyfunction]
fn parse_sta<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let t = py.detach(|| output::parse_sta(text)).map_err(value_error)?;
    let out = columns!(py, t;
        "latitude" => lat, "longitude" => lon, "n_cc_p" => n_cc_p, "n_cc_s" => n_cc_s,
        "n_ct_p" => n_ct_p, "n_ct_s" => n_ct_s, "rms_cc" => rms_cc, "rms_ct" => rms_ct,
        "cluster" => cluster,
    );
    out.put_str("station", &t.station)?;
    Ok(out.into_dict())
}

/// The Rust defaults of the parameters: ph2dt's under ``ph2dt``, the
/// others hypoDD's, with the default iteration sets for each kind of data
/// as ``iterations_cc``, ``iterations_ct`` and ``iterations_both``.
fn defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("ph2dt", ph2dt_config_dict(py, &Ph2dtConfig::default())?)?;
    let model = LayeredModel::new(&[0.0], &[6.0], &[1.73]).map_err(value_error)?;
    let h = HypoddConfig::new(model);
    d.set_item("phases", phases_name(h.phases))?;
    d.set_item("max_distance", h.max_dist)?;
    d.set_item("min_obs_cc", h.obs_cc)?;
    d.set_item("min_obs_ct", h.obs_ct)?;
    d.set_item("min_pair_station_distance", h.min_ds)?;
    d.set_item("max_pair_station_distance", h.max_ds)?;
    d.set_item("max_gap", h.max_gap)?;
    d.set_item("start", start_name(h.start))?;
    d.set_item("solver", solver_name(h.solver))?;
    d.set_item("remove_airquakes", h.remove_airquakes)?;
    d.set_item("cluster", h.cluster)?;
    d.set_item("lsqr_errors", h.lsqr_errors)?;
    for data in [DataTypes::Cross, DataTypes::Catalog, DataTypes::Both] {
        d.set_item(
            format!("iterations_{}", data_name(data)),
            iteration_array(&default_iterations(data)).into_pyarray(py),
        )?;
    }
    d.set_item("max_svd_events", MAX_SVD_EVENTS)?;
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
    ] {
        d.set_item(s.code(), name)?;
    }
    Ok(d)
}

/// Descriptions of the per-cluster status codes of :func:`relocate`.
fn cluster_status(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    use aseis_hypodd::relocate::cluster_status::{FAILED, NOT_SELECTED, RELOCATED};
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
    m.add_function(wrap_pyfunction!(ph2dt, m)?)?;
    m.add_function(wrap_pyfunction!(relocate, m)?)?;
    m.add_function(wrap_pyfunction!(travel_times, m)?)?;
    m.add_function(wrap_pyfunction!(parse_stations, m)?)?;
    m.add_function(wrap_pyfunction!(format_stations, m)?)?;
    m.add_function(wrap_pyfunction!(parse_phase, m)?)?;
    m.add_function(wrap_pyfunction!(format_phase, m)?)?;
    m.add_function(wrap_pyfunction!(parse_events, m)?)?;
    m.add_function(wrap_pyfunction!(format_events, m)?)?;
    m.add_function(wrap_pyfunction!(parse_dt_ct, m)?)?;
    m.add_function(wrap_pyfunction!(parse_dt_cc, m)?)?;
    m.add_function(wrap_pyfunction!(format_dt_ct, m)?)?;
    m.add_function(wrap_pyfunction!(format_dt_cc, m)?)?;
    m.add_function(wrap_pyfunction!(parse_ph2dt_inp, m)?)?;
    m.add_function(wrap_pyfunction!(format_ph2dt_inp, m)?)?;
    m.add_function(wrap_pyfunction!(parse_hypodd_inp, m)?)?;
    m.add_function(wrap_pyfunction!(format_hypodd_inp, m)?)?;
    m.add_function(wrap_pyfunction!(format_reloc, m)?)?;
    m.add_function(wrap_pyfunction!(format_loc, m)?)?;
    m.add_function(wrap_pyfunction!(format_res, m)?)?;
    m.add_function(wrap_pyfunction!(format_sta, m)?)?;
    m.add_function(wrap_pyfunction!(parse_reloc, m)?)?;
    m.add_function(wrap_pyfunction!(parse_res, m)?)?;
    m.add_function(wrap_pyfunction!(parse_sta, m)?)?;
    m.add("DEFAULTS", defaults(m.py())?)?;
    m.add("MAX_EVENTS", aseis_hypodd::MAX_EVENTS)?;
    m.add("MAX_STATIONS", aseis_hypodd::MAX_STATIONS)?;
    m.add("MAX_PICKS", aseis_hypodd::MAX_PICKS)?;
    m.add("MAX_DIFF_TIMES", aseis_hypodd::MAX_DIFF_TIMES)?;
    m.add("MAX_BROADCAST_RAYS", MAX_ROWS)?;
    m.add("EVENT_STATUS", event_status(m.py())?)?;
    m.add("PH2DT_STATUS", ph2dt_status(m.py())?)?;
    m.add("CLUSTER_STATUS", cluster_status(m.py())?)?;
    Ok(())
}
