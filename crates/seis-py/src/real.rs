//! Bindings of the REAL port (``seis._seis.real``).
//!
//! Inputs are borrowed numpy arrays; outputs are Rust vectors moved into
//! numpy. Settings are keyword arguments (``**params``) that default to
//! ``None``, which means the Rust default (``seis_real::Config``; see
//! ``DEFAULTS``, where settings computed from the data are ``None``);
//! ``check_params`` checks them without data. Unknown settings raise
//! ``TypeError``, other invalid input ``ValueError``.
//!
//! Units are SI (m, m/s, s; degrees for angles and positions), converted
//! here to and from the crate's REAL units: km for depths and elevations,
//! km/s for velocities, and degrees of arc for horizontal distances, at
//! REAL's 111.19 km a degree (``search_radius``, ``horizontal_spacing`` and
//! ``max_station_distance`` are m along the surface). ``associate``,
//! ``check_params`` and ``TravelTimeTable`` also take ``_native=True``,
//! used only by ``seis.associate.real.compat``: REAL's own units passed
//! through unconverted, so that the compatibility layer reproduces REAL
//! exactly. The parsers return REAL's units as written.

use std::sync::Arc;

use numpy::PyReadonlyArray1;
use numpy::ndarray::Array1;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use seis_real::io::{self, CatalogLine, HypoLine, HypoPhaseLine, TableLine};
use seis_real::{Config, Model, Phase, Picks, Row, Station, Table, associate as run_associate};

use crate::common::settings::{apply, dump};
use crate::common::units::{km, m};
use crate::common::{
    Addresses, Built, Columns, MAX_ROWS, Rows, Strings, detach, detach_with, functions,
    rows_checked, same_len, settings, value_error, view,
};

/// Metres of one degree of arc (REAL's 111.19 km).
const M_PER_DEG: f64 = 111_190.0;

// The settings of :func:`associate` (keyword arguments).
settings! { Config {
    search_radius, max_depth, "horizontal_spacing" => grid_spacing, depth_spacing,
    "max_station_distance" => association_cutoff_distance, "min_picks" => n_picks,
    "min_p_picks" => n_p_picks, "min_s_picks" => n_s_picks,
    "min_p_and_s_picks" => n_p_and_s_picks, "max_time_spread" => std0,
    vp0, vs0, "s_vp0" => surface_p_velocity, "s_vs0" => surface_s_velocity,
    "ielev" => use_elevation, "tint" => min_interevent_time, "gap" => max_gap, latref0, lonref0,
    dtps, nrt, drt, nxd, rsel, rweig, rnps, "SAcoef" => sacoef, "SAnum" => sanum, seed,
    latitude_center, legacy_real,
} }

/// The settings that are not in ``DEFAULTS``: the required one, and those of
/// REAL's interface and of ``legacy`` alone.
const HIDDEN: [&str; 4] = [
    "search_radius",
    "min_p_and_s_picks",
    "latitude_center",
    "legacy_real",
];

/// Settings in m that the crate takes in degrees of arc.
const ARCS: [&str; 3] = [
    "search_radius",
    "horizontal_spacing",
    "max_station_distance",
];
/// Settings in m (m/s) that the crate takes in km (km/s).
const KMS: [&str; 6] = ["max_depth", "depth_spacing", "vp0", "vs0", "s_vp0", "s_vs0"];

/// The settings (keyword arguments of `function`), validated
/// (``Config::checked``): SI, or REAL's units with `native`.
fn config(params: Option<&Bound<'_, PyDict>>, function: &str, native: bool) -> PyResult<Config> {
    let mut c = Config::default();
    let params = match params {
        Some(p) if !native => {
            // converted copies; a value that is not a number is left for
            // the settings' own error
            let p = p.copy()?;
            for (names, f) in [(&ARCS[..], deg as fn(f64) -> f64), (&KMS[..], km)] {
                for name in names {
                    if let Some(v) = p.get_item(name)?
                        && let Ok(x) = v.extract::<f64>()
                        && !v.is_instance_of::<pyo3::types::PyBool>()
                    {
                        p.set_item(name, f(x))?;
                    }
                }
            }
            Some(p)
        }
        p => p.cloned(),
    };
    apply(&mut c, params.as_ref(), function)?;
    c.checked().map_err(value_error)
}

/// Degrees of arc of `m` metres.
fn deg(m: f64) -> f64 {
    m / M_PER_DEG
}

/// Metres of `deg` degrees of arc.
fn arc_m(deg: f64) -> f64 {
    deg * M_PER_DEG
}

/// The defaults of the settings (``Config::default``), in SI; ``None``
/// for those computed from the data.
fn defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = dump(py, &Config::default())?;
    for name in KMS {
        if let Some(v) = d.get_item(name)?.and_then(|v| v.extract::<f64>().ok()) {
            d.set_item(name, m(v))?;
        }
    }
    for name in HIDDEN {
        d.del_item(name)?;
    }
    Ok(d)
}

/// Check the settings of :func:`associate` (keyword arguments) without any
/// data: ``TypeError`` for an unknown name, ``ValueError`` for a bad value
/// (``Config::checked``, which :func:`associate` runs first).
#[pyfunction]
#[pyo3(signature = (*, _native=false, **params))]
fn check_params(_native: bool, params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    config(params, "check_params", _native).map(drop)
}

/// A travel-time table of REAL: rows of distance and depth, depth by depth
/// over the same increasing distances, with P and S times (s), ray
/// parameters dT/dΔ (s/m) and vertical slownesses dT/dz (s/m); distance
/// and depth in m. ``g`` is REAL's ``-G`` (largest distance and depth,
/// their spacings), default the rows' grid. With ``_native``, REAL's units
/// (degrees, km, s/degree, s/km) and, for ``_irregular``, rows that need
/// not form a grid (only the legacy mode reads them).
#[pyclass(frozen, name = "TravelTimeTable", module = "seis._seis.real")]
struct PyTable(Arc<Table>);

#[pymethods]
impl PyTable {
    #[new]
    #[pyo3(signature = (
        distance, depth, p_time, s_time, p_ray_parameter, s_ray_parameter,
        p_vertical_slowness, s_vertical_slowness, *, g=None, _native=false, _irregular=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        distance: PyReadonlyArray1<'_, f64>,
        depth: PyReadonlyArray1<'_, f64>,
        p_time: PyReadonlyArray1<'_, f64>,
        s_time: PyReadonlyArray1<'_, f64>,
        p_ray_parameter: PyReadonlyArray1<'_, f64>,
        s_ray_parameter: PyReadonlyArray1<'_, f64>,
        p_vertical_slowness: PyReadonlyArray1<'_, f64>,
        s_vertical_slowness: PyReadonlyArray1<'_, f64>,
        g: Option<(f64, f64, f64, f64)>,
        _native: bool,
        _irregular: bool,
    ) -> PyResult<Self> {
        let cols = [
            ("distance", view(&distance, "distance")?),
            ("depth", view(&depth, "depth")?),
            ("p_time", view(&p_time, "p_time")?),
            ("s_time", view(&s_time, "s_time")?),
            (
                "p_ray_parameter",
                view(&p_ray_parameter, "p_ray_parameter")?,
            ),
            (
                "s_ray_parameter",
                view(&s_ray_parameter, "s_ray_parameter")?,
            ),
            (
                "p_vertical_slowness",
                view(&p_vertical_slowness, "p_vertical_slowness")?,
            ),
            (
                "s_vertical_slowness",
                view(&s_vertical_slowness, "s_vertical_slowness")?,
            ),
        ];
        let lens: Vec<(&str, usize)> = cols.iter().map(|(n, c)| (*n, c.len())).collect();
        let n = same_len(&lens, seis_real::config::MAX_NODES)?;
        type Convert = fn(f64) -> f64;
        let (x, z, slow_x, slow_z): (Convert, Convert, Convert, Convert) = if _native {
            (|v| v, |v| v, |v| v, |v| v)
        } else {
            (deg, km, arc_m, m)
        };
        let g = g.map(|(a, b, c, d)| [x(a), z(b), x(c), z(d)]);
        // the table owns its rows, in REAL's units (it is built once and
        // shared by the calls that use it)
        let t = detach(py, || {
            let c = |k: usize, i: usize| cols[k].1[i];
            let rows: Vec<Row> = (0..n)
                .map(|i| Row {
                    distance: x(c(0, i)),
                    depth: z(c(1, i)),
                    p_time: c(2, i),
                    s_time: c(3, i),
                    p_ray_parameter: slow_x(c(4, i)),
                    s_ray_parameter: slow_x(c(5, i)),
                    p_vertical_slowness: slow_z(c(6, i)),
                    s_vertical_slowness: slow_z(c(7, i)),
                })
                .collect();
            Table::new(rows, g, _native && _irregular)
        })?
        .map_err(value_error)?;
        Ok(Self(Arc::new(t)))
    }

    /// REAL's ``-G`` of the table: largest distance and depth and their
    /// spacings (m, or REAL's degrees and km with ``_native``).
    #[pyo3(signature = (*, _native=false))]
    fn g(&self, _native: bool) -> (f64, f64, f64, f64) {
        let [a, b, c, d] = self.0.g();
        if _native {
            (a, b, c, d)
        } else {
            (arc_m(a), m(b), arc_m(c), m(d))
        }
    }

    /// Whether the rows form a regular grid.
    #[getter]
    fn regular(&self) -> bool {
        self.0.is_regular()
    }

    fn __len__(&self) -> usize {
        self.0.rows().len()
    }

    fn __repr__(&self) -> String {
        format!("TravelTimeTable({} rows)", self.0.rows().len())
    }
}

/// The model of :func:`associate`: a ``(vp, vs)`` pair or a table.
fn model(obj: &Bound<'_, PyAny>, native: bool) -> PyResult<Model> {
    if let Ok(t) = obj.cast::<PyTable>() {
        return Ok(Model::Table(t.get().0.clone()));
    }
    if let Ok(t) = obj.cast::<PyTuple>()
        && t.len() == 2
        && let (Ok(vp), Ok(vs)) = (
            t.get_item(0)?.extract::<f64>(),
            t.get_item(1)?.extract::<f64>(),
        )
    {
        let v = |x: f64| if native { x } else { km(x) };
        return Ok(Model::Homogeneous {
            vp: v(vp),
            vs: v(vs),
        });
    }
    Err(value_error(
        "model: must be a (vp, vs) tuple of velocities or a TravelTimeTable",
    ))
}

/// The `n` values of a text column ([`Strings`]; `None`: `default` of the
/// row).
fn texts(
    obj: Option<&Bound<'_, PyAny>>,
    name: &str,
    n: usize,
    default: impl Fn(usize) -> String,
) -> PyResult<Vec<String>> {
    let Some(obj) = obj else {
        return Ok((0..n).map(default).collect());
    };
    let v = Strings::extract_owned(obj, name)?;
    if v.len() != n {
        return Err(value_error(format!(
            "{name} has {} values for {n} stations",
            v.len()
        )));
    }
    Ok(v)
}

/// An output column.
enum Col {
    F(Vec<f64>),
    I(Vec<i64>),
}

/// The output columns of an association (SI unless `native`): per event,
/// then per event pick.
fn event_columns(out: &seis_real::Association, native: bool) -> Vec<(&'static str, Col)> {
    let to_m = |v: f64| if native { v } else { m(v) };
    let arc = |v: f64| if native { v } else { arc_m(v) };
    let ev = &out.events;
    let f = |g: &dyn Fn(&seis_real::Event) -> f64| Col::F(ev.iter().map(g).collect());
    let count =
        |g: fn(&seis_real::Event) -> usize| Col::I(ev.iter().map(|e| g(e) as i64).collect());
    let picks: Vec<(usize, &seis_real::EventPick)> = ev
        .iter()
        .enumerate()
        .flat_map(|(i, e)| e.picks.iter().map(move |p| (i, p)))
        .collect();
    let pf = |g: &dyn Fn(&seis_real::EventPick) -> f64| {
        Col::F(picks.iter().map(|(_, p)| g(p)).collect())
    };
    let pi = |g: &dyn Fn(usize, &seis_real::EventPick) -> i64| {
        Col::I(picks.iter().map(|(i, p)| g(*i, p)).collect())
    };
    vec![
        ("grid_time", f(&|e| e.grid_time)),
        ("grid_latitude", f(&|e| e.grid_latitude)),
        ("grid_longitude", f(&|e| e.grid_longitude)),
        ("grid_depth", f(&|e| to_m(e.grid_depth))),
        ("std", f(&|e| e.std)),
        ("gap", f(&|e| e.gap)),
        ("n_p", count(|e| e.n_p)),
        ("n_s", count(|e| e.n_s)),
        ("n_p_and_s", count(|e| e.n_p_and_s)),
        ("weight", f(&|e| e.weight)),
        ("time", f(&|e| e.time)),
        ("latitude", f(&|e| e.latitude)),
        ("longitude", f(&|e| e.longitude)),
        ("depth", f(&|e| to_m(e.depth))),
        ("rms", f(&|e| e.rms)),
        ("n_picks", count(|e| e.picks.len())),
        ("pick_event", pi(&|i, _| i as i64)),
        ("pick_row", pi(&|_, p| p.row as i64)),
        ("pick_station", pi(&|_, p| p.station as i64)),
        ("pick_phase", pi(&|_, p| i64::from(p.phase == Phase::S))),
        ("pick_time", pf(&|p| p.time)),
        ("pick_weight", pf(&|p| p.weight)),
        ("pick_grid_residual", pf(&|p| p.grid_residual)),
        ("pick_grid_backazimuth", pf(&|p| p.grid_backazimuth)),
        ("pick_residual", pf(&|p| p.residual)),
        ("pick_distance", pf(&|p| arc(p.distance))),
        ("pick_backazimuth", pf(&|p| p.backazimuth)),
    ]
}

/// Associate picks into events with REAL.
///
/// Stations are rows of the ``station_*`` arrays (latitude and longitude
/// in degrees, elevation in m; ``station_network`` and ``station_code``,
/// text columns, are compared as REAL compares them in the legacy
/// mode, default the row number). Picks are rows of ``pick_time`` (s, any
/// epoch; REAL's: s after the day of ``-D``), ``pick_station`` (station
/// row), ``pick_phase`` (0 for P, 1 for S) and ``pick_weight`` (default
/// 1). ``model`` is a ``(vp, vs)`` pair (m/s) or a
/// :class:`TravelTimeTable`. The settings (``**params``) are those of
/// ``DEFAULTS`` (see :func:`check_params`); ``None`` takes the default.
///
/// Returns a dict: per event (by grid origin time) ``grid_time``,
/// ``grid_latitude``, ``grid_longitude``, ``grid_depth`` (m), ``std``,
/// ``gap``, ``n_p``, ``n_s``, ``n_p_and_s``, ``weight``, ``time``,
/// ``latitude``, ``longitude``, ``depth`` (m), ``rms`` and ``n_picks``;
/// per pick (grouped by event) ``pick_event``, ``pick_row``,
/// ``pick_station``, ``pick_phase``, ``pick_time``, ``pick_weight``,
/// ``pick_grid_residual``, ``pick_grid_backazimuth``, ``pick_residual``,
/// ``pick_distance`` (m of arc; degrees with ``_native``) and ``pick_backazimuth``; and ``resolved``,
/// a dict of the settings used.
#[pyfunction]
#[pyo3(signature = (
    station_latitude, station_longitude, station_elevation, pick_time, pick_station,
    pick_phase, pick_weight=None, *, model, station_network=None, station_code=None,
    _native=false, _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn associate<'py>(
    py: Python<'py>,
    station_latitude: PyReadonlyArray1<'py, f64>,
    station_longitude: PyReadonlyArray1<'py, f64>,
    station_elevation: PyReadonlyArray1<'py, f64>,
    pick_time: PyReadonlyArray1<'py, f64>,
    pick_station: PyReadonlyArray1<'py, i64>,
    pick_phase: PyReadonlyArray1<'py, i64>,
    pick_weight: Option<PyReadonlyArray1<'py, f64>>,
    model: &Bound<'py, PyAny>,
    station_network: Option<&Bound<'py, PyAny>>,
    station_code: Option<&Bound<'py, PyAny>>,
    _native: bool,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let c = config(params, "associate", _native)?;
    let model = self::model(model, _native)?;
    let mut addr = Addresses::new(_debug_input_addresses);
    let lat = addr.view(&station_latitude, "station_latitude")?;
    let lon = addr.view(&station_longitude, "station_longitude")?;
    let elev = addr.view(&station_elevation, "station_elevation")?;
    let n_stations = rows_checked(
        &[
            ("station_latitude", &lat),
            ("station_longitude", &lon),
            ("station_elevation", &elev),
        ],
        MAX_ROWS,
    )?;
    let network = texts(station_network, "station_network", n_stations, |_| {
        String::new()
    })?;
    let code = texts(station_code, "station_code", n_stations, |i| i.to_string())?;
    let time = addr.view(&pick_time, "pick_time")?;
    let station = addr.view(&pick_station, "pick_station")?;
    let phase = addr.view(&pick_phase, "pick_phase")?;
    let weight = addr.view_opt(&pick_weight, "pick_weight")?;
    let mut rows: Vec<(&str, &dyn Rows)> = vec![
        ("pick_time", &time),
        ("pick_station", &station),
        ("pick_phase", &phase),
    ];
    if let Some(w) = &weight {
        rows.push(("pick_weight", w));
    }
    let n_picks = rows_checked(&rows, MAX_ROWS)?;
    drop(rows);
    let (columns, resolved) = detach(py, || {
        let ones = Array1::from_elem(if weight.is_some() { 0 } else { n_picks }, 1.0);
        let weight = weight.unwrap_or_else(|| ones.view());
        let to_km = |v: f64| if _native { v } else { km(v) };
        // (the stations' codes make them rows of their own; they are few)
        let stations: Vec<Station> = (0..n_stations)
            .map(|i| Station {
                latitude: lat[i],
                longitude: lon[i],
                elevation: to_km(elev[i]),
                network: network[i].clone(),
                code: code[i].clone(),
            })
            .collect();
        let picks = Picks {
            time,
            station,
            phase,
            weight,
        };
        run_associate(&stations, picks, &model, &c)
            .map(|out| (event_columns(&out, _native), out.resolved))
    })?
    .map_err(value_error)?;
    let cols = Columns::new(py);
    for (name, col) in columns {
        match col {
            Col::F(v) => cols.put(name, v)?,
            Col::I(v) => cols.put(name, v)?,
        };
    }
    let r = &resolved;
    let to_m = |v: f64| if _native { v } else { m(v) };
    let arc = |v: f64| if _native { v } else { arc_m(v) };
    let resolved = PyDict::new(py);
    for (name, v) in [
        ("search_radius", arc(r.search_radius)),
        ("horizontal_spacing", arc(r.grid_spacing)),
        ("longitude_spacing", r.longitude_spacing),
        ("latitude_center", r.latitude_center),
        ("max_station_distance", arc(r.association_cutoff_distance)),
        ("vp0", to_m(r.vp0)),
        ("vs0", to_m(r.vs0)),
        ("surface_p_velocity", to_m(r.surface_p_velocity)),
        ("surface_s_velocity", to_m(r.surface_s_velocity)),
        ("p_window", r.p_window),
        ("s_window", r.s_window),
        ("min_interevent_time", r.min_interevent_time),
        ("max_nearest_distance", to_m(r.max_nearest_distance)),
        ("max_depth", to_m(r.max_depth)),
    ] {
        resolved.set_item(name, v)?;
    }
    resolved.set_item("grid_shape", r.grid_shape)?;
    resolved.set_item("n_candidates", r.n_candidates)?;
    resolved.set_item("n_selected", r.n_selected)?;
    resolved.set_item("n_spread", r.n_spread)?;
    resolved.set_item("n_too_far", r.n_too_far)?;
    let dict = cols.into_dict();
    dict.set_item("resolved", resolved)?;
    addr.attach(&dict)?;
    Ok(dict)
}

/// REAL's station list as columns: ``longitude``, ``latitude``,
/// ``network``, ``station``, ``channel`` and ``elevation`` (km).
#[pyfunction]
fn parse_stations<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    // Every column is built, and the records freed, without the GIL.
    let built = detach_with(py, |u| {
        io::parse_stations(text).map(|s| {
            let x = |f: fn(&io::StationLine) -> f64| s.iter().map(f).collect::<Vec<f64>>();
            let [network, station, channel] =
                u.fields(&s, [|r| &r.network, |r| &r.station, |r| &r.channel]);
            let mut b = Built::default();
            b.add("longitude", x(|r| r.longitude))
                .add("latitude", x(|r| r.latitude))
                .add("network", network)
                .add("station", station)
                .add("channel", channel)
                .add("elevation", x(|r| r.elevation));
            b
        })
    })?
    .map_err(value_error)?;
    let c = Columns::new(py);
    c.put_built(built)?;
    Ok(c.into_dict())
}

/// A pick file of REAL as columns: ``time`` (s), ``weight`` and
/// ``amplitude``.
#[pyfunction]
fn parse_picks<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = detach(py, || io::parse_picks(text))?.map_err(value_error)?;
    let c = Columns::new(py);
    for (k, name) in ["time", "weight", "amplitude"].into_iter().enumerate() {
        c.put(name, p.iter().map(|r| r[k]).collect())?;
    }
    Ok(c.into_dict())
}

/// REAL's travel-time table as columns (REAL's units: degrees, km, s,
/// s/degree, s/km) and the phase names ``p_phase`` and ``s_phase``.
#[pyfunction]
fn parse_table<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    // Every column is built, and the lines freed, without the GIL.
    let built = detach_with(py, |u| {
        io::parse_table(text).map(|t| {
            let col = |f: fn(&Row) -> f64| t.iter().map(|l| f(&l.row)).collect::<Vec<f64>>();
            let [p_phase, s_phase] = u.fields(&t, [|l: &TableLine| &l.p_phase, |l| &l.s_phase]);
            let mut b = Built::default();
            b.add("distance", col(|r| r.distance))
                .add("depth", col(|r| r.depth))
                .add("p_time", col(|r| r.p_time))
                .add("s_time", col(|r| r.s_time))
                .add("p_ray_parameter", col(|r| r.p_ray_parameter))
                .add("s_ray_parameter", col(|r| r.s_ray_parameter))
                .add("p_vertical_slowness", col(|r| r.p_vertical_slowness))
                .add("s_vertical_slowness", col(|r| r.s_vertical_slowness))
                .add("p_phase", p_phase)
                .add("s_phase", s_phase);
            b
        })
    })?
    .map_err(value_error)?;
    let c = Columns::new(py);
    c.put_built(built)?;
    Ok(c.into_dict())
}

/// Event lines of ``catalog_sel.txt`` or ``phase_sel.txt`` into `c`.
fn catalog_columns(c: &Columns<'_>, e: &[CatalogLine]) -> PyResult<()> {
    let i = |f: fn(&CatalogLine) -> i64| e.iter().map(f).collect::<Vec<i64>>();
    let x = |f: fn(&CatalogLine) -> f64| e.iter().map(f).collect::<Vec<f64>>();
    c.put("number", i(|l| l.number))?
        .put("year", i(|l| l.date[0]))?
        .put("month", i(|l| l.date[1]))?
        .put("day", i(|l| l.date[2]))?
        .put("hour", i(|l| l.hour_minute[0]))?
        .put("minute", i(|l| l.hour_minute[1]))?
        .put("second", x(|l| l.second))?
        .put("time", x(|l| l.time))?
        .put("std", x(|l| l.std))?
        .put("latitude", x(|l| l.latitude))?
        .put("longitude", x(|l| l.longitude))?
        .put("depth", x(|l| l.depth))?
        .put("magnitude", x(|l| l.magnitude[0]))?
        .put("magnitude_std", x(|l| l.magnitude[1]))?
        .put("n_p", i(|l| l.counts[0]))?
        .put("n_s", i(|l| l.counts[1]))?
        .put("n_picks", i(|l| l.counts[2]))?
        .put("n_p_and_s", i(|l| l.counts[3]))?
        .put("gap", x(|l| l.gap))?;
    Ok(())
}

/// REAL's ``catalog_sel.txt`` as columns (REAL's units).
#[pyfunction]
fn parse_catalog<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let e = detach(py, || io::parse_catalog(text))?.map_err(value_error)?;
    let c = Columns::new(py);
    catalog_columns(&c, &e)?;
    Ok(c.into_dict())
}

/// REAL's ``phase_sel.txt``: the event columns of :func:`parse_catalog`
/// and per pick ``pick_event`` (event row), ``pick_network``,
/// ``pick_station``, ``pick_phase``, ``pick_time``, ``pick_travel_time``,
/// ``pick_amplitude``, ``pick_residual``, ``pick_weight`` and
/// ``pick_backazimuth``.
#[pyfunction]
fn parse_phase_sel<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    // The pick columns are built, and the picks freed, without the GIL (the
    // event lines hold no text).
    let (e, picks) = detach_with(py, |u| {
        io::parse_phase_sel(text).map(|(e, p)| {
            let x = |f: fn(&io::PhaseLine) -> f64| p.iter().map(f).collect::<Vec<f64>>();
            let [network, station, phase] =
                u.fields(&p, [|l| &l.network, |l| &l.station, |l| &l.phase]);
            let mut b = Built::default();
            b.add(
                "pick_event",
                p.iter().map(|l| l.event as i64).collect::<Vec<i64>>(),
            )
            .add("pick_network", network)
            .add("pick_station", station)
            .add("pick_phase", phase)
            .add("pick_time", x(|l| l.time))
            .add("pick_travel_time", x(|l| l.travel_time))
            .add("pick_amplitude", x(|l| l.amplitude))
            .add("pick_residual", x(|l| l.residual))
            .add("pick_weight", x(|l| l.weight))
            .add("pick_backazimuth", x(|l| l.backazimuth));
            (e, b)
        })
    })?
    .map_err(value_error)?;
    let c = Columns::new(py);
    catalog_columns(&c, &e)?;
    c.put_built(picks)?;
    Ok(c.into_dict())
}

/// Event lines of ``hypolocSA.dat`` or ``hypophase.dat`` into `c`.
fn hypo_columns(c: &Columns<'_>, e: &[HypoLine]) -> PyResult<()> {
    let i = |f: fn(&HypoLine) -> i64| e.iter().map(f).collect::<Vec<i64>>();
    let x = |f: fn(&HypoLine) -> f64| e.iter().map(f).collect::<Vec<f64>>();
    c.put("year", i(|l| l.date[0]))?
        .put("month", i(|l| l.date[1]))?
        .put("day", i(|l| l.date[2]))?
        .put("hour", i(|l| l.hour_minute[0]))?
        .put("minute", i(|l| l.hour_minute[1]))?
        .put("second", x(|l| l.second))?
        .put("latitude", x(|l| l.latitude))?
        .put("longitude", x(|l| l.longitude))?
        .put("depth", x(|l| l.depth))?
        .put("magnitude", x(|l| l.magnitude))?
        .put("n_picks", i(|l| l.picks))?
        .put("gap", x(|l| l.gap))?
        .put("rms", x(|l| l.rms))?
        .put("number", i(|l| l.number))?;
    Ok(())
}

/// REAL's ``hypolocSA.dat`` as columns (REAL's units).
#[pyfunction]
fn parse_hypoloc<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let e = detach(py, || io::parse_hypoloc(text))?.map_err(value_error)?;
    let c = Columns::new(py);
    hypo_columns(&c, &e)?;
    Ok(c.into_dict())
}

/// REAL's ``hypophase.dat``: the event columns of :func:`parse_hypoloc`
/// (``n_picks`` 0, ``gap`` and ``rms`` NaN) and per pick ``pick_event``,
/// ``pick_station``, ``pick_travel_time`` and ``pick_phase``.
#[pyfunction]
fn parse_hypophase<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    // The pick columns are built, and the picks freed, without the GIL (the
    // event lines hold no text).
    let (e, picks) = detach_with(py, |u| {
        io::parse_hypophase(text).map(|(e, p)| {
            let [station, phase] = u.fields(&p, [|l: &HypoPhaseLine| &l.station, |l| &l.phase]);
            let mut b = Built::default();
            b.add(
                "pick_event",
                p.iter().map(|l| l.event as i64).collect::<Vec<i64>>(),
            )
            .add("pick_station", station)
            .add(
                "pick_travel_time",
                p.iter().map(|l| l.travel_time).collect::<Vec<f64>>(),
            )
            .add("pick_phase", phase);
            (e, b)
        })
    })?
    .map_err(value_error)?;
    let c = Columns::new(py);
    hypo_columns(&c, &e)?;
    c.put_built(picks)?;
    Ok(c.into_dict())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTable>()?;
    functions!(
        m;
        associate,
        check_params,
        parse_stations,
        parse_picks,
        parse_table,
        parse_catalog,
        parse_phase_sel,
        parse_hypoloc,
        parse_hypophase
    );
    m.add("DEFAULTS", defaults(m.py())?)?;
    m.add("M_PER_DEGREE", M_PER_DEG)?;
    // The largest inputs of a call (read by ``seis.associate.real``).
    let limits = PyDict::new(m.py());
    limits.set_item("max_grid_nodes", seis_real::config::MAX_NODES)?;
    limits.set_item("max_table_nodes", seis_real::config::MAX_NODES)?;
    limits.set_item(
        "max_annealing_iterations",
        seis_real::config::MAX_ANNEALING_ITERATIONS,
    )?;
    m.add("LIMITS", limits)?;
    Ok(())
}
