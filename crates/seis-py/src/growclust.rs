//! Bindings of the GrowClust rewrite (``seis._seis.growclust``).
//!
//! Inputs are borrowed numpy arrays (any strides that are whole multiples
//! of the item size); outputs are Rust vectors moved into numpy. Parameters
//! are keyword arguments (``**params``): the options of
//! ``seis.locate.growclust.relocate()`` by their names there and its
//! ``settings`` by GrowClust's. One that is omitted or None takes its
//! default (``DEFAULTS``), and ``check_params`` checks them without data.
//! Invalid input, an unknown parameter included, raises ``ValueError``.
//!
//! Units: SI base units, as everywhere in seis: depths and distances in
//! m, positive down, below sea level (a ``datum``, m above sea level,
//! moves only the top of the velocity model); velocities in m/s; ray
//! parameters in s/m; times in s; angles in degrees. The crate works in
//! km: this module converts every length, velocity and ray parameter at
//! the boundary (`crate::common::units`), scalars as they are parsed and
//! arrays as they are read or filled.
//!
//! The relocations run on seis's rayon pool (``common::detach``).

use numpy::PyReadonlyArray1;
use numpy::ndarray::{Array1, Array2, ArrayView1, ShapeBuilder};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use seis_check::CheckError;
use seis_growclust::{
    Config, Datum, DiffTimes, Events, GridKind, GrowClust3DOptions, Norm, Output, SampleType,
    ShallowMode, StationGrids, Stations, TravelTimeGrid, TravelTimeModel, VelocityModel,
};

use crate::common::grid::Grid3;
use crate::common::proj::PyProjection;
use crate::common::settings::{Setting, Settings, apply_with, choice_name, dump, skip_none};
use crate::common::units::{Metres, km, km_bounded, m, to_m};
use crate::common::{
    Addresses, Columns, columns, detach, detach_serial, functions, settings, value_error, view,
};

/// ``ValueError("<name>: <why>")``.
fn bad(name: &str, why: impl std::fmt::Display) -> PyErr {
    value_error(format!("{name}: {why}"))
}

/// A ray parameter setting in s/m (the crate's s/km).
struct PerMetre(f64);

impl From<f64> for PerMetre {
    fn from(per_km: f64) -> Self {
        Self(km(per_km))
    }
}

impl From<PerMetre> for f64 {
    fn from(v: PerMetre) -> Self {
        m(v.0)
    }
}

impl Setting for PerMetre {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        f64::get(value, name).map(Self)
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.put(py)
    }
}

// Lengths in m and `rayparam_min` in s/m; `irelonorm` and `samp_type` take
// the original's integer codes.
settings! { Config {
    "min_good_cc" => rmin, "max_rms" => rmsmax,
    "min_obs" => ngoodmin, "n_bootstrap" => nboot, seed, rpsavgmin, delmax as Metres, distmax as Metres,
    distmax2 as Metres, nclustshiftmin, hshiftmax as Metres, vshiftmax as Metres, rmedmax,
    boxwid as Metres, nit, "irelonorm" => norm, samp_type, tt_dep0 as Metres,
    tt_dep1 as Metres, tt_ddep as Metres, tt_del0 as Metres, tt_del1 as Metres,
    tt_ddel as Metres, rayparam_min as PerMetre, vpvs_factor,
} }

// The settings of `relocate_3d` alone.
settings! { GrowClust3DOptions { maxlink, nbeststa, torgdifmax, "shallowmode" => shallow } }

/// The default configuration: the crate's, but for finer travel-time tables.
fn default_config() -> Config {
    Config {
        tt_ddep: 0.5,
        tt_ddel: 1.0,
        ..Config::default()
    }
}

/// An enum setting given by the original's integer code.
macro_rules! code {
    ($t:ty) => {
        impl Setting for $t {
            fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
                let name = name.to_string();
                <$t>::from_code(i64::get(value, &name)?)
                    .map_err(|e| value_error(CheckError { name, ..e }))
            }
            fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                self.code().put(py)
            }
        }
    };
}
code!(Norm);
code!(SampleType);

/// The names of GrowClust3D's ``shallowmode``s.
const SHALLOW: &[(&str, ShallowMode)] = &[
    ("flat", ShallowMode::Flat),
    ("reflect", ShallowMode::Reflect),
    ("linear", ShallowMode::Linear),
    ("throw", ShallowMode::Error),
];

impl Setting for ShallowMode {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        ShallowMode::from_name(&String::get(value, name)?).map_err(value_error)
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        choice_name(self, SHALLOW).to_string().put(py)
    }
}

/// The configuration and, with `three_d`, the GrowClust3D options from the
/// keyword parameters (None values skipped; another name is
/// ``ValueError("<name>: unknown parameter")``), validated.
fn config(
    params: Option<&Bound<'_, PyDict>>,
    three_d: bool,
) -> PyResult<(Config, GrowClust3DOptions)> {
    let (mut c, mut o) = (default_config(), GrowClust3DOptions::default());
    apply_with(
        params,
        skip_none(
            |n| Config::NAMES.contains(&n) || (three_d && GrowClust3DOptions::NAMES.contains(&n)),
            |n, v| Ok(c.set(n, v)? || (three_d && o.set(n, v)?)),
        ),
        |n| bad(n, "unknown parameter"),
    )?;
    c.validate().map_err(value_error)?;
    o.validate().map_err(value_error)?;
    Ok((c, o))
}

/// Check the parameters of `relocate()` (or, with ``three_d``, of
/// `relocate_3d()`, which also takes the GrowClust3D options) without
/// any data: ``ValueError`` for an unknown name or a bad value
/// (``Config::validate`` and ``GrowClust3DOptions::validate``).
#[pyfunction]
#[pyo3(signature = (*, three_d=false, **params))]
fn check_params(three_d: bool, params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    config(params, three_d).map(drop)
}

/// Parse a GrowClust event list (the text of ``fin_evlist``) in format
/// ``fmt`` (``evlist_fmt``: 0 = evlist, 1 = phase-file event lines, 2 =
/// GrowClust catalog, 3 = HypoInverse-like). ``path`` names the file in
/// errors. Returns columns ``id`` (int64), ``time`` (s since 1970),
/// ``latitude``, ``longitude``, ``depth`` (m; km in the file) and
/// ``magnitude``.
#[pyfunction]
#[pyo3(signature = (text, fmt, path = "<event list>"))]
fn parse_event_list<'py>(
    py: Python<'py>,
    text: &str,
    fmt: i64,
    path: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let mut e = py
        .detach(|| seis_growclust::io::parse_event_list(text, fmt, path))
        .map_err(value_error)?;
    to_m(&mut e.depth);
    let out = Columns::new(py);
    out.put("id", e.id)?
        .put("time", e.time)?
        .put("latitude", e.lat)?
        .put("longitude", e.lon)?
        .put("depth", e.depth)?
        .put("magnitude", e.mag)?;
    Ok(out.into_dict())
}

/// Parse a GrowClust station list (``fin_stlist``) in format ``fmt``
/// (``stlist_fmt``: 0 = SEED channel lines, 1 = ``[net] sta lat lon``, 2 =
/// ``[net] sta lat lon elev``). Returns columns ``station`` (text, the
/// name GrowClust matches; a network code is not kept), ``latitude``,
/// ``longitude`` and ``elevation`` (m, 0 for formats 0 and 1).
#[pyfunction]
#[pyo3(signature = (text, fmt, path = "<station list>"))]
fn parse_station_list<'py>(
    py: Python<'py>,
    text: &str,
    fmt: i64,
    path: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let (st, [name]) = detach_serial(py, |u| {
        seis_growclust::io::parse_station_list(text, fmt, path).map(|mut st| {
            let name = u.take([&mut st.name]);
            (st, name)
        })
    })
    .map_err(value_error)?;
    let out = Columns::new(py);
    out.put_text("station", name)?
        .put("latitude", st.lat)?
        .put("longitude", st.lon)?
        .put("elevation", st.elev)?;
    Ok(out.into_dict())
}

/// Parse GrowClust differential times (``fin_xcordat``, text format):
/// ``# id1 id2 [otc]`` pair lines, each followed by ``sta dt rxcor phase``
/// lines. Returns columns ``id1``, ``id2`` (int64), ``station`` (text),
/// ``dt`` (s, as written), ``rxcor``, ``phase`` (0 = P, 1 = S, seis's
/// codes; phases other than S are P, as in the original) and ``otc`` (s,
/// the pair line's origin-time correction, 0 where it has none).
#[pyfunction]
#[pyo3(signature = (text, path = "<xcordata>"))]
fn parse_xcor<'py>(py: Python<'py>, text: &str, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let (x, [station]) = detach_serial(py, |u| {
        seis_growclust::io::parse_xcor(text, path).map(|mut x| {
            let station = u.take([&mut x.station]);
            (x, station)
        })
    })
    .map_err(value_error)?;
    let out = Columns::new(py);
    out.put("id1", x.id1)?
        .put("id2", x.id2)?
        .put_text("station", station)?
        .put("dt", x.dt)?
        .put("rxcor", x.rxcor)?
        .put("phase", x.phase)?
        .put("otc", x.otc)?;
    Ok(out.into_dict())
}

/// Parse a GrowClust velocity model (``fin_vzmdl``): one ``depth vp vs``
/// line per point (km, km/s in the file; Vs 0 means Vp / vpvs_factor).
/// Returns columns ``depth`` (m), ``vp`` and ``vs`` (m/s).
#[pyfunction]
#[pyo3(signature = (text, path = "<velocity model>"))]
fn parse_velocity_model<'py>(
    py: Python<'py>,
    text: &str,
    path: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let mut v = py
        .detach(|| seis_growclust::io::parse_velocity_model(text, path))
        .map_err(value_error)?;
    for c in [&mut v.depth, &mut v.vp, &mut v.vs] {
        to_m(c);
    }
    let out = Columns::new(py);
    out.put("depth", v.depth)?
        .put("vp", v.vp)?
        .put("vs", v.vs)?;
    Ok(out.into_dict())
}

/// Parse a GrowClust relocated catalog (the text of ``fout_cat``, e.g.
/// ``out.growclust_cat``; fixed columns). Returns columns ``time`` (s since
/// 1970), ``id``, ``latitude``, ``longitude``, ``depth`` (m),
/// ``magnitude``, ``qid`` (the event's 1-based serial number),
/// ``cluster``, ``cluster_size`` (the file's ``nbranch``), ``n_pairs``,
/// ``n_dt_p``, ``n_dt_s``, ``rms_p``, ``rms_s`` (s), ``mad_h``, ``mad_z``
/// (m), ``mad_t`` (s), ``latitude_cat``, ``longitude_cat`` and
/// ``depth_cat`` (m; the input catalog's location), as written but with
/// the file's km in m.
#[pyfunction]
#[pyo3(signature = (text, path = "<catalog>"))]
fn parse_catalog<'py>(py: Python<'py>, text: &str, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let mut c = py
        .detach(|| seis_growclust::io::parse_catalog(text, path))
        .map_err(value_error)?;
    for v in [&mut c.depth, &mut c.mad_h, &mut c.mad_z, &mut c.depth_cat] {
        to_m(v);
    }
    let out = Columns::new(py);
    out.put("time", c.time)?
        .put("id", c.id)?
        .put("latitude", c.lat)?
        .put("longitude", c.lon)?
        .put("depth", c.depth)?
        .put("magnitude", c.mag)?
        .put("qid", c.qid)?
        .put("cluster", c.cluster)?
        .put("cluster_size", c.cluster_size)?
        .put("n_pairs", c.n_pairs)?
        .put("n_dt_p", c.n_dt_p)?
        .put("n_dt_s", c.n_dt_s)?
        .put("rms_p", c.rms_p)?
        .put("rms_s", c.rms_s)?
        .put("mad_h", c.mad_h)?
        .put("mad_z", c.mad_z)?
        .put("mad_t", c.mad_t)?
        .put("latitude_cat", c.lat_cat)?
        .put("longitude_cat", c.lon_cat)?
        .put("depth_cat", c.depth_cat)?;
    Ok(out.into_dict())
}

/// Parse a GrowClust cluster file (the text of ``fout_clust``, e.g.
/// ``out.growclust_clust``). Returns a dict of two column dicts:
/// ``clusters``, one row per header (``cluster``, ``size``, centroid
/// ``latitude``, ``longitude``, ``depth`` (m) and ``time_offset`` (s)),
/// and ``members``, one row per event line (``cluster``, ``qid``, ``id``,
/// ``latitude``, ``longitude``, ``depth`` (m), ``x``, ``y``, ``z`` (m
/// from the centroid) and ``depth_cat`` (m)), as written but with the
/// file's km in m.
#[pyfunction]
#[pyo3(signature = (text, path = "<clusters>"))]
fn parse_clusters<'py>(py: Python<'py>, text: &str, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let c = py
        .detach(|| seis_growclust::io::parse_clusters(text, path))
        .map_err(value_error)?;
    let heads = Columns::new(py);
    let h = &c.clusters;
    heads
        .put("cluster", h.iter().map(|x| x.cluster).collect::<Vec<_>>())?
        .put("size", h.iter().map(|x| x.size).collect::<Vec<_>>())?
        .put("latitude", h.iter().map(|x| x.lat).collect::<Vec<_>>())?
        .put("longitude", h.iter().map(|x| x.lon).collect::<Vec<_>>())?
        .put("depth", h.iter().map(|x| m(x.depth)).collect::<Vec<_>>())?
        .put(
            "time_offset",
            h.iter().map(|x| x.time_offset).collect::<Vec<_>>(),
        )?;
    let members = Columns::new(py);
    let e = &c.members;
    members
        .put("cluster", e.iter().map(|x| x.cluster).collect::<Vec<_>>())?
        .put("qid", e.iter().map(|x| x.qid).collect::<Vec<_>>())?
        .put("id", e.iter().map(|x| x.id).collect::<Vec<_>>())?
        .put("latitude", e.iter().map(|x| x.lat).collect::<Vec<_>>())?
        .put("longitude", e.iter().map(|x| x.lon).collect::<Vec<_>>())?
        .put("depth", e.iter().map(|x| m(x.depth)).collect::<Vec<_>>())?
        .put("x", e.iter().map(|x| m(x.xyz[0])).collect::<Vec<_>>())?
        .put("y", e.iter().map(|x| m(x.xyz[1])).collect::<Vec<_>>())?
        .put("z", e.iter().map(|x| m(x.xyz[2])).collect::<Vec<_>>())?
        .put(
            "depth_cat",
            e.iter().map(|x| m(x.depth_cat)).collect::<Vec<_>>(),
        )?;
    let out = Columns::new(py);
    out.put_value("clusters", heads.into_dict())?
        .put_value("members", members.into_dict())?;
    Ok(out.into_dict())
}

/// `out` with every length but `datum_km` in m (the crate's are km).
fn to_metres(mut out: Output) -> Output {
    let e = &mut out.events;
    for v in [
        &mut e.depth,
        &mut e.x_km,
        &mut e.y_km,
        &mut e.z_km,
        &mut e.mad_h,
        &mut e.mad_z,
        &mut e.se_h,
        &mut e.se_z,
        &mut out.clusters.depth,
        &mut out.merges.ddep,
        &mut out.merges.distance,
    ] {
        to_m(v);
    }
    if let Some(b) = &mut out.bootstrap {
        to_m(&mut b.depth);
        to_m(&mut b.depth_mean);
    }
    out
}

/// The result dict of `out`, lengths in m.
fn into_dict<'py>(py: Python<'py>, out: Output, nq: usize) -> PyResult<Bound<'py, PyDict>> {
    let out = to_metres(out);
    let events = columns!(py, out.events;
        event_index, "latitude" => lat, "longitude" => lon, depth, time, time_offset,
        cluster, cluster_size, "x" => x_km, "y" => y_km, "z" => z_km, n_pairs, n_dt_p, n_dt_s, rms, rms_p, rms_s,
        mad_h, mad_z, mad_t, se_h, se_z, se_t,
    );
    let clusters = columns!(py, out.clusters;
        size, "latitude" => lat, "longitude" => lon, depth, time_offset,
    );
    let merges = columns!(py, out.merges;
        "event_1" => event1, "event_2" => event2, cluster, size1, size2, n_pairs, n_dt,
        "delta_latitude" => dlat,
        "delta_longitude" => dlon, "delta_depth" => ddep, distance, rms, rmed,
    );
    let mut s = out.summary;
    // The crate keeps the original's mean residuals, observed less predicted
    // t2 - t1 (its `tdif`, as its log prints them); of seis's t1 - t2 they
    // are the negatives (`0.0 -` keeps the 0 of no data positive, and a
    // NaN NaN).
    s.mean_res_p = 0.0 - s.mean_res_p;
    s.mean_res_s = 0.0 - s.mean_res_s;
    let summary = columns!(py, s;
        scalar n_events, scalar n_relocated, scalar n_pairs, scalar n_pairs_used,
        scalar n_dt_p, scalar n_dt_s, scalar rms_p, scalar rms_s, scalar mean_res_p,
        scalar mean_res_s,
    );
    summary.put(
        "n_clusters_min",
        s.n_clusters_min
            .iter()
            .map(|&n| n as i64)
            .collect::<Vec<i64>>(),
    )?;

    let result = Columns::new(py);
    result
        .put_value("events", events.into_dict())?
        .put_value("clusters", clusters.into_dict())?
        .put_value("merges", merges.into_dict())?
        .put_value("summary", summary.into_dict())?
        .put_value("datum", m(out.datum_km))?
        .put_value("warnings", out.warnings)?;
    match out.bootstrap {
        None => {
            result.put_value("bootstrap", py.None())?;
        }
        Some(b) => {
            let shape = (b.nboot, nq);
            let grid = |v: Vec<f64>| Array2::from_shape_vec(shape, v).expect("nboot x n_events");
            let igrid = |v: Vec<i64>| Array2::from_shape_vec(shape, v).expect("nboot x n_events");
            let d = Columns::new(py);
            d.put_array("latitude", grid(b.lat))?
                .put_array("longitude", grid(b.lon))?
                .put_array("depth", grid(b.depth))?
                .put_array("time_offset", grid(b.time_offset))?
                .put_array("cluster", igrid(b.cluster))?
                .put_array("cluster_size", igrid(b.cluster_size))?;
            columns!(into d, b;
                size_mean, size_min, size_max, "latitude_mean" => lat_mean,
                "longitude_mean" => lon_mean, depth_mean,
            );
            result.put_value("bootstrap", d.into_dict())?;
        }
    }
    Ok(result.into_dict())
}

/// The borrowed numpy inputs common to both entry points.
struct Arrays<'py> {
    time: PyReadonlyArray1<'py, f64>,
    latitude: PyReadonlyArray1<'py, f64>,
    longitude: PyReadonlyArray1<'py, f64>,
    depth: PyReadonlyArray1<'py, f64>,
    station_latitude: PyReadonlyArray1<'py, f64>,
    station_longitude: PyReadonlyArray1<'py, f64>,
    event_1: PyReadonlyArray1<'py, i64>,
    event_2: PyReadonlyArray1<'py, i64>,
    station: PyReadonlyArray1<'py, i64>,
    phase: PyReadonlyArray1<'py, i64>,
    dt: PyReadonlyArray1<'py, f64>,
    cc: PyReadonlyArray1<'py, f64>,
}

/// The borrowed event, station and differential-time arrays.
struct Inputs<'a> {
    events: Events<'a>,
    stations: Stations<'a>,
    dts: DiffTimes<'a>,
}

impl<'py> Arrays<'py> {
    /// The event depths in km (the input is m), the input's data address
    /// recorded in `a`.
    fn depth_km(&self, a: &mut Addresses) -> PyResult<Array1<f64>> {
        let depth = a.view(&self.depth, "depth")?;
        km_bounded("the number of events", depth, seis_growclust::MAX_EVENTS)
    }

    /// The views of the arrays, their data addresses recorded in `a`, with
    /// the event depths `depth` (km, [`Arrays::depth_km`]).
    fn inputs<'a>(&'a self, a: &mut Addresses, depth: ArrayView1<'a, f64>) -> PyResult<Inputs<'a>> {
        let lat = a.view(&self.station_latitude, "station_latitude")?;
        // (Elevations matter only to the crate's datum of the control file.)
        let elev = ArrayView1::from_shape(lat.len().strides(0), &[0.0]);
        Ok(Inputs {
            events: Events {
                time: a.view(&self.time, "time")?,
                lat: a.view(&self.latitude, "latitude")?,
                lon: a.view(&self.longitude, "longitude")?,
                depth,
            },
            stations: Stations {
                lat,
                lon: a.view(&self.station_longitude, "station_longitude")?,
                elev: elev.expect("one value, repeated"),
            },
            dts: DiffTimes {
                ev1: a.view(&self.event_1, "event_1")?,
                ev2: a.view(&self.event_2, "event_2")?,
                station: a.view(&self.station, "station")?,
                phase: a.view(&self.phase, "phase")?,
                dt: a.view(&self.dt, "dt")?,
                rxcor: a.view(&self.cc, "cc")?,
            },
        })
    }
}

/// Relocate events with differential times (GrowClust, the Fortran
/// algorithm).
///
/// Events: origin ``time`` (s, any epoch), ``latitude``, ``longitude``
/// (degrees) and ``depth`` (m below sea level). Stations:
/// ``station_latitude`` and ``station_longitude`` (degrees); GrowClust puts
/// them all at the ``datum``. Differential times, one row per observation:
/// event indices ``event_1`` and ``event_2``, station index ``station``,
/// ``phase`` (0 = P, 1 = S, seis's codes; the original's 1 and 2 are not
/// taken), ``dt`` (s, t1 - t2) and ``cc`` (the cross-correlation
/// coefficient, GrowClust's rxcor). The travel-time tables are built from
/// the points ``model_depth`` (m below the ``datum``), ``model_vp`` and
/// ``model_vs`` (m/s), to ``tt_dep1`` and ``tt_del1``. ``datum`` (m above
/// sea level) is the top of the model and moves no depth given or
/// returned.
///
/// Returns a dict with column dicts ``events`` (one row per input event;
/// lengths in m), ``clusters``, ``merges``, a ``summary``
/// dict (``mean_res_p`` and ``mean_res_s``: the mean observed less
/// predicted ``dt`` of the good P and S data, s, of every pair and 0
/// without any; GrowClust3D's of the pairs within one cluster and NaN
/// without any), ``bootstrap`` (None, or resampled locations of shape
/// ``(n_bootstrap, n_events)`` and per-event statistics), ``datum``,
/// ``warnings`` and ``settings`` (every parameter as resolved). Missing
/// values are NaN. With ``_debug_input_addresses``, also
/// ``_input_addresses``: the data address of each input array as Rust read
/// it.
#[pyfunction]
#[pyo3(signature = (
    time, latitude, longitude, depth, station_latitude, station_longitude, event_1, event_2,
    station, phase, dt, cc,
    *, model_depth, model_vp, model_vs, datum=0.0, _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn relocate<'py>(
    py: Python<'py>,
    time: PyReadonlyArray1<'py, f64>,
    latitude: PyReadonlyArray1<'py, f64>,
    longitude: PyReadonlyArray1<'py, f64>,
    depth: PyReadonlyArray1<'py, f64>,
    station_latitude: PyReadonlyArray1<'py, f64>,
    station_longitude: PyReadonlyArray1<'py, f64>,
    event_1: PyReadonlyArray1<'py, i64>,
    event_2: PyReadonlyArray1<'py, i64>,
    station: PyReadonlyArray1<'py, i64>,
    phase: PyReadonlyArray1<'py, i64>,
    dt: PyReadonlyArray1<'py, f64>,
    cc: PyReadonlyArray1<'py, f64>,
    model_depth: PyReadonlyArray1<'py, f64>,
    model_vp: PyReadonlyArray1<'py, f64>,
    model_vs: PyReadonlyArray1<'py, f64>,
    datum: f64,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (mut cfg, _) = config(params, false)?;
    cfg.datum = Datum::Km(km(datum));
    let arrays = Arrays {
        time,
        latitude,
        longitude,
        depth,
        station_latitude,
        station_longitude,
        event_1,
        event_2,
        station,
        phase,
        dt,
        cc,
    };
    let mut addresses = Addresses::new(_debug_input_addresses);
    let depth = arrays.depth_km(&mut addresses)?;
    let Inputs {
        events,
        stations,
        dts,
    } = arrays.inputs(&mut addresses, depth.view())?;
    let nq = events.len();
    let mut points = |a, name| {
        let n = seis_growclust::MAX_FINE_POINTS;
        km_bounded("the number of model points", addresses.view(a, name)?, n)
    };
    let (d, p, s) = (
        points(&model_depth, "model_depth")?,
        points(&model_vp, "model_vp")?,
        points(&model_vs, "model_vs")?,
    );
    let model = VelocityModel {
        depth: d.view(),
        vp: p.view(),
        vs: s.view(),
    };
    let out = detach(py, || {
        seis_growclust::relocate(&events, &stations, &dts, &model, &cfg)
    })?;
    let result = into_dict(py, out.map_err(value_error)?, nq)?;
    result.set_item("settings", dump(py, &cfg)?)?;
    addresses.attach(&result)?;
    Ok(result)
}

type GridSpec<'py> = (Grid3<'py>, GridKind, [f64; 3], [f64; 3]);

/// The grids of ``relocate_3d``: a list of ``(values, kind, origin,
/// spacing)`` tuples.
fn grid_arrays<'py>(grids: &Bound<'py, PyList>) -> PyResult<Vec<GridSpec<'py>>> {
    let mut out = Vec::with_capacity(grids.len());
    for (k, item) in grids.iter().enumerate() {
        let name = format!("grids[{k}]");
        let shape = || bad(&name, "expected (values, kind, origin, spacing)");
        let t = item.cast::<PyTuple>().map_err(|_| shape())?;
        if t.len() != 4 {
            return Err(shape());
        }
        let values = t.get_item(0)?;
        let array = Grid3::from_any(&values)
            .ok_or_else(|| bad(&name, "values must be a 3-D float64 or float32 array"))?;
        let kind = match t.get_item(1)?.extract::<String>().as_deref() {
            Ok("volume") => GridKind::Volume,
            Ok("distance") => GridKind::Distance,
            _ => return Err(bad(&name, "kind must be 'volume' or 'distance'")),
        };
        // m in, km for the crate
        let triple = |i: usize, what: &str| -> PyResult<[f64; 3]> {
            let v: (f64, f64, f64) = t
                .get_item(i)?
                .extract()
                .map_err(|_| bad(&name, format!("{what} must be three numbers")))?;
            Ok([km(v.0), km(v.1), km(v.2)])
        };
        out.push((array, kind, triple(2, "origin")?, triple(3, "spacing")?));
    }
    Ok(out)
}

/// The grid of each station (`n_stations` long, checked before anything is
/// allocated from the array's length).
fn grid_index(
    name: &str,
    a: &PyReadonlyArray1<'_, i64>,
    n_grids: usize,
    n_stations: usize,
) -> PyResult<Vec<Option<usize>>> {
    let v = view(a, name)?;
    seis_check::require_len(name, v.len(), n_stations).map_err(value_error)?;
    let rule = format!("must be -1 (none), or at least 0 and below the number of grids {n_grids}");
    let in_grids = |i: i64| usize::try_from(i).ok().filter(|&i| i < n_grids);
    seis_check::each(name, v, &rule, |&i| i == -1 || in_grids(i).is_some()).map_err(value_error)?;
    Ok(v.iter().map(|&i| in_grids(i)).collect())
}

/// Relocate events with differential times by the GrowClust3D algorithm
/// (Trugman et al., 2023): events and stations are projected with
/// ``projection`` (an ``seis._seis.common.Projection``, the shared
/// ``seis.core.proj.Projection``) and travel times come from ``grids``.
///
/// The event, station and differential-time arrays are those of
/// `relocate()` (depths in m below sea level; the grids define their
/// own vertical reference, so there is no datum). ``grids`` is a list of
/// ``(values, kind, origin, spacing)``: ``values`` a 3-D float64 or
/// float32 array of travel times (s), read in place; ``kind``
/// ``"volume"`` (axes x, y, depth in the projected frame) or
/// ``"distance"`` (shape ``(1, n_distance, n_depth)``, by distance from the
/// station); ``origin`` and ``spacing`` (m) of the three axes. ``p_grid``
/// and ``s_grid`` give the grid index of each station, -1 for none, which
/// no differential time may need. The parameters are those of
/// `relocate()` and ``maxlink``, ``nbeststa``, ``torgdifmax`` (s) and
/// ``shallowmode`` (``"flat"``, ``"reflect"``, ``"linear"`` or
/// ``"throw"``).
///
/// Returns the dict of `relocate()`. With ``_debug_input_addresses``,
/// also ``_input_addresses`` (the grids as ``"grids[k]"``).
#[pyfunction]
#[pyo3(signature = (
    time, latitude, longitude, depth, station_latitude, station_longitude, event_1, event_2,
    station, phase, dt, cc,
    *, projection, grids, p_grid, s_grid, _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn relocate_3d<'py>(
    py: Python<'py>,
    time: PyReadonlyArray1<'py, f64>,
    latitude: PyReadonlyArray1<'py, f64>,
    longitude: PyReadonlyArray1<'py, f64>,
    depth: PyReadonlyArray1<'py, f64>,
    station_latitude: PyReadonlyArray1<'py, f64>,
    station_longitude: PyReadonlyArray1<'py, f64>,
    event_1: PyReadonlyArray1<'py, i64>,
    event_2: PyReadonlyArray1<'py, i64>,
    station: PyReadonlyArray1<'py, i64>,
    phase: PyReadonlyArray1<'py, i64>,
    dt: PyReadonlyArray1<'py, f64>,
    cc: PyReadonlyArray1<'py, f64>,
    projection: PyRef<'py, PyProjection>,
    grids: Bound<'py, PyList>,
    p_grid: PyReadonlyArray1<'py, i64>,
    s_grid: PyReadonlyArray1<'py, i64>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (cfg, opts) = config(params, true)?;
    let arrays = Arrays {
        time,
        latitude,
        longitude,
        depth,
        station_latitude,
        station_longitude,
        event_1,
        event_2,
        station,
        phase,
        dt,
        cc,
    };
    let specs = grid_arrays(&grids)?;
    let mut addresses = Addresses::new(_debug_input_addresses);
    let depth = arrays.depth_km(&mut addresses)?;
    let Inputs {
        events,
        stations,
        dts,
    } = arrays.inputs(&mut addresses, depth.view())?;
    let mut station_grids = StationGrids::default();
    for (k, (a, kind, origin, spacing)) in specs.iter().enumerate() {
        let name = format!("grids[{k}]");
        station_grids.grids.push(TravelTimeGrid {
            values: a.values(&name, &mut addresses)?,
            kind: *kind,
            origin: *origin,
            spacing: *spacing,
        });
    }
    let nq = events.len();
    // The grid indices below are allocated per station.
    let ns = crate::common::limit(
        "the number of stations",
        stations.len(),
        seis_growclust::MAX_STATIONS,
    )?;
    let n = specs.len();
    station_grids.p = grid_index("p_grid", &p_grid, n, ns)?;
    station_grids.s = grid_index("s_grid", &s_grid, n, ns)?;
    let model = TravelTimeModel::Grids(&station_grids);
    let proj = &projection.inner;
    let out = detach(py, || {
        seis_growclust::relocate_3d(&events, &stations, &dts, model, proj, &cfg, &opts)
    })?;
    let result = into_dict(py, out.map_err(value_error)?, nq)?;
    let settings = dump(py, &cfg)?;
    opts.dump(&settings)?;
    result.set_item("settings", settings)?;
    addresses.attach(&result)?;
    Ok(result)
}

/// The defaults of every parameter. The ends of the travel-time tables are
/// None: the caller works them out from the events and stations.
fn defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = dump(py, &default_config())?;
    GrowClust3DOptions::default().dump(&d)?;
    d.set_item("tt_dep1", py.None())?;
    d.set_item("tt_del1", py.None())?;
    // the wrapper sets them by the network's width
    d.set_item("tt_ddep", py.None())?;
    d.set_item("tt_ddel", py.None())?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m;
        relocate, relocate_3d, check_params, parse_event_list,
        parse_station_list, parse_xcor, parse_velocity_model, parse_catalog, parse_clusters,
    );
    m.add("DEFAULTS", defaults(m.py())?)
}
