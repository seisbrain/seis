//! Bindings of the GrowClust rewrite (``seis._seis.growclust``).
//!
//! Inputs are borrowed numpy arrays (any strides that are whole multiples
//! of the item size); outputs are Rust vectors moved into numpy, and the
//! travel-time tables are lent to numpy from the table object. Algorithm
//! parameters are keyword arguments (``**params``): the fields of
//! ``seis_growclust::Config`` (and ``GrowClust3DOptions`` for
//! ``relocate_3d``); a parameter that is omitted or None takes the Rust
//! default, and ``check_params`` checks them without data. Invalid input,
//! unknown parameters included (``"<name>: unknown parameter"``), raises
//! ``ValueError``.
//!
//! Units: SI base units, as everywhere in seis: depths and distances in
//! m, positive down, below sea level (a ``datum``, m above sea level,
//! moves only the top of the velocity model); velocities in m/s; ray
//! parameters in s/m; times in s; angles in degrees. The crate works in
//! km: this module converts every length, velocity and ray parameter at
//! the boundary (`crate::common::units`), scalars as they are parsed and
//! arrays as they are read or filled.
//!
//! The relocations and the table builds run on seis's rayon pool
//! (``common::detach``). ``DEFAULTS`` holds every parameter's default,
//! named as the keywords.

use std::sync::Arc;

use numpy::ndarray::{Array1, Array2, ArrayView, ArrayView1, Dimension, aview1};
use numpy::{PyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use seis_check::CheckError;
use seis_growclust::{
    Config, Datum, DiffTimes, Events, GridKind, GrowClust3DOptions, Norm, Output, SampleType,
    ShallowMode, StationGrids, Stations, TdifFormat, TravelTimeGrid, TravelTimeModel,
    TravelTimeTables, VelocityModel, VzModelType,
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

// The parameters, the relocation's named as the fields of `Config` and the
// tables' as in the rest of seis, lengths in m and `min_ray_parameter` in
// s/m. `norm`, `samp_type`, `vzmodel_type` and
// `tdif_fmt` take the original's integer codes; `datum` is the elevation
// of the model top: ``"zero"`` (the default), ``"stations"`` (the mean
// elevation of the stations that the differential times use) or a value
// in m; event depths stay below elevation 0.
settings! { Config {
    "vp_vs_ratio" => vpvs_factor, "min_ray_parameter" => rayparam_min as PerMetre,
    "min_depth" => tt_dep0 as Metres, "max_depth" => tt_dep1 as Metres,
    "depth_spacing" => tt_ddep as Metres, "min_distance" => tt_del0 as Metres,
    "max_distance" => tt_del1 as Metres, "distance_spacing" => tt_ddel as Metres, rmin,
    delmax as Metres, rmsmax, rpsavgmin, rmincut, distmax as Metres, distmax2 as Metres,
    hshiftmax as Metres, vshiftmax as Metres, rmedmax, boxwid as Metres, tdifmax, ngoodmin,
    nboot, nbranch_min, nclustshiftmin, "n_iterations" => nit, norm, samp_type, vzmodel_type, tdif_fmt, p_only,
    seed, datum,
} }

// The GrowClust3D options of `relocate_3d`.
settings! { GrowClust3DOptions { maxlink, nbeststa, torgdifmax, shallow } }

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
code!(VzModelType);
code!(TdifFormat);

impl Setting for Datum {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        if let Ok(s) = value.cast::<PyString>() {
            return match s.to_str()? {
                "zero" => Ok(Datum::Zero),
                "stations" => Ok(Datum::MeanStationElevation),
                other => Err(bad(name, format!("unknown datum {other:?}"))),
            };
        }
        f64::get(value, name).map(|v| Datum::Km(km(v)))
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            Datum::Zero => "zero".to_string().put(py),
            Datum::MeanStationElevation => "stations".to_string().put(py),
            Datum::Km(d) => m(*d).put(py),
        }
    }
}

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
/// ``ValueError("<name>: unknown parameter")``), validated. With `tables`,
/// the grid parameters not given are the tables'.
fn config(
    params: Option<&Bound<'_, PyDict>>,
    three_d: bool,
    tables: Option<&Bound<'_, PyTables>>,
) -> PyResult<(Config, GrowClust3DOptions)> {
    let (mut c, mut o) = (Config::default(), GrowClust3DOptions::default());
    if let Some(t) = tables {
        t.get().1.set(&mut c);
    }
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
    config(params, three_d, None).map(drop)
}

/// Travel-time tables of a layered model (GrowClust VZFILLIN and DEPTABLE).
///
/// ``depth`` (m below the model top, or radius with ``vzmodel_type=2``),
/// ``vp`` and ``vs`` (m/s, 0 to use ``vp / vp_vs_ratio``) are points of
/// the model. The grid and ray-parameter cut come from the keyword
/// parameters (``min_depth``, ``max_depth``, ``depth_spacing``,
/// ``min_distance``, ``max_distance``, ``distance_spacing`` in m,
/// ``min_ray_parameter`` in s/m, ``vp_vs_ratio``, ``vzmodel_type``); other parameters are accepted and
/// ignored. ``grid`` gives the six grid parameters the tables were built
/// with.
#[pyclass(frozen, name = "TravelTimeTables", module = "seis._seis.growclust")]
struct PyTables(Arc<TravelTimeTables>, TableGrid, TableAxes);

/// The table axes and the interpolated model in m and m/s, lent to numpy
/// (the crate's tables are in km).
struct TableAxes {
    distance: Vec<f64>,
    depth: Vec<f64>,
    fine_depth: Vec<f64>,
    fine_vp: Vec<f64>,
    fine_vs: Vec<f64>,
}

impl TableAxes {
    fn of(t: &TravelTimeTables) -> Self {
        let metres = |v: &[f64]| v.iter().map(|&x| m(x)).collect();
        Self {
            distance: metres(&t.p.distance),
            depth: metres(&t.p.depth),
            fine_depth: metres(&t.fine_model.depth),
            fine_vp: metres(&t.fine_model.vp),
            fine_vs: metres(&t.fine_model.vs),
        }
    }
}

/// The grid parameters of a table build (GrowClust's TT_DEP0 to TT_DDEL, km
/// as the crate holds them), in the order of [`TableGrid::NAMES`].
#[derive(Clone, Copy)]
struct TableGrid([f64; 6]);

impl TableGrid {
    const NAMES: [&'static str; 6] = [
        "min_depth",
        "max_depth",
        "depth_spacing",
        "min_distance",
        "max_distance",
        "distance_spacing",
    ];

    fn of(c: &Config) -> Self {
        Self([
            c.tt_dep0, c.tt_dep1, c.tt_ddep, c.tt_del0, c.tt_del1, c.tt_ddel,
        ])
    }

    /// Put the grid into `c`, whose grid fields the relocation does not
    /// read, so that its resolved settings report the tables' grid.
    fn set(&self, c: &mut Config) {
        [
            c.tt_dep0, c.tt_dep1, c.tt_ddep, c.tt_del0, c.tt_del1, c.tt_ddel,
        ] = self.0;
    }

    /// ``ValueError`` for a grid parameter given in `params` (not None)
    /// that differs from the tables' (`given`: the parameters as parsed).
    fn check_given(&self, given: &Config, params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        let Some(params) = params else {
            return Ok(());
        };
        let given = Self::of(given);
        for (k, name) in Self::NAMES.iter().enumerate() {
            let set = params.get_item(name)?.is_some_and(|v| !v.is_none());
            if set && given.0[k] != self.0[k] {
                return Err(bad(
                    name,
                    format!(
                        "{:?} differs from the tables' {:?} (the tables fix the grid: build them \
                         with the grid parameters instead)",
                        m(given.0[k]),
                        m(self.0[k])
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// Lend ``array`` (owned by ``owner``'s tables) to numpy, read-only.
fn lend<'py, D: Dimension>(
    array: ArrayView<'_, f64, D>,
    owner: &Bound<'py, PyTables>,
) -> Bound<'py, PyArray<f64, D>> {
    // SAFETY: the tables live in an Arc held by ``owner``, which becomes
    // the array's base, and are never modified or reallocated.
    let out = unsafe { PyArray::borrow_from_array(&array, owner.clone().into_any()) };
    out.readwrite().make_nonwriteable();
    out
}

fn table_view(t: &seis_growclust::TravelTimeTable) -> ArrayView<'_, f64, numpy::ndarray::Ix2> {
    ArrayView::from_shape((t.n_del(), t.n_dep()), &t.time).expect("validated table shape")
}

#[pymethods]
impl PyTables {
    #[new]
    #[pyo3(signature = (depth, vp, vs, **params))]
    fn new(
        py: Python<'_>,
        depth: PyReadonlyArray1<'_, f64>,
        vp: PyReadonlyArray1<'_, f64>,
        vs: PyReadonlyArray1<'_, f64>,
        params: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let (cfg, _) = config(params, false, None)?;
        let n = seis_growclust::MAX_FINE_POINTS;
        let (depth, vp, vs) = (
            km_bounded("the number of model points", view(&depth, "depth")?, n)?,
            km_bounded("the number of model points", view(&vp, "vp")?, n)?,
            km_bounded("the number of model points", view(&vs, "vs")?, n)?,
        );
        let model = VelocityModel {
            depth: depth.view(),
            vp: vp.view(),
            vs: vs.view(),
        };
        let t = detach(py, || TravelTimeTables::build(&model, &cfg))?.map_err(value_error)?;
        let axes = TableAxes::of(&t);
        Ok(Self(Arc::new(t), TableGrid::of(&cfg), axes))
    }

    /// The grid parameters the tables were built with: a dict of
    /// ``min_depth``, ``max_depth``, ``depth_spacing``, ``min_distance``,
    /// ``max_distance`` and ``distance_spacing`` (m), as given (``depth`` and ``distance`` are the nodes).
    #[getter]
    fn grid<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (name, value) in TableGrid::NAMES.iter().zip(self.1.0) {
            d.set_item(name, m(value))?;
        }
        Ok(d)
    }

    /// Distances (m) of the table rows.
    #[getter]
    fn distance<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        lend(aview1(&slf.get().2.distance), slf)
    }

    /// Source depths (m) of the table columns.
    #[getter]
    fn depth<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        lend(aview1(&slf.get().2.depth), slf)
    }

    /// P travel times (s), shape ``(n_distances, n_depths)``; 0 where no
    /// first arrival passes the ray-parameter cut. Read-only, not copied.
    #[getter]
    fn p<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray2<f64>> {
        lend(table_view(&slf.get().0.p), slf)
    }

    /// S travel times (s), as ``p``.
    #[getter]
    fn s<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray2<f64>> {
        lend(table_view(&slf.get().0.s), slf)
    }

    /// The interpolated model: ``(depth, vp, vs)`` (m, m/s).
    #[getter]
    #[allow(clippy::type_complexity)]
    fn fine_model<'py>(
        slf: &Bound<'py, Self>,
    ) -> (
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    ) {
        let a = &slf.get().2;
        (
            lend(aview1(&a.fine_depth), slf),
            lend(aview1(&a.fine_vp), slf),
            lend(aview1(&a.fine_vs), slf),
        )
    }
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
    station_elevation: PyReadonlyArray1<'py, f64>,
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
        Ok(Inputs {
            events: Events {
                time: a.view(&self.time, "time")?,
                lat: a.view(&self.latitude, "latitude")?,
                lon: a.view(&self.longitude, "longitude")?,
                depth,
            },
            stations: Stations {
                lat: a.view(&self.station_latitude, "station_latitude")?,
                lon: a.view(&self.station_longitude, "station_longitude")?,
                elev: a.view(&self.station_elevation, "station_elevation")?,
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
/// (degrees) and ``depth`` (m below sea level; a ``datum`` moves only the
/// top of the velocity model, never the depths given or returned).
/// Stations: ``station_latitude``, ``station_longitude`` (degrees) and
/// ``station_elevation`` (m; only used with ``datum="stations"``).
/// Differential times, one row per observation: event indices ``event_1``
/// and ``event_2``, station index ``station``, ``phase`` (0 = P, 1 = S,
/// seis's codes; the original's 1 and 2 are not taken), ``dt`` (s, t1 - t2
/// with the default ``tdif_fmt=12``) and ``cc`` (the cross-correlation
/// coefficient, GrowClust's rxcor, which ``rmin``, ``rpsavgmin`` and
/// ``rmincut`` select on). The travel-time tables come from ``tables``
/// (a ``TravelTimeTables``, whose grid is fixed: a grid parameter given
/// with it must equal the tables' ``grid``) or are built from
/// ``model_depth`` (m), ``model_vp`` and ``model_vs`` (m/s) on the grid
/// of the parameters.
///
/// Returns a dict with column dicts ``events`` (one row per input event;
/// lengths in m), ``clusters``, ``merges``, a ``summary``
/// dict (``mean_res_p`` and ``mean_res_s``: the mean observed less
/// predicted ``dt`` of the good P and S data, s, of every pair and 0
/// without any; GrowClust3D's of the pairs within one cluster and NaN
/// without any), ``bootstrap`` (None, or resampled locations of shape
/// ``(nboot, n_events)`` and per-event statistics), ``datum``,
/// ``warnings`` and ``settings`` (every parameter as resolved, named as the
/// keywords; the grid parameters are those of the tables used). Missing values are NaN. With ``_debug_input_addresses``,
/// also ``_input_addresses``: the data address of each input array as Rust
/// read it.
#[pyfunction]
#[pyo3(signature = (
    time, latitude, longitude, depth, station_latitude, station_longitude, station_elevation,
    event_1, event_2, station, phase, dt, cc,
    *, tables=None, model_depth=None, model_vp=None, model_vs=None,
    _debug_input_addresses=false, **params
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
    station_elevation: PyReadonlyArray1<'py, f64>,
    event_1: PyReadonlyArray1<'py, i64>,
    event_2: PyReadonlyArray1<'py, i64>,
    station: PyReadonlyArray1<'py, i64>,
    phase: PyReadonlyArray1<'py, i64>,
    dt: PyReadonlyArray1<'py, f64>,
    cc: PyReadonlyArray1<'py, f64>,
    tables: Option<Bound<'py, PyTables>>,
    model_depth: Option<PyReadonlyArray1<'py, f64>>,
    model_vp: Option<PyReadonlyArray1<'py, f64>>,
    model_vs: Option<PyReadonlyArray1<'py, f64>>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (mut cfg, _) = config(params, false, tables.as_ref())?;
    let arrays = Arrays {
        time,
        latitude,
        longitude,
        depth,
        station_latitude,
        station_longitude,
        station_elevation,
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
    let out = match (&tables, &model_depth, &model_vp, &model_vs) {
        (Some(t), None, None, None) => {
            t.get().1.check_given(&cfg, params)?;
            t.get().1.set(&mut cfg);
            let t = Arc::clone(&t.get().0);
            detach(py, || {
                seis_growclust::relocate_with_tables(&events, &stations, &dts, &t, &cfg)
            })?
        }
        (None, Some(d), Some(p), Some(s)) => {
            let n = seis_growclust::MAX_FINE_POINTS;
            let (d, p, s) = (
                km_bounded(
                    "the number of model points",
                    addresses.view(d, "model_depth")?,
                    n,
                )?,
                km_bounded(
                    "the number of model points",
                    addresses.view(p, "model_vp")?,
                    n,
                )?,
                km_bounded(
                    "the number of model points",
                    addresses.view(s, "model_vs")?,
                    n,
                )?,
            );
            let model = VelocityModel {
                depth: d.view(),
                vp: p.view(),
                vs: s.view(),
            };
            detach(py, || {
                seis_growclust::relocate(&events, &stations, &dts, &model, &cfg)
            })?
        }
        _ => {
            return Err(value_error(
                "give either tables, or model_depth, model_vp and model_vs",
            ));
        }
    };
    let result = into_dict(py, out.map_err(value_error)?, nq)?;
    result.set_item("settings", settings(py, &cfg, None)?)?;
    addresses.attach(&result)?;
    Ok(result)
}

/// The resolved settings of a run, named as the keyword parameters, so
/// callers (and tests) can see what reached the relocation.
fn settings<'py>(
    py: Python<'py>,
    c: &Config,
    opts: Option<&GrowClust3DOptions>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = dump(py, c)?;
    if let Some(o) = opts {
        o.dump(&d)?;
    }
    Ok(d)
}

type GridSpec<'py> = (Grid3<'py>, GridKind, [f64; 3], [f64; 3], f64);

/// The grids of ``relocate_3d``: a list of ``(values, kind, origin,
/// spacing, scale)`` tuples.
fn grid_arrays<'py>(grids: &Bound<'py, PyList>) -> PyResult<Vec<GridSpec<'py>>> {
    let mut out = Vec::with_capacity(grids.len());
    for (k, item) in grids.iter().enumerate() {
        let name = format!("grids[{k}]");
        let shape = || bad(&name, "expected (values, kind, origin, spacing, scale)");
        let t = item.cast::<PyTuple>().map_err(|_| shape())?;
        if t.len() != 5 {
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
        let scale: f64 = t
            .get_item(4)?
            .extract()
            .map_err(|_| bad(&name, "scale must be a number"))?;
        out.push((
            array,
            kind,
            triple(2, "origin")?,
            triple(3, "spacing")?,
            scale,
        ));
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
/// ``seis.core.proj.Projection``) and travel times come either from
/// ``tables`` (1-D, by epicentral distance) or from ``grids``.
///
/// The event, station and differential-time arrays are those of
/// `relocate()` (depths in m below sea level; the grids define their
/// own vertical reference, so there is no datum). ``grids`` is a list of
/// ``(values, kind, origin, spacing, scale)``: ``values`` a 3-D float64 or
/// float32 array of travel times (s), read in place; ``kind``
/// ``"volume"`` (axes x, y, depth in the projected frame) or
/// ``"distance"`` (shape ``(1, n_distance, n_depth)``, by distance from the
/// station); ``origin`` and ``spacing`` (m) of the three axes; ``scale`` a
/// factor applied to the values. ``p_grid`` and ``s_grid`` give the grid
/// index of each station (-1 for none; a missing phase uses the other
/// phase's grid scaled by ``vpvs_factor``). ``maxlink``, ``nbeststa``,
/// ``torgdifmax`` (s) and ``shallow`` (``"flat"``, ``"reflect"``,
/// ``"linear"`` or ``"throw"``) are the GrowClust3D options; other
/// keyword parameters are those of `relocate()`.
///
/// Returns the dict of `relocate()`. With ``_debug_input_addresses``,
/// also ``_input_addresses`` (the grids as ``"grids[k]"``).
#[pyfunction]
#[pyo3(signature = (
    time, latitude, longitude, depth, station_latitude, station_longitude, station_elevation,
    event_1, event_2, station, phase, dt, cc,
    *, projection, tables=None, grids=None, p_grid=None, s_grid=None,
    _debug_input_addresses=false, **params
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
    station_elevation: PyReadonlyArray1<'py, f64>,
    event_1: PyReadonlyArray1<'py, i64>,
    event_2: PyReadonlyArray1<'py, i64>,
    station: PyReadonlyArray1<'py, i64>,
    phase: PyReadonlyArray1<'py, i64>,
    dt: PyReadonlyArray1<'py, f64>,
    cc: PyReadonlyArray1<'py, f64>,
    projection: PyRef<'py, PyProjection>,
    tables: Option<Bound<'py, PyTables>>,
    grids: Option<Bound<'py, PyList>>,
    p_grid: Option<PyReadonlyArray1<'py, i64>>,
    s_grid: Option<PyReadonlyArray1<'py, i64>>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (mut cfg, opts) = config(params, true, tables.as_ref())?;
    let arrays = Arrays {
        time,
        latitude,
        longitude,
        depth,
        station_latitude,
        station_longitude,
        station_elevation,
        event_1,
        event_2,
        station,
        phase,
        dt,
        cc,
    };
    let specs = match &grids {
        Some(g) => grid_arrays(g)?,
        None => Vec::new(),
    };
    let mut addresses = Addresses::new(_debug_input_addresses);
    let depth = arrays.depth_km(&mut addresses)?;
    let Inputs {
        events,
        stations,
        dts,
    } = arrays.inputs(&mut addresses, depth.view())?;
    let mut station_grids = StationGrids::default();
    for (k, (a, kind, origin, spacing, scale)) in specs.iter().enumerate() {
        let name = format!("grids[{k}]");
        station_grids.grids.push(TravelTimeGrid {
            values: a.values(&name, &mut addresses)?,
            kind: *kind,
            origin: *origin,
            spacing: *spacing,
            scale: *scale,
        });
    }
    let nq = events.len();
    // The grid indices below are allocated per station.
    let ns = crate::common::limit(
        "the number of stations",
        stations.len(),
        seis_growclust::MAX_STATIONS,
    )?;
    let table_arc;
    let model = match (&tables, &grids) {
        (Some(t), None) => {
            if p_grid.is_some() || s_grid.is_some() {
                return Err(value_error("p_grid and s_grid need grids"));
            }
            t.get().1.check_given(&cfg, params)?;
            t.get().1.set(&mut cfg);
            table_arc = Arc::clone(&t.get().0);
            TravelTimeModel::Tables(&table_arc)
        }
        (None, Some(_)) => {
            let n = station_grids.grids.len();
            station_grids.p = match &p_grid {
                Some(a) => grid_index("p_grid", a, n, ns)?,
                None => vec![None; ns],
            };
            station_grids.s = match &s_grid {
                Some(a) => grid_index("s_grid", a, n, ns)?,
                None => vec![None; ns],
            };
            TravelTimeModel::Grids(&station_grids)
        }
        _ => return Err(value_error("give either tables or grids")),
    };
    let proj = &projection.inner;
    let out = detach(py, || {
        seis_growclust::relocate_3d(&events, &stations, &dts, model, proj, &cfg, &opts)
    })?;
    let result = into_dict(py, out.map_err(value_error)?, nq)?;
    result.set_item("settings", settings(py, &cfg, Some(&opts))?)?;
    addresses.attach(&result)?;
    Ok(result)
}

/// The defaults of every parameter, named as the keywords (the resolved
/// ``settings`` of a run with none given, plus the GrowClust3D options).
fn defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    settings(py, &Config::default(), Some(&GrowClust3DOptions::default()))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTables>()?;
    functions!(m;
        relocate, relocate_3d, check_params, parse_event_list,
        parse_station_list, parse_xcor, parse_velocity_model, parse_catalog, parse_clusters,
    );
    m.add("DEFAULTS", defaults(m.py())?)?;
    // The largest inputs of a call (``seis.locate.growclust.LIMITS``).
    let limits = PyDict::new(m.py());
    limits.set_item("max_events", seis_growclust::MAX_EVENTS)?;
    limits.set_item("max_stations", seis_growclust::MAX_STATIONS)?;
    limits.set_item("max_diff_times", seis_growclust::MAX_DIFF_TIMES)?;
    limits.set_item("max_boot_values", seis_growclust::MAX_BOOT_VALUES)?;
    m.add("LIMITS", limits)?;
    Ok(())
}
