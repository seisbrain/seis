//! Bindings of the GrowClust rewrite (``aseis._aseis.growclust``).
//!
//! Inputs are borrowed numpy arrays (any strides that are whole multiples
//! of the item size); outputs are Rust vectors moved into numpy, and the
//! travel-time tables are lent to numpy from the table object. Algorithm
//! parameters are keyword arguments (``**params``) named as the fields of
//! ``aseis_growclust::Config`` (and ``GrowClust3DOptions`` for
//! ``relocate_3d``); a parameter that is omitted or None takes the Rust
//! default, and ``check_params`` checks them without data. Invalid input,
//! unknown parameters included (``"<name>: unknown parameter"``), raises
//! ``ValueError``.
//!
//! Units: depths and distances in km, positive down, below sea level (a
//! ``datum`` moves only the top of the velocity model); station elevations
//! in m; times in s; angles in degrees.
//!
//! The relocations and the table builds run on aseis's rayon pool
//! (``common::detach``). ``DEFAULTS`` holds every parameter's default,
//! named as the keywords.

use std::sync::Arc;

use aseis_growclust::{
    Config, Datum, DiffTimes, Ellipsoid, Events, GridKind, GridValues, GrowClust3DOptions, Norm,
    Output, Projection, ProjectionKind, SampleType, ShallowMode, StationGrids, Stations,
    TdifFormat, TravelTimeGrid, TravelTimeModel, TravelTimeTables, VelocityModel, VzModelType,
};
use numpy::ndarray::{Array2, ArrayView, ArrayView1, Dimension, aview1};
use numpy::{
    IntoPyArray, PyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray3,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use crate::common::settings::{Setting, Settings, apply_with, choice_name, dump, skip_none};
use crate::common::{
    Addresses, Columns, MAX_ROWS, columns, detach, functions, rows_checked, settings, value_error,
    view,
};

/// ``ValueError("<name>: <why>")``.
fn bad(name: &str, why: impl std::fmt::Display) -> PyErr {
    value_error(format!("{name}: {why}"))
}

// The parameters, named as the fields of `Config`. `norm`, `samp_type`,
// `vzmodel_type` and `tdif_fmt` take the original's integer codes;
// `datum` is the elevation of the model top: ``"zero"`` (the default),
// ``"stations"`` (the mean elevation of the stations that the differential
// times use) or a value in km; event depths stay below elevation 0.
settings! { Config {
    vpvs_factor, rayparam_min, tt_dep0, tt_dep1, tt_ddep, tt_del0, tt_del1, tt_ddel, rmin,
    delmax, rmsmax, rpsavgmin, rmincut, distmax, distmax2, hshiftmax, vshiftmax, rmedmax,
    boxwid, tdifmax, ngoodmin, nboot, nbranch_min, nclustshiftmin, nit, norm, samp_type,
    vzmodel_type, tdif_fmt, p_only, seed, datum,
} }

// The GrowClust3D options of `relocate_3d`.
settings! { GrowClust3DOptions { maxlink, nbeststa, torgdifmax, shallow } }

/// An enum setting given by the original's integer code.
macro_rules! code {
    ($t:ty) => {
        impl Setting for $t {
            fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
                <$t>::from_code(i64::get(value, name)?).map_err(|e| bad(name, e))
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
        f64::get(value, name).map(Datum::Km)
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            Datum::Zero => "zero".to_string().put(py),
            Datum::MeanStationElevation => "stations".to_string().put(py),
            Datum::Km(km) => km.put(py),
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
/// ``ValueError("<name>: unknown parameter")``), validated.
fn config(
    params: Option<&Bound<'_, PyDict>>,
    three_d: bool,
) -> PyResult<(Config, GrowClust3DOptions)> {
    let (mut c, mut o) = (Config::default(), GrowClust3DOptions::default());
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

/// Check the parameters of :func:`relocate` (or, with ``three_d``, of
/// :func:`relocate_3d`, which also takes the GrowClust3D options) without
/// any data: ``ValueError`` for an unknown name or a bad value
/// (``Config::validate`` and ``GrowClust3DOptions::validate``).
#[pyfunction]
#[pyo3(signature = (*, three_d=false, **params))]
fn check_params(three_d: bool, params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    config(params, three_d).map(drop)
}

/// Travel-time tables of a layered model (GrowClust VZFILLIN and DEPTABLE).
///
/// ``depth`` (km below the model top, or radius with ``vzmodel_type=2``),
/// ``vp`` and ``vs`` (km/s, 0 to use ``vp / vpvs_factor``) are points of
/// the model. The grid and ray-parameter cut come from the keyword
/// parameters (``tt_dep0``, ``tt_dep1``, ``tt_ddep``, ``tt_del0``,
/// ``tt_del1``, ``tt_ddel`` in km, ``rayparam_min``, ``vpvs_factor``,
/// ``vzmodel_type``); other parameters are accepted and ignored.
#[pyclass(frozen, name = "TravelTimeTables", module = "aseis._aseis.growclust")]
struct PyTables(Arc<TravelTimeTables>);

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

fn table_view(t: &aseis_growclust::TravelTimeTable) -> ArrayView<'_, f64, numpy::ndarray::Ix2> {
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
        let (cfg, _) = config(params, false)?;
        let model = VelocityModel {
            depth: view(&depth, "depth")?,
            vp: view(&vp, "vp")?,
            vs: view(&vs, "vs")?,
        };
        let t = detach(py, || TravelTimeTables::build(&model, &cfg))?.map_err(value_error)?;
        Ok(Self(Arc::new(t)))
    }

    /// Distances (km) of the table rows.
    #[getter]
    fn distance<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        lend(aview1(&slf.get().0.p.distance), slf)
    }

    /// Source depths (km) of the table columns.
    #[getter]
    fn depth<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        lend(aview1(&slf.get().0.p.depth), slf)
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

    /// The interpolated model: ``(depth, vp, vs)`` (km, km/s).
    #[getter]
    #[allow(clippy::type_complexity)]
    fn fine_model<'py>(
        slf: &Bound<'py, Self>,
    ) -> (
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    ) {
        let m = &slf.get().0.fine_model;
        (
            lend(aview1(&m.depth), slf),
            lend(aview1(&m.vp), slf),
            lend(aview1(&m.vs), slf),
        )
    }
}

/// A map projection of GrowClust3D: ``kind`` is ``"tmerc"``, ``"aeqd"``,
/// ``"merc"`` or ``"lcc"`` (with ``parallels=(lat1, lat2)``) on the named
/// ``ellipsoid`` (``"WGS84"``, ``"GRS80"``, ``"clrk66"``, ... as in PROJ),
/// about the origin (``latitude``, ``longitude``, degrees; for ``merc`` the
/// latitude of true scale), followed by a rotation of the axes by
/// ``rotation`` degrees. Coordinates are x (east) and y (north) in km.
/// ``tmerc`` also takes the ``scale`` on the central meridian and a
/// ``false_easting`` (km) added to x before the rotation; points more than
/// about 150 degrees of arc from its central meridian are outside its
/// domain and project to infinity, as in PROJ.
#[pyclass(frozen, name = "Projection", module = "aseis._aseis.growclust")]
struct PyProjection {
    projection: Projection,
    kind: String,
    ellipsoid: String,
    parallels: Option<(f64, f64)>,
}

#[pymethods]
impl PyProjection {
    #[new]
    #[pyo3(signature = (
        kind, ellipsoid, latitude, longitude, rotation=0.0, parallels=None, *,
        scale=1.0, false_easting=0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        kind: &str,
        ellipsoid: &str,
        latitude: f64,
        longitude: f64,
        rotation: f64,
        parallels: Option<(f64, f64)>,
        scale: f64,
        false_easting: f64,
    ) -> PyResult<Self> {
        let mut projection =
            Projection::from_names(kind, ellipsoid, latitude, longitude, rotation, parallels)
                .map_err(value_error)?;
        if scale != 1.0 || false_easting != 0.0 {
            projection = projection
                .with_scale_and_false_easting(scale, false_easting)
                .map_err(value_error)?;
        }
        Ok(Self {
            projection,
            kind: kind.to_string(),
            ellipsoid: ellipsoid.to_string(),
            parallels: parallels.filter(|_| kind == "lcc"),
        })
    }

    /// The projection of a NonLinLoc ``TRANSFORM`` (names as in grid
    /// headers, e.g. ``"TRANS_MERC"`` and ``"WGS-84"``; ``false_easting``
    /// in km). NonLinLoc's ``AZIMUTHAL_EQUIDIST`` (spherical, unlike PROJ's
    /// ``aeqd``), ``SIMPLE`` and ``SDC`` have no equivalent here.
    #[staticmethod]
    #[pyo3(signature = (
        projection, ellipsoid, latitude, longitude, rotation=0.0, parallels=None, *,
        scale=1.0, false_easting=0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_nll(
        projection: &str,
        ellipsoid: &str,
        latitude: f64,
        longitude: f64,
        rotation: f64,
        parallels: Option<(f64, f64)>,
        scale: f64,
        false_easting: f64,
    ) -> PyResult<Self> {
        let kind = ProjectionKind::name_from_nll(projection).ok_or_else(|| {
            let why = match projection {
                "AZIMUTHAL_EQUIDIST" => {
                    "is NonLinLoc's spherical azimuthal equidistant projection, which \
                     differs from PROJ's ellipsoidal aeqd by about 0.3 % of the distance \
                     from the origin; it is not supported until aseis has a shared \
                     projection module"
                }
                "SIMPLE" | "SDC" => {
                    "is a NonLinLoc flat-Earth transform with no PROJ equivalent; it is \
                     not supported until aseis has a shared projection module"
                }
                _ => "has no GrowClust3D equivalent",
            };
            let workaround = if matches!(projection, "AZIMUTHAL_EQUIDIST" | "SIMPLE" | "SDC") {
                ". A 2-D (TIME2D) grid, whose times depend only on the distance from \
                 the station, can still be used: wrap its values as \
                 TravelTimeGrid(data, origin, spacing, kind=\"distance\") without a \
                 projection and give relocate an explicit projection=. 3-D (TIME) \
                 grids in these frames cannot"
            } else {
                ""
            };
            bad("projection", format!("{projection:?} {why}{workaround}"))
        })?;
        let ell = Ellipsoid::name_from_nll(ellipsoid).ok_or_else(|| {
            bad(
                "ellipsoid",
                format!("unknown NonLinLoc ellipsoid {ellipsoid:?}"),
            )
        })?;
        Self::new(
            kind,
            ell,
            latitude,
            longitude,
            rotation,
            parallels,
            scale,
            false_easting,
        )
    }

    /// Scale factor on the central meridian (``tmerc``; else 1).
    #[getter]
    fn scale(&self) -> f64 {
        self.projection.scale_and_false_easting().0
    }

    /// False easting (km).
    #[getter]
    fn false_easting(&self) -> f64 {
        self.projection.scale_and_false_easting().1
    }

    #[getter]
    fn kind(&self) -> &str {
        &self.kind
    }

    #[getter]
    fn ellipsoid(&self) -> &str {
        &self.ellipsoid
    }

    #[getter]
    fn latitude(&self) -> f64 {
        self.projection.origin().0
    }

    #[getter]
    fn longitude(&self) -> f64 {
        self.projection.origin().1
    }

    #[getter]
    fn rotation(&self) -> f64 {
        self.projection.origin().2
    }

    #[getter]
    fn parallels(&self) -> Option<(f64, f64)> {
        self.parallels
    }

    /// Project ``latitude`` and ``longitude`` (degrees) to ``(x, y)`` (km).
    #[allow(clippy::type_complexity)]
    fn forward<'py>(
        &self,
        py: Python<'py>,
        latitude: PyReadonlyArray1<'py, f64>,
        longitude: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let (a, b) = (view(&latitude, "latitude")?, view(&longitude, "longitude")?);
        self.map(py, a, b, |u, v| self.projection.forward(u, v))
    }

    /// Inverse of :meth:`forward`: ``(latitude, longitude)`` (degrees) of
    /// ``x`` and ``y`` (km).
    #[allow(clippy::type_complexity)]
    fn inverse<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let (a, b) = (view(&x, "x")?, view(&y, "y")?);
        self.map(py, a, b, |u, v| self.projection.inverse(u, v))
    }

    fn __repr__(&self) -> String {
        let (lat, lon, rot) = self.projection.origin();
        let (k0, fe) = self.projection.scale_and_false_easting();
        format!(
            "Projection({:?}, {:?}, latitude={lat}, longitude={lon}, rotation={rot}, \
             parallels={:?}, scale={k0}, false_easting={fe})",
            self.kind, self.ellipsoid, self.parallels
        )
    }
}

impl PyProjection {
    #[allow(clippy::type_complexity)]
    /// `f` of each pair of `a` and `b` (the same length; at most
    /// ``common.MAX_ROWS`` pairs when both are broadcast, any number
    /// otherwise), without the GIL. Sequential: one point is cheap.
    fn map<'py>(
        &self,
        py: Python<'py>,
        a: ArrayView1<'_, f64>,
        b: ArrayView1<'_, f64>,
        f: impl Fn(f64, f64) -> (f64, f64) + Sync,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        rows_checked(
            &[("first coordinate", &a), ("second coordinate", &b)],
            MAX_ROWS,
        )?;
        let (u, v): (Vec<f64>, Vec<f64>) =
            py.detach(|| a.iter().zip(&b).map(|(&x, &y)| f(x, y)).unzip());
        Ok((u.into_pyarray(py), v.into_pyarray(py)))
    }
}

/// Parse a GrowClust event list (the text of ``fin_evlist``) in format
/// ``fmt`` (``evlist_fmt``: 0 = evlist, 1 = phase-file event lines, 2 =
/// GrowClust catalog, 3 = HypoInverse-like). ``path`` names the file in
/// errors. Returns columns ``id`` (int64), ``time`` (s since 1970),
/// ``latitude``, ``longitude``, ``depth`` (km, as written) and
/// ``magnitude``.
#[pyfunction]
#[pyo3(signature = (text, fmt, path = "<event list>"))]
fn parse_event_list<'py>(
    py: Python<'py>,
    text: &str,
    fmt: i64,
    path: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let e = py
        .detach(|| aseis_growclust::io::parse_event_list(text, fmt, path))
        .map_err(value_error)?;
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
    let st = py
        .detach(|| aseis_growclust::io::parse_station_list(text, fmt, path))
        .map_err(value_error)?;
    let out = Columns::new(py);
    out.put_str("station", &st.name)?
        .put("latitude", st.lat)?
        .put("longitude", st.lon)?
        .put("elevation", st.elev)?;
    Ok(out.into_dict())
}

/// Parse GrowClust differential times (``fin_xcordat``, text format):
/// ``# id1 id2 [otc]`` pair lines, each followed by ``sta dt rxcor phase``
/// lines. Returns columns ``id1``, ``id2`` (int64), ``station`` (text),
/// ``dt`` (s, as written), ``rxcor`` and ``phase`` (1 = P, 2 = S; phases
/// other than S are P, as in the original).
#[pyfunction]
#[pyo3(signature = (text, path = "<xcordata>"))]
fn parse_xcor<'py>(py: Python<'py>, text: &str, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let x = py
        .detach(|| aseis_growclust::io::parse_xcor(text, path))
        .map_err(value_error)?;
    let out = Columns::new(py);
    out.put("id1", x.id1)?
        .put("id2", x.id2)?
        .put_str("station", &x.station)?
        .put("dt", x.dt)?
        .put("rxcor", x.rxcor)?
        .put("phase", x.phase)?;
    Ok(out.into_dict())
}

/// Parse a GrowClust velocity model (``fin_vzmdl``): one ``depth vp vs``
/// line per point (km, km/s; Vs 0 means Vp / vpvs_factor). Returns
/// columns ``depth``, ``vp`` and ``vs`` as written.
#[pyfunction]
#[pyo3(signature = (text, path = "<velocity model>"))]
fn parse_velocity_model<'py>(
    py: Python<'py>,
    text: &str,
    path: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let m = py
        .detach(|| aseis_growclust::io::parse_velocity_model(text, path))
        .map_err(value_error)?;
    let out = Columns::new(py);
    out.put("depth", m.depth)?
        .put("vp", m.vp)?
        .put("vs", m.vs)?;
    Ok(out.into_dict())
}

/// Parse a NonLinLoc grid header (``*.hdr``). Returns a dict with ``n``
/// (nx, ny, nz), ``origin`` and ``spacing`` (km), ``grid_type``,
/// ``data_type``, ``station`` (None or ``(name, x, y, z)``, km) and
/// ``transform`` (None or a dict with ``projection``, ``ellipsoid``,
/// ``latitude``, ``longitude``, ``rotation``, ``parallels``, ``scale`` and
/// ``false_easting`` in km).
#[pyfunction]
fn parse_nll_header<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let h = aseis_growclust::parse_nll_header(text, "<header>").map_err(value_error)?;
    let d = PyDict::new(py);
    d.set_item("n", (h.n[0], h.n[1], h.n[2]))?;
    d.set_item("origin", (h.origin[0], h.origin[1], h.origin[2]))?;
    d.set_item("spacing", (h.spacing[0], h.spacing[1], h.spacing[2]))?;
    d.set_item("grid_type", h.grid_type)?;
    d.set_item("data_type", h.data_type)?;
    match h.station {
        None => d.set_item("station", py.None())?,
        Some((name, p)) => d.set_item("station", (name, p[0], p[1], p[2]))?,
    }
    match h.transform {
        None => d.set_item("transform", py.None())?,
        Some(t) => {
            let td = PyDict::new(py);
            td.set_item("projection", t.projection)?;
            td.set_item("ellipsoid", t.ellipsoid)?;
            td.set_item("latitude", t.lat0)?;
            td.set_item("longitude", t.lon0)?;
            td.set_item("rotation", t.rotation)?;
            td.set_item("parallels", t.parallels)?;
            td.set_item("scale", t.scale_factor)?;
            td.set_item("false_easting", t.false_easting_km)?;
            d.set_item("transform", td)?;
        }
    }
    Ok(d)
}

fn into_dict<'py>(py: Python<'py>, out: Output, nq: usize) -> PyResult<Bound<'py, PyDict>> {
    let events = columns!(py, out.events;
        event_index, "latitude" => lat, "longitude" => lon, depth, time, time_offset,
        cluster, cluster_size, "x" => x_km, "y" => y_km, "z" => z_km, n_pairs, n_dt_p, n_dt_s, rms, rms_p, rms_s,
        mad_h, mad_z, mad_t, se_h, se_z, se_t,
    );
    let clusters = columns!(py, out.clusters;
        size, "latitude" => lat, "longitude" => lon, depth, time_offset,
    );
    let merges = columns!(py, out.merges;
        event1, event2, cluster, size1, size2, n_pairs, n_dt, "delta_latitude" => dlat,
        "delta_longitude" => dlon, "delta_depth" => ddep, distance, rms, rmed,
    );
    let s = out.summary;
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
        .put_value("datum", out.datum_km)?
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
    event1: PyReadonlyArray1<'py, i64>,
    event2: PyReadonlyArray1<'py, i64>,
    station: PyReadonlyArray1<'py, i64>,
    phase: PyReadonlyArray1<'py, i64>,
    dt: PyReadonlyArray1<'py, f64>,
    rxcor: PyReadonlyArray1<'py, f64>,
}

/// The borrowed event, station and differential-time arrays.
struct Inputs<'a> {
    events: Events<'a>,
    stations: Stations<'a>,
    dts: DiffTimes<'a>,
}

impl<'py> Arrays<'py> {
    /// The views of the arrays, their data addresses recorded in `a`.
    fn inputs(&self, a: &mut Addresses) -> PyResult<Inputs<'_>> {
        Ok(Inputs {
            events: Events {
                time: a.view(&self.time, "time")?,
                lat: a.view(&self.latitude, "latitude")?,
                lon: a.view(&self.longitude, "longitude")?,
                depth: a.view(&self.depth, "depth")?,
            },
            stations: Stations {
                lat: a.view(&self.station_latitude, "station_latitude")?,
                lon: a.view(&self.station_longitude, "station_longitude")?,
                elev: a.view(&self.station_elevation, "station_elevation")?,
            },
            dts: DiffTimes {
                ev1: a.view(&self.event1, "event1")?,
                ev2: a.view(&self.event2, "event2")?,
                station: a.view(&self.station, "station")?,
                phase: a.view(&self.phase, "phase")?,
                dt: a.view(&self.dt, "dt")?,
                rxcor: a.view(&self.rxcor, "rxcor")?,
            },
        })
    }
}

/// Relocate events with differential times (GrowClust, the Fortran
/// algorithm).
///
/// Events: origin ``time`` (s, any epoch), ``latitude``, ``longitude``
/// (degrees) and ``depth`` (km below sea level; a ``datum`` moves only the
/// top of the velocity model, never the depths given or returned).
/// Stations: ``station_latitude``, ``station_longitude`` (degrees) and
/// ``station_elevation`` (m; only used with ``datum="stations"``).
/// Differential times, one row per observation: event indices ``event1``
/// and ``event2``, station index ``station``, ``phase`` (1 = P, 2 = S),
/// ``dt`` (s, t1 - t2 with the default ``tdif_fmt=12``) and ``rxcor``
/// (the cross-correlation coefficient, which ``rmin``, ``rpsavgmin`` and
/// ``rmincut`` select on). The travel-time tables come from ``tables``
/// (a ``TravelTimeTables``) or are built from ``model_depth`` (km),
/// ``model_vp`` and ``model_vs`` (km/s).
///
/// Returns a dict with column dicts ``events`` (one row per input event;
/// depths in km as the input), ``clusters``, ``merges``, a ``summary``
/// dict, ``bootstrap`` (None, or resampled locations of shape
/// ``(nboot, n_events)`` and per-event statistics), ``datum``,
/// ``warnings`` and ``settings`` (every parameter as resolved, named as the
/// keywords). Missing values are NaN. With ``_debug_input_addresses``,
/// also ``_input_addresses``: the data address of each input array as Rust
/// read it.
#[pyfunction]
#[pyo3(signature = (
    time, latitude, longitude, depth, station_latitude, station_longitude, station_elevation,
    event1, event2, station, phase, dt, rxcor,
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
    event1: PyReadonlyArray1<'py, i64>,
    event2: PyReadonlyArray1<'py, i64>,
    station: PyReadonlyArray1<'py, i64>,
    phase: PyReadonlyArray1<'py, i64>,
    dt: PyReadonlyArray1<'py, f64>,
    rxcor: PyReadonlyArray1<'py, f64>,
    tables: Option<Bound<'py, PyTables>>,
    model_depth: Option<PyReadonlyArray1<'py, f64>>,
    model_vp: Option<PyReadonlyArray1<'py, f64>>,
    model_vs: Option<PyReadonlyArray1<'py, f64>>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (cfg, _) = config(params, false)?;
    let arrays = Arrays {
        time,
        latitude,
        longitude,
        depth,
        station_latitude,
        station_longitude,
        station_elevation,
        event1,
        event2,
        station,
        phase,
        dt,
        rxcor,
    };
    let mut addresses = Addresses::new(_debug_input_addresses);
    let Inputs {
        events,
        stations,
        dts,
    } = arrays.inputs(&mut addresses)?;
    let nq = events.len();
    let out = match (&tables, &model_depth, &model_vp, &model_vs) {
        (Some(t), None, None, None) => {
            let t = Arc::clone(&t.get().0);
            detach(py, || {
                aseis_growclust::relocate_with_tables(&events, &stations, &dts, &t, &cfg)
            })?
        }
        (None, Some(d), Some(p), Some(s)) => {
            let model = VelocityModel {
                depth: addresses.view(d, "model_depth")?,
                vp: addresses.view(p, "model_vp")?,
                vs: addresses.view(s, "model_vs")?,
            };
            detach(py, || {
                aseis_growclust::relocate(&events, &stations, &dts, &model, &cfg)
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

/// A borrowed travel-time grid of either precision.
enum GridArray<'py> {
    F64(PyReadonlyArray3<'py, f64>),
    F32(PyReadonlyArray3<'py, f32>),
}

type GridSpec<'py> = (GridArray<'py>, GridKind, [f64; 3], [f64; 3], f64);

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
        let array = if let Ok(a) = values.extract::<PyReadonlyArray3<'py, f64>>() {
            GridArray::F64(a)
        } else if let Ok(a) = values.extract::<PyReadonlyArray3<'py, f32>>() {
            GridArray::F32(a)
        } else {
            return Err(bad(&name, "values must be a 3-D float64 or float32 array"));
        };
        let kind = match t.get_item(1)?.extract::<String>().as_deref() {
            Ok("volume") => GridKind::Volume,
            Ok("distance") => GridKind::Distance,
            _ => return Err(bad(&name, "kind must be 'volume' or 'distance'")),
        };
        let triple = |i: usize, what: &str| -> PyResult<[f64; 3]> {
            let v: (f64, f64, f64) = t
                .get_item(i)?
                .extract()
                .map_err(|_| bad(&name, format!("{what} must be three numbers")))?;
            Ok([v.0, v.1, v.2])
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
    if v.len() != n_stations {
        return Err(bad(
            name,
            format!("has {} entries for {n_stations} stations", v.len()),
        ));
    }
    v.iter()
        .map(|&i| match i {
            -1 => Ok(None),
            i if i >= 0 && (i as u64) < n_grids as u64 => Ok(Some(i as usize)),
            i => Err(bad(
                name,
                format!("grid index {i} out of range (-1 for none)"),
            )),
        })
        .collect()
}

/// Relocate events with differential times by the GrowClust3D algorithm
/// (Trugman et al., 2023): events and stations are projected with
/// ``projection`` (a ``Projection``) and travel times come either from
/// ``tables`` (1-D, by epicentral distance) or from ``grids``.
///
/// The event, station and differential-time arrays are those of
/// :func:`relocate` (depths in km below sea level; the grids define their
/// own vertical reference, so there is no datum). ``grids`` is a list of
/// ``(values, kind, origin, spacing, scale)``: ``values`` a 3-D float64 or
/// float32 array of travel times (s), read in place; ``kind``
/// ``"volume"`` (axes x, y, depth in the projected frame) or
/// ``"distance"`` (shape ``(1, n_distance, n_depth)``, by distance from the
/// station); ``origin`` and ``spacing`` (km) of the three axes; ``scale`` a
/// factor applied to the values. ``p_grid`` and ``s_grid`` give the grid
/// index of each station (-1 for none; a missing phase uses the other
/// phase's grid scaled by ``vpvs_factor``). ``maxlink``, ``nbeststa``,
/// ``torgdifmax`` (s) and ``shallow`` (``"flat"``, ``"reflect"``,
/// ``"linear"`` or ``"throw"``) are the GrowClust3D options; other
/// keyword parameters are those of :func:`relocate`.
///
/// Returns the dict of :func:`relocate`. With ``_debug_input_addresses``,
/// also ``_input_addresses`` (the grids as ``"grids[k]"``).
#[pyfunction]
#[pyo3(signature = (
    time, latitude, longitude, depth, station_latitude, station_longitude, station_elevation,
    event1, event2, station, phase, dt, rxcor,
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
    event1: PyReadonlyArray1<'py, i64>,
    event2: PyReadonlyArray1<'py, i64>,
    station: PyReadonlyArray1<'py, i64>,
    phase: PyReadonlyArray1<'py, i64>,
    dt: PyReadonlyArray1<'py, f64>,
    rxcor: PyReadonlyArray1<'py, f64>,
    projection: Bound<'py, PyProjection>,
    tables: Option<Bound<'py, PyTables>>,
    grids: Option<Bound<'py, PyList>>,
    p_grid: Option<PyReadonlyArray1<'py, i64>>,
    s_grid: Option<PyReadonlyArray1<'py, i64>>,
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
        station_elevation,
        event1,
        event2,
        station,
        phase,
        dt,
        rxcor,
    };
    let specs = match &grids {
        Some(g) => grid_arrays(g)?,
        None => Vec::new(),
    };
    let mut addresses = Addresses::new(_debug_input_addresses);
    let Inputs {
        events,
        stations,
        dts,
    } = arrays.inputs(&mut addresses)?;
    let mut station_grids = StationGrids::default();
    for (k, (a, kind, origin, spacing, scale)) in specs.iter().enumerate() {
        let name = format!("grids[{k}]");
        station_grids.grids.push(TravelTimeGrid {
            values: match a {
                GridArray::F64(a) => GridValues::F64(addresses.view(a, &name)?),
                GridArray::F32(a) => GridValues::F32(addresses.view(a, &name)?),
            },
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
        aseis_growclust::MAX_STATIONS,
    )?;
    let table_arc;
    let model = match (&tables, &grids) {
        (Some(t), None) => {
            if p_grid.is_some() || s_grid.is_some() {
                return Err(value_error("p_grid and s_grid need grids"));
            }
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
    let proj = &projection.get().projection;
    let out = detach(py, || {
        aseis_growclust::relocate_3d(&events, &stations, &dts, model, proj, &cfg, &opts)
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
    m.add_class::<PyProjection>()?;
    functions!(m;
        relocate, relocate_3d, check_params, parse_nll_header, parse_event_list,
        parse_station_list, parse_xcor, parse_velocity_model,
    );
    m.add("DEFAULTS", defaults(m.py())?)?;
    // The largest inputs of a call (``aseis.growclust.LIMITS``).
    let limits = PyDict::new(m.py());
    limits.set_item("max_events", aseis_growclust::MAX_EVENTS)?;
    limits.set_item("max_stations", aseis_growclust::MAX_STATIONS)?;
    limits.set_item("max_diff_times", aseis_growclust::MAX_DIFF_TIMES)?;
    limits.set_item("max_boot_values", aseis_growclust::MAX_BOOT_VALUES)?;
    m.add("LIMITS", limits)?;
    Ok(())
}
