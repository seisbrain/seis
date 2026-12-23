//! Bindings of the Hypoinverse rewrite (``seis._seis.hypoinverse``).
//!
//! Inputs are borrowed numpy arrays (any strides, but aligned and with
//! strides that are whole items); outputs are Rust vectors and arrays moved
//! into numpy (``common::Columns``). Tabular results are dicts of columns;
//! text columns (the readers' codes, ``locate``'s remark and quality) are
//! pyarrow ``large_string`` arrays: compare them with ``.to_pylist()`` or
//! a scalar's ``.as_py()`` (a pyarrow scalar never equals a ``str``). Text
//! inputs take those arrays back, or pandas ``str`` Series, lists and numpy
//! ``U`` arrays (``common::Strings``). Parameters
//! default to ``None``, which means the Rust default (see ``DEFAULTS``).
//! Invalid input raises ``ValueError``.
//!
//! Units: lengths are metres, velocities m/s and slownesses s/m here, as
//! everywhere in seis's Python API; the crate keeps Hypoinverse's km,
//! km/s and s/km. This module converts every one of them where it reads
//! or fills a value (``crate::common::units``; [`per_m`] and [`per_km`]
//! for slownesses). Station elevations and depth datums are metres in
//! both. File texts (archive, CRH, CRT) keep their own units.

use std::sync::Arc;

use numpy::ndarray::{Array2, ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use rayon::prelude::*;
use seis_hypoinverse::formats::{
    self, ArchiveEvent, ArchiveHeader, ArchivePhase, ArchiveReading, ArchiveTerminator,
    DelayRecord, Letters, StationRecord, TrialSource,
};
use seis_hypoinverse::{
    CARD_CENTISECONDS, Config, CrustModel, DistanceWeighting, GradientOverHalfspace, LayeredModel,
    LinearGradient, Locations, MAX_EVENTS, MAX_PICKS, MAX_STATIONS, MAX_TABLE_POINTS,
    MAX_TRIAL_DEPTHS, Picks, ResidualWeighting, SModel, Stations, TableGrid, TravelTimeTable,
    Trials, VelocityModel,
};

use crate::common::settings::{Setting, apply, dump};
use crate::common::units::{Metres, km, km_bounded, m, to_m};
use crate::common::{
    Addresses, Built, Columns, MAX_ROWS, Strings, Table, Text, Unlocked, columns, detach,
    detach_serial, detach_with, functions, limit, rows_checked, same_len, settings, value_error,
    view, view_opt,
};

/// s/m of a slowness in s/km (``dtdr``, ``dtdz``, the CRT ``redv``).
fn per_m(per_km: f64) -> f64 {
    km(per_km)
}

/// s/km of a slowness in s/m.
fn per_km(per_m: f64) -> f64 {
    m(per_m)
}

/// A P or S velocity model of one of the four supported types (shared,
/// not copied, by every call that uses it).
#[pyclass(frozen, name = "CrustModel", module = "seis._seis.hypoinverse")]
struct PyCrustModel(Arc<VelocityModel>);

fn wrap(model: VelocityModel) -> PyResult<PyCrustModel> {
    model.validate().map_err(value_error)?;
    Ok(PyCrustModel(Arc::new(model)))
}

#[pymethods]
impl PyCrustModel {
    /// Homogeneous layers (CRH): layer ``velocity`` (m/s) and ``top``
    /// depths (m below the model surface, starting at 0, increasing).
    /// Velocities are at least 1 m/s.
    #[staticmethod]
    fn layered(
        velocity: PyReadonlyArray1<'_, f64>,
        top: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Self> {
        let (velocity, top) = (
            km_bounded(
                "the number of layers",
                view(&velocity, "velocity")?,
                MAX_TABLE_POINTS,
            )?,
            km_bounded("the number of layers", view(&top, "top")?, MAX_TABLE_POINTS)?,
        );
        let layers = LayeredModel::new(velocity.view(), top.view()).map_err(value_error)?;
        wrap(VelocityModel::Layered(layers))
    }

    /// Linear velocity increase with depth (CRL): ``velocity`` (m/s) at
    /// ``reference_elevation`` (m above sea level), at least 1 m/s, and
    /// ``gradient`` (1/s). With ``use_station_elevation`` rays start at
    /// the station elevations, otherwise at the reference elevation.
    #[staticmethod]
    #[pyo3(signature = (velocity, gradient, *, reference_elevation=0.0, use_station_elevation=false))]
    fn linear_gradient(
        velocity: f64,
        gradient: f64,
        reference_elevation: f64,
        use_station_elevation: bool,
    ) -> PyResult<Self> {
        wrap(VelocityModel::Gradient(LinearGradient {
            reference_elevation: km(reference_elevation),
            velocity: km(velocity),
            gradient,
            use_station_elevation,
        }))
    }

    /// A gradient layer over a half space (CRV): ``sea_level_velocity``
    /// (m/s), ``gradient`` (1/s), layer ``thickness`` (m below sea level)
    /// and ``halfspace_velocity`` (m/s), with ``reference_elevation`` (m
    /// above sea level) the model top. The velocity there is at least 1
    /// m/s. With ``use_station_elevation`` rays start at the station
    /// elevations, otherwise at the reference elevation.
    #[staticmethod]
    #[pyo3(signature = (
        sea_level_velocity, gradient, thickness, halfspace_velocity, *,
        reference_elevation=0.0, use_station_elevation=false
    ))]
    fn gradient_over_halfspace(
        sea_level_velocity: f64,
        gradient: f64,
        thickness: f64,
        halfspace_velocity: f64,
        reference_elevation: f64,
        use_station_elevation: bool,
    ) -> PyResult<Self> {
        wrap(VelocityModel::GradientOverHalfspace(
            GradientOverHalfspace {
                sea_level_velocity: km(sea_level_velocity),
                gradient,
                thickness: km(thickness),
                halfspace_velocity: km(halfspace_velocity),
                reference_elevation: km(reference_elevation),
                use_station_elevation,
            },
        ))
    }

    /// Travel-time table (CRT): reducing slowness ``redv`` (s/m), the
    /// gradient model's ``depths`` (m) and ``velocities`` (m/s), and
    /// ``grid``, the spacings (m) and interval counts ``dd1, nd1, dd2, nd2,
    /// dz1, nz1, dz2, nz2``. ``kdhr`` (one value per table depth) and
    /// ``kt`` (the condensed times, shape ``(nz1 + nz2 + 1, nd1 + nd2 +
    /// 1)``) are the file's integer codes, as they are stored there (kdhr
    /// in units of 100 m).
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn table(
        name: &str,
        redv: f64,
        depths: PyReadonlyArray1<'_, f64>,
        velocities: PyReadonlyArray1<'_, f64>,
        grid: (f64, i64, f64, i64, f64, i64, f64, i64),
        kdhr: PyReadonlyArray1<'_, i64>,
        kt: PyReadonlyArray2<'_, i64>,
    ) -> PyResult<Self> {
        let (dd1, nd1, dd2, nd2, dz1, nz1, dz2, nz2) = grid;
        let grid = TableGrid {
            dd1: km(dd1),
            nd1,
            dd2: km(dd2),
            nd2,
            dz1: km(dz1),
            nz1,
            dz2: km(dz2),
            nz2,
        };
        let points = "the number of CRT model points";
        let (depths, velocities) = (
            km_bounded(points, view(&depths, "depths")?, MAX_TABLE_POINTS)?,
            km_bounded(points, view(&velocities, "velocities")?, MAX_TABLE_POINTS)?,
        );
        let t = TravelTimeTable::new(
            name,
            per_km(redv),
            depths.view(),
            velocities.view(),
            grid,
            view(&kdhr, "kdhr")?,
            view(&kt, "kt")?,
        )
        .map_err(value_error)?;
        wrap(VelocityModel::Table(t))
    }

    /// Model type: ``"layered"``, ``"table"``, ``"linear_gradient"`` or
    /// ``"gradient_over_halfspace"``.
    #[getter]
    fn kind(&self) -> &'static str {
        match &*self.0 {
            VelocityModel::Layered(_) => "layered",
            VelocityModel::Table(_) => "table",
            VelocityModel::Gradient(_) => "linear_gradient",
            VelocityModel::GradientOverHalfspace(_) => "gradient_over_halfspace",
        }
    }

    /// Smallest allowed source depth (m, model depth).
    #[getter]
    fn min_depth(&self) -> f64 {
        // + 0.0 turns -0.0 into 0.0.
        m(self.0.min_depth()) + 0.0
    }

    /// The fastest velocity (m/s) the model is given with, for the check of
    /// its units: read in place, however large a table is.
    #[getter(_fastest)]
    fn fastest(&self) -> f64 {
        let largest = |v: &[f64]| v.iter().copied().fold(f64::NAN, f64::max);
        m(match &*self.0 {
            VelocityModel::Layered(l) => largest(l.velocity()),
            VelocityModel::Table(t) => largest(t.velocities()),
            VelocityModel::Gradient(g) => g.velocity,
            VelocityModel::GradientOverHalfspace(g) => {
                g.sea_level_velocity.max(g.halfspace_velocity)
            }
        })
    }

    /// The model's parameters, as accepted by its constructor (m, m/s; a
    /// table's ``kdhr`` and ``kt`` are the file's integer codes).
    fn parameters<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        let metres = |v: &[f64]| v.iter().copied().map(m).collect::<Vec<_>>();
        match &*self.0 {
            VelocityModel::Layered(l) => {
                out.set_item("velocity", metres(l.velocity()).into_pyarray(py))?;
                out.set_item("top", metres(l.top()).into_pyarray(py))?;
            }
            VelocityModel::Table(t) => {
                let g = t.grid();
                out.set_item("name", t.name())?;
                out.set_item("redv", per_m(t.redv()))?;
                out.set_item("depths", metres(t.depths()).into_pyarray(py))?;
                out.set_item("velocities", metres(t.velocities()).into_pyarray(py))?;
                out.set_item(
                    "grid",
                    (
                        m(g.dd1),
                        g.nd1,
                        m(g.dd2),
                        g.nd2,
                        m(g.dz1),
                        g.nz1,
                        m(g.dz2),
                        g.nz2,
                    ),
                )?;
                let kdhr: Vec<i64> = t.kdhr().iter().map(|&k| i64::from(k)).collect();
                out.set_item("kdhr", kdhr.into_pyarray(py))?;
                out.set_item("kt", t.kt().mapv(i64::from).into_pyarray(py))?;
            }
            VelocityModel::Gradient(g) => {
                out.set_item("velocity", m(g.velocity))?;
                out.set_item("gradient", g.gradient)?;
                out.set_item("reference_elevation", m(g.reference_elevation))?;
                out.set_item("use_station_elevation", g.use_station_elevation)?;
            }
            VelocityModel::GradientOverHalfspace(g) => {
                out.set_item("sea_level_velocity", m(g.sea_level_velocity))?;
                out.set_item("gradient", g.gradient)?;
                out.set_item("thickness", m(g.thickness))?;
                out.set_item("halfspace_velocity", m(g.halfspace_velocity))?;
                out.set_item("reference_elevation", m(g.reference_elevation))?;
                out.set_item("use_station_elevation", g.use_station_elevation)?;
            }
        }
        Ok(out)
    }

    /// Rays from sources at ``depth`` (m, model depth) to stations at
    /// epicentral ``distance`` (m) and ``elevation`` (m above sea level).
    /// Returns a dict of ``time`` (s), ``dtdr`` (s/m), ``dtdz`` (s/m),
    /// ``takeoff`` (degrees from down) and ``valid``; values are NaN where
    /// no ray is found (``valid`` False).
    #[pyo3(signature = (distance, depth, elevation, *, legacy_hypoinverse141=false))]
    fn ray<'py>(
        &self,
        py: Python<'py>,
        distance: PyReadonlyArray1<'py, f64>,
        depth: PyReadonlyArray1<'py, f64>,
        elevation: PyReadonlyArray1<'py, f64>,
        legacy_hypoinverse141: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let x = view(&distance, "distance")?;
        let z = view(&depth, "depth")?;
        let e = view(&elevation, "elevation")?;
        let n = rows_checked(
            &[("distance", &x), ("depth", &z), ("elevation", &e)],
            MAX_ROWS,
        )?;
        let model = &self.0;
        let (columns, valid) = detach(py, || {
            let rays: Vec<_> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let (x, z) = (km(x[i]), km(z[i]));
                    if legacy_hypoinverse141 {
                        model.legacy_ray(x, z, e[i])
                    } else {
                        model.ray(x, z, e[i])
                    }
                })
                .collect();
            let column = |f: fn(&seis_hypoinverse::Ray) -> f64| -> Vec<f64> {
                rays.iter()
                    .map(|r| r.as_ref().map_or(f64::NAN, f))
                    .collect()
            };
            (
                [
                    ("time", column(|r| r.time)),
                    ("dtdr", column(|r| per_m(r.dtdr))),
                    ("dtdz", column(|r| per_m(r.dtdz))),
                    ("takeoff", column(|r| r.takeoff)),
                ],
                rays.iter().map(Option::is_some).collect::<Vec<_>>(),
            )
        })?;
        let out = Columns::new(py);
        for (name, v) in columns {
            out.put(name, v)?;
        }
        out.put("valid", valid)?;
        Ok(out.into_dict())
    }

    fn __repr__(&self) -> String {
        format!("CrustModel(kind={:?})", self.kind())
    }
}

// The settings (flat keyword arguments of :func:`locate`), by their
// Python names: top-level fields, the damping fields and the weightings
// as ``(start_iteration, cutoff, factor1, factor2)``. Lengths are metres
// (``as Metres``, ``TrialDepths`` and the distance weightings' cutoff);
// ``min_datum_elevation`` is metres in the crate too.
settings! { Config {
    trial_depths as TrialDepths, fix_depth, "min_picks" => min_stations, reading_error, rms_error_factor,
    max_iterations, min_adjustment as Metres, min_rms_change, keep_weak_events, s_weight,
    code_weights, min_datum_elevation, legacy_hypoinverse141,
    "dxfix" => damping.dxfix as Metres, "dzmax" => damping.dzmax as Metres,
    "dzair" => damping.dzair, "damp" => damping.damp, "eigtol" => damping.eigtol,
    "rback" => damping.rback, "bacfac" => damping.bacfac,
    "dxmax" => damping.dxmax as Metres, "d2far" => damping.d2far as Metres,
    distance_weighting, initial_distance_weighting, residual_weighting,
} }

/// The trial depths (m in Python, km in the crate), at most
/// [`MAX_TRIAL_DEPTHS`] (checked before a sequence is read).
struct TrialDepths(Vec<f64>);

impl From<Vec<f64>> for TrialDepths {
    fn from(v: Vec<f64>) -> Self {
        Self(v.into_iter().map(m).collect())
    }
}

impl From<TrialDepths> for Vec<f64> {
    fn from(v: TrialDepths) -> Self {
        v.0.into_iter().map(km).collect()
    }
}

impl Setting for TrialDepths {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        if value.len().is_ok_and(|n| n > MAX_TRIAL_DEPTHS) {
            return Err(value_error(format!(
                "{name}: more than {MAX_TRIAL_DEPTHS} depths"
            )));
        }
        Vec::get(value, name).map(Self)
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.put(py)
    }
}

/// A weighting setting as `(start_iteration, cutoff, factor1, factor2)`,
/// the cutoff read with `$read` and written with `$write`.
macro_rules! weighting {
    ($t:ty, $read:expr, $write:expr) => {
        impl Setting for $t {
            fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
                let (start_iteration, cutoff, factor1, factor2) =
                    <(i64, f64, f64, f64)>::get(value, name)?;
                Ok(Self {
                    start_iteration,
                    cutoff: $read(cutoff),
                    factor1,
                    factor2,
                })
            }
            fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                (
                    self.start_iteration,
                    $write(self.cutoff),
                    self.factor1,
                    self.factor2,
                )
                    .put(py)
            }
        }
    };
}
// a distance (m) and an RMS (s)
weighting!(DistanceWeighting, km, m);
weighting!(ResidualWeighting, f64::from, f64::from);

/// The configuration: the seis defaults (or Hypoinverse's own with
/// `hypoinverse`) with the given settings (flat keyword arguments of
/// `function`).
fn config(
    settings: Option<&Bound<'_, PyDict>>,
    hypoinverse: bool,
    function: &str,
) -> PyResult<Config> {
    let mut c = if hypoinverse {
        Config::hypoinverse()
    } else {
        Config::default()
    };
    apply(&mut c, settings, function)?;
    Ok(c)
}

/// The settings with their default values, as flat keyword arguments of
/// :func:`locate`: seis's defaults (the command file of the reference
/// wrapper), or with ``hypoinverse=True`` the built-in defaults of
/// Hypoinverse 1.41. Weightings are ``(start_iteration, cutoff, factor1,
/// factor2)``.
#[pyfunction]
#[pyo3(signature = (*, hypoinverse=false))]
fn defaults(py: Python<'_>, hypoinverse: bool) -> PyResult<Bound<'_, PyDict>> {
    dump(py, &config(None, hypoinverse, "defaults")?)
}

/// Check the settings of :func:`locate` (flat keyword arguments, over
/// Hypoinverse's own defaults with ``hypoinverse_defaults``) without any
/// data: ``TypeError`` for an unknown name, ``ValueError`` for a bad value
/// or an invalid combination (``Config::validate``, which :func:`locate`
/// runs first). With ``p_model``, the models and the S model choice
/// (``s_model``, ``vp_vs_ratio``, ``s_offset``) are checked too, in the order
/// :func:`locate` checks them; those need ``p_model``.
#[pyfunction]
#[pyo3(signature = (
    *, p_model=None, s_model=None, vp_vs_ratio=None, s_offset=None, hypoinverse_defaults=false,
    **settings
))]
fn check_params(
    p_model: Option<&Bound<'_, PyCrustModel>>,
    s_model: Option<&Bound<'_, PyCrustModel>>,
    vp_vs_ratio: Option<f64>,
    s_offset: Option<f64>,
    hypoinverse_defaults: bool,
    settings: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let cfg = config(settings, hypoinverse_defaults, "check_params")?;
    match p_model {
        Some(p) => seis_hypoinverse::check(&cfg, &crust_model(p, s_model, vp_vs_ratio, s_offset)?),
        None if s_model.is_some() || vp_vs_ratio.is_some() || s_offset.is_some() => {
            return Err(value_error(
                "s_model, vp_vs_ratio and s_offset need p_model",
            ));
        }
        None => cfg.validate(),
    }
    .map_err(value_error)
}

/// P/S velocity ratio when neither `s_model` nor `vp_vs_ratio` is given.
const DEFAULT_VP_VS: f64 = 1.73;

/// Pick uncertainties (s) at or below which the catalog API assigns weight
/// codes 0, 1, 2 and 3 (larger ones get code 4, unused).
const WEIGHT_THRESHOLDS: [f64; 4] = [0.05, 0.1, 0.2, 0.4];

/// ``DEFAULTS``: the settings of :func:`defaults`, the S model defaults
/// ``vp_vs_ratio`` and ``s_offset``, and the catalog API's ``use_catalog_trial``,
/// ``weight_thresholds`` and ``delays`` (none).
fn all_defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let out = defaults(py, false)?;
    out.set_item("vp_vs_ratio", DEFAULT_VP_VS)?;
    out.set_item("s_offset", 0.0)?;
    out.set_item("use_catalog_trial", true)?;
    out.set_item("weight_thresholds", WEIGHT_THRESHOLDS.to_vec())?;
    out.set_item("delays", PyTuple::empty(py))?;
    Ok(out)
}

/// The lengths of `r` (km) in metres: depths, errors, distances and the
/// covariance of (origin time, north, east, depth) in s and m. The depth
/// datum is metres already. The singular values stay those of the
/// crate's derivative matrix: its origin-time column has no unit and its
/// spatial columns are s/km, so no unit conversion applies to them.
fn to_metres(r: &mut Locations) {
    for v in [
        &mut r.depth,
        &mut r.model_depth,
        &mut r.erh,
        &mut r.erz,
        &mut r.min_distance,
        &mut r.trial_depth,
        &mut r.pick_distance,
    ] {
        to_m(v);
    }
    r.error_axis_length.mapv_inplace(m);
    // origin time (s) first, then the three lengths
    let scale = [1.0, m(1.0), m(1.0), m(1.0)];
    for mut c in r.covariance.outer_iter_mut() {
        for ((i, j), v) in c.indexed_iter_mut() {
            *v *= scale[i] * scale[j];
        }
    }
}

/// One-letter codes (ASCII) as text.
fn letter_text(u: &Unlocked, letters: &[u8]) -> Text {
    u.text(letters.iter().map(|&c| char::from(c).to_string()))
}

/// The result columns, with the ``remark`` and ``quality`` letters built
/// without the GIL ([`letter_text`]).
fn location_columns<'py>(
    py: Python<'py>,
    mut r: Locations,
    [remark, quality]: [Text; 2],
) -> PyResult<Bound<'py, PyDict>> {
    to_metres(&mut r);
    let out = Columns::new(py);
    out.put_text("remark", remark)?
        .put_text("quality", quality)?;
    columns!(into out, r;
        status, invalid_pick, origin_time, latitude, longitude, depth, model_depth,
        depth_datum, datum_stations, rms, erh, erz, n_weighted, n_s_weighted, n_valid, gap,
        min_distance, iterations, n_free, stopped_far, trial_depth, pick_skipped,
        pick_residual, pick_weight, pick_distance, pick_azimuth, pick_takeoff,
        pick_travel_time, pick_delay, pick_importance, array error_axis_length,
        array error_axis_azimuth, array error_axis_dip, array covariance,
        array singular_values,
    );
    Ok(out.into_dict())
}

/// The P and S models: S from ``s_model`` or from ``vp_vs_ratio`` and
/// ``s_offset``. The models are shared, not copied.
fn crust_model(
    p_model: &Bound<'_, PyCrustModel>,
    s_model: Option<&Bound<'_, PyCrustModel>>,
    vp_vs_ratio: Option<f64>,
    s_offset: Option<f64>,
) -> PyResult<CrustModel> {
    let p = Arc::clone(&p_model.get().0);
    match (s_model, vp_vs_ratio, s_offset) {
        (Some(s), None, None) => Ok(CrustModel::with_s_model(p, Arc::clone(&s.get().0))),
        (None, ratio, offset) => Ok(CrustModel {
            p,
            s: SModel::Ratio {
                vp_vs: ratio.unwrap_or(DEFAULT_VP_VS),
                offset: offset.unwrap_or(0.0),
            },
        }),
        _ => Err(value_error(
            "give either s_model or vp_vs_ratio and s_offset",
        )),
    }
}

/// Locate many events (Hypoinverse's ``LOC``).
///
/// Stations are rows ``station_*``; picks of event ``i`` are rows
/// ``event_offsets[i]:event_offsets[i + 1]`` of ``pick_*``, with
/// ``pick_station`` a station row, ``pick_phase`` 0 (P) or 1 (S),
/// ``pick_time`` absolute times (e.g. epoch seconds) and
/// ``pick_weight_code`` 0-9. Optional ``trial_*`` arrays have one value
/// per event (NaN for none; ``trial_model_depth`` in m, model depth;
/// ``trial_fix`` 0 free, 1 depth, 2 hypocenter, 3 hypocenter and origin
/// time). S travel times come from ``s_model`` or from ``vp_vs_ratio`` and
/// ``s_offset``. The keyword ``settings`` override :func:`defaults` (see
/// :func:`check_params`).
/// Each event's picks are read as a phase file: an S directly after the P
/// of its station is on that P's card (when it fits the card's seconds,
/// ``CARD_CENTISECONDS`` after the P's minute once rounded to the nearest
/// centisecond), and the six-minute window keeps or skips whole cards.
/// Returns a dict of columns: per event, and per pick (``pick_*``, in
/// input order); ``remark`` and ``quality`` are pyarrow ``large_string``.
#[pyfunction]
#[pyo3(signature = (
    station_latitude, station_longitude, station_elevation,
    event_offsets, pick_station, pick_phase, pick_time, pick_weight_code, *,
    p_model, s_model=None, vp_vs_ratio=None, s_offset=None,
    station_p_delay=None, station_s_delay=None, station_weight=None, station_site=None,
    trial_latitude=None, trial_longitude=None, trial_model_depth=None, trial_origin_time=None,
    trial_fix=None, hypoinverse_defaults=false, _debug_input_addresses=false, **settings
))]
#[allow(clippy::too_many_arguments)]
fn locate<'py>(
    py: Python<'py>,
    station_latitude: PyReadonlyArray1<'py, f64>,
    station_longitude: PyReadonlyArray1<'py, f64>,
    station_elevation: PyReadonlyArray1<'py, f64>,
    event_offsets: PyReadonlyArray1<'py, i64>,
    pick_station: PyReadonlyArray1<'py, i64>,
    pick_phase: PyReadonlyArray1<'py, i64>,
    pick_time: PyReadonlyArray1<'py, f64>,
    pick_weight_code: PyReadonlyArray1<'py, i64>,
    p_model: &Bound<'py, PyCrustModel>,
    s_model: Option<&Bound<'py, PyCrustModel>>,
    vp_vs_ratio: Option<f64>,
    s_offset: Option<f64>,
    station_p_delay: Option<PyReadonlyArray1<'py, f64>>,
    station_s_delay: Option<PyReadonlyArray1<'py, f64>>,
    station_weight: Option<PyReadonlyArray1<'py, f64>>,
    station_site: Option<PyReadonlyArray1<'py, i64>>,
    trial_latitude: Option<PyReadonlyArray1<'py, f64>>,
    trial_longitude: Option<PyReadonlyArray1<'py, f64>>,
    trial_model_depth: Option<PyReadonlyArray1<'py, f64>>,
    trial_origin_time: Option<PyReadonlyArray1<'py, f64>>,
    trial_fix: Option<PyReadonlyArray1<'py, i64>>,
    hypoinverse_defaults: bool,
    _debug_input_addresses: bool,
    settings: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = config(settings, hypoinverse_defaults, "locate")?;
    let model = crust_model(p_model, s_model, vp_vs_ratio, s_offset)?;
    let mut a = Addresses::new(_debug_input_addresses);
    let stations = Stations {
        latitude: a.view(&station_latitude, "station_latitude")?,
        longitude: a.view(&station_longitude, "station_longitude")?,
        elevation: a.view(&station_elevation, "station_elevation")?,
        p_delay: a.view_opt(&station_p_delay, "station_p_delay")?,
        s_delay: a.view_opt(&station_s_delay, "station_s_delay")?,
        weight: a.view_opt(&station_weight, "station_weight")?,
        site: a.view_opt(&station_site, "station_site")?,
    };
    let picks = Picks {
        event_offsets: a.view(&event_offsets, "event_offsets")?,
        station: a.view(&pick_station, "pick_station")?,
        phase: a.view(&pick_phase, "pick_phase")?,
        time: a.view(&pick_time, "pick_time")?,
        weight_code: a.view(&pick_weight_code, "pick_weight_code")?,
    };
    a.record("p_model", Arc::as_ptr(&model.p));
    if let SModel::Model(s) = &model.s {
        a.record("s_model", Arc::as_ptr(s));
    }
    // the trial depths (one per event) in km
    let trial_depth = a
        .view_opt(&trial_model_depth, "trial_model_depth")?
        .map(|v| km_bounded("the length of trial_model_depth", v, MAX_EVENTS))
        .transpose()?;
    let trials = match (
        a.view_opt(&trial_latitude, "trial_latitude")?,
        a.view_opt(&trial_longitude, "trial_longitude")?,
        trial_depth.as_ref(),
        a.view_opt(&trial_origin_time, "trial_origin_time")?,
        a.view_opt(&trial_fix, "trial_fix")?,
    ) {
        (Some(latitude), Some(longitude), Some(depth), Some(origin_time), Some(fix)) => {
            Some(Trials {
                latitude,
                longitude,
                depth: depth.view(),
                origin_time,
                fix,
            })
        }
        (None, None, None, None, None) => None,
        _ => {
            return Err(value_error(
                "give all of trial_latitude, trial_longitude, trial_model_depth, \
                 trial_origin_time and trial_fix, or none",
            ));
        }
    };
    let (result, letters) = detach_with(py, |u| {
        seis_hypoinverse::locate(&cfg, &model, &stations, &picks, trials.as_ref()).map(|r| {
            let letters = [letter_text(u, &r.remark), letter_text(u, &r.quality)];
            (r, letters)
        })
    })?
    .map_err(value_error)?;
    let out = location_columns(py, result, letters)?;
    a.attach(&out)?;
    Ok(out)
}

/// Depth datum (m above sea level) of each event at a trial epicenter
/// (``trial_latitude``, ``trial_longitude``, with the trial origin time
/// choosing the event's picks as :func:`locate` does), computed as for a
/// location there: a depth below sea level plus ``datum`` is the model
/// depth (both m). 0 for gradient models (whose depths are below sea level);
/// NaN for events without a trial epicenter or with invalid picks. The
/// keyword ``settings`` are those of :func:`locate`.
#[pyfunction]
#[pyo3(signature = (
    station_latitude, station_longitude, station_elevation,
    event_offsets, pick_station, pick_phase, pick_time, pick_weight_code, *,
    p_model, trial_latitude, trial_longitude, trial_origin_time,
    station_weight=None, station_site=None, hypoinverse_defaults=false, **settings
))]
#[allow(clippy::too_many_arguments)]
fn trial_datums<'py>(
    py: Python<'py>,
    station_latitude: PyReadonlyArray1<'py, f64>,
    station_longitude: PyReadonlyArray1<'py, f64>,
    station_elevation: PyReadonlyArray1<'py, f64>,
    event_offsets: PyReadonlyArray1<'py, i64>,
    pick_station: PyReadonlyArray1<'py, i64>,
    pick_phase: PyReadonlyArray1<'py, i64>,
    pick_time: PyReadonlyArray1<'py, f64>,
    pick_weight_code: PyReadonlyArray1<'py, i64>,
    p_model: &Bound<'py, PyCrustModel>,
    trial_latitude: PyReadonlyArray1<'py, f64>,
    trial_longitude: PyReadonlyArray1<'py, f64>,
    trial_origin_time: PyReadonlyArray1<'py, f64>,
    station_weight: Option<PyReadonlyArray1<'py, f64>>,
    station_site: Option<PyReadonlyArray1<'py, i64>>,
    hypoinverse_defaults: bool,
    settings: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let cfg = config(settings, hypoinverse_defaults, "trial_datums")?;
    let model = crust_model(p_model, None, None, None)?;
    let stations = Stations {
        latitude: view(&station_latitude, "station_latitude")?,
        longitude: view(&station_longitude, "station_longitude")?,
        elevation: view(&station_elevation, "station_elevation")?,
        p_delay: None,
        s_delay: None,
        weight: view_opt(&station_weight, "station_weight")?,
        site: view_opt(&station_site, "station_site")?,
    };
    let picks = Picks {
        event_offsets: view(&event_offsets, "event_offsets")?,
        station: view(&pick_station, "pick_station")?,
        phase: view(&pick_phase, "pick_phase")?,
        time: view(&pick_time, "pick_time")?,
        weight_code: view(&pick_weight_code, "pick_weight_code")?,
    };
    let latitude = view(&trial_latitude, "trial_latitude")?;
    // One depth and fix per trial (the arrays are as long as the trials,
    // which numpy already holds); `Trials::validate` checks the count.
    let n = latitude.len();
    let depth = vec![f64::NAN; n];
    let fix = vec![0_i64; n];
    let trials = Trials {
        latitude,
        longitude: view(&trial_longitude, "trial_longitude")?,
        depth: ArrayView1::from(&depth),
        origin_time: view(&trial_origin_time, "trial_origin_time")?,
        fix: ArrayView1::from(&fix),
    };
    let datums = detach(py, || {
        seis_hypoinverse::trial_datums(&cfg, &model, &stations, &picks, &trials)
    })?
    .map_err(value_error)?;
    Ok(datums.into_pyarray(py))
}

/// Read a station file (format #2). Returns a dict of columns, text as
/// pyarrow ``large_string``.
#[pyfunction]
fn read_stations<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    // Every column is built, and the records freed, without the GIL.
    let ([station, network, component, channel, location], [lat, lon, elev, weight]) =
        detach_serial(py, |u| {
            formats::read_stations(text).map(|recs| {
                let text = u.fields(
                    &recs,
                    [
                        |r| &r.station,
                        |r| &r.network,
                        |r| &r.component1,
                        |r| &r.channel,
                        |r| &r.location,
                    ],
                );
                let numbers: [fn(&StationRecord) -> f64; 4] = [
                    |r| r.latitude,
                    |r| r.longitude,
                    |r| r.elevation,
                    |r| r.weight,
                ];
                let numbers = numbers.map(|f| recs.iter().map(f).collect::<Vec<f64>>());
                (text, numbers)
            })
        })
        .map_err(value_error)?;
    let out = Columns::new(py);
    out.put_text("station", station)?
        .put_text("network", network)?
        .put_text("component", component)?
        .put_text("channel", channel)?
        .put_text("location", location)?
        .put("latitude", lat)?
        .put("longitude", lon)?
        .put("elevation", elev)?
        .put("weight", weight)?;
    Ok(out.into_dict())
}

/// Write a station file (format #2) from columns. ``weight`` (whole tenths
/// from 0 to 1) defaults to 1 and ``component`` to blank.
#[pyfunction]
#[pyo3(signature = (station, network, channel, location, latitude, longitude, elevation, *, weight=None, component=None))]
#[allow(clippy::too_many_arguments)]
fn write_stations(
    station: &Bound<'_, PyAny>,
    network: &Bound<'_, PyAny>,
    channel: &Bound<'_, PyAny>,
    location: &Bound<'_, PyAny>,
    latitude: PyReadonlyArray1<'_, f64>,
    longitude: PyReadonlyArray1<'_, f64>,
    elevation: PyReadonlyArray1<'_, f64>,
    weight: Option<PyReadonlyArray1<'_, f64>>,
    component: Option<&Bound<'_, PyAny>>,
) -> PyResult<String> {
    let (lat, lon) = (view(&latitude, "latitude")?, view(&longitude, "longitude")?);
    let elev = view(&elevation, "elevation")?;
    let weight = view_opt(&weight, "weight")?;
    let mut lens = vec![
        ("latitude", lat.len()),
        ("longitude", lon.len()),
        ("elevation", elev.len()),
    ];
    lens.extend(weight.map(|w| ("weight", w.len())));
    let n = same_len(&lens, MAX_STATIONS)?;
    let station = text_column(station, "station", n)?;
    let network = text_column(network, "network", n)?;
    let channel = text_column(channel, "channel", n)?;
    let location = text_column(location, "location", n)?;
    let component = component
        .map(|c| text_column(c, "component", n))
        .transpose()?;
    let recs: Vec<StationRecord> = (0..n)
        .map(|i| StationRecord {
            station: station[i].clone(),
            network: network[i].clone(),
            component1: component
                .as_ref()
                .map_or_else(String::new, |c| c[i].clone()),
            channel: channel[i].clone(),
            location: location[i].clone(),
            latitude: lat[i],
            longitude: lon[i],
            elevation: elev[i],
            weight: weight.map_or(1.0, |w| w[i]),
        })
        .collect();
    formats::write_stations(&recs).map_err(value_error)
}

/// Read a station delay file. Returns a dict of columns, text as pyarrow
/// ``large_string``.
#[pyfunction]
fn read_delays<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    // Every column is built, and the records freed, without the GIL.
    let ([station, network], delay) = detach_serial(py, |u| {
        formats::read_delays(text).map(|recs| {
            let text = u.fields(&recs, [|r: &DelayRecord| &r.station, |r| &r.network]);
            (text, recs.iter().map(|r| r.delay).collect::<Vec<f64>>())
        })
    })
    .map_err(value_error)?;
    let out = Columns::new(py);
    out.put_text("station", station)?
        .put_text("network", network)?
        .put("delay", delay)?;
    Ok(out.into_dict())
}

/// Write a station delay file from columns.
#[pyfunction]
fn write_delays(
    station: &Bound<'_, PyAny>,
    network: &Bound<'_, PyAny>,
    delay: PyReadonlyArray1<'_, f64>,
) -> PyResult<String> {
    let delay = view(&delay, "delay")?;
    let n = limit("the number of delays", delay.len(), MAX_STATIONS)?;
    let station = text_column(station, "station", n)?;
    let network = text_column(network, "network", n)?;
    let recs: Vec<DelayRecord> = (0..n)
        .map(|i| DelayRecord {
            station: station[i].clone(),
            network: network[i].clone(),
            delay: delay[i],
        })
        .collect();
    formats::write_delays(&recs).map_err(value_error)
}

/// Read a CRH model file. Returns ``(name, model)``.
#[pyfunction]
fn read_crh(text: &str) -> PyResult<(String, PyCrustModel)> {
    let (name, m) = formats::read_crh(text).map_err(value_error)?;
    Ok((name, wrap(VelocityModel::Layered(m))?))
}

/// Write a layered model as a CRH file.
#[pyfunction]
fn write_crh(name: &str, model: &Bound<'_, PyCrustModel>) -> PyResult<String> {
    match &*model.get().0 {
        VelocityModel::Layered(m) => formats::write_crh(name, m).map_err(value_error),
        _ => Err(value_error("write_crh needs a layered model")),
    }
}

/// Read a CRT travel-time table file.
#[pyfunction]
fn read_crt(text: &str) -> PyResult<PyCrustModel> {
    let t = formats::read_crt(text).map_err(value_error)?;
    wrap(VelocityModel::Table(t))
}

/// Write a travel-time table model as a CRT file.
#[pyfunction]
fn write_crt(model: &Bound<'_, PyCrustModel>) -> PyResult<String> {
    match &*model.get().0 {
        VelocityModel::Table(t) => formats::write_crt(t).map_err(value_error),
        _ => Err(value_error("write_crt needs a table model")),
    }
}

/// Archive events as columns: per event (``header_*`` and
/// ``terminator_*``) and per station line (``phase_*``, ``p_*``, ``s_*``),
/// built without the GIL. Depths, distances and errors are metres (km in
/// the file). Missing readings have ``has_p``/``has_s`` False, NaN values,
/// weight code -1 and an empty remark; a missing terminator has
/// ``has_terminator`` False.
fn archive_columns(u: &Unlocked, events: &[ArchiveEvent]) -> Built {
    let mut out = Built::default();
    let n = events.len();
    let hdr =
        |f: fn(&ArchiveHeader) -> f64| events.iter().map(|e| f(&e.header)).collect::<Vec<_>>();
    let hdr_i =
        |f: fn(&ArchiveHeader) -> i64| events.iter().map(|e| f(&e.header)).collect::<Vec<_>>();
    let mut axes = [
        Array2::<f64>::zeros((n, 3)),
        Array2::zeros((n, 3)),
        Array2::zeros((n, 3)),
    ];
    for (i, e) in events.iter().enumerate() {
        for (k, (az, dip, size)) in e.header.error_axes.iter().enumerate() {
            axes[0][[i, k]] = *az;
            axes[1][[i, k]] = *dip;
            axes[2][[i, k]] = m(*size);
        }
    }
    let [az, dip, size] = axes;
    out.add("header_minute", hdr(|h| h.minute))
        .add("header_seconds", hdr(|h| h.seconds))
        .add("header_latitude", hdr(|h| h.latitude))
        .add("header_longitude", hdr(|h| h.longitude))
        .add("header_depth", hdr(|h| m(h.depth)))
        .add("header_n_weighted", hdr_i(|h| h.n_weighted))
        .add("header_gap", hdr(|h| h.gap))
        .add("header_min_distance", hdr(|h| m(h.min_distance)))
        .add("header_rms", hdr(|h| h.rms))
        .add("header_error_azimuth", az)
        .add("header_error_dip", dip)
        .add("header_error_length", size)
        .add(
            "header_remark",
            u.text(events.iter().map(|e| e.header.remark.to_string())),
        )
        .add("header_n_s_weighted", hdr_i(|h| h.n_s_weighted))
        .add("header_erh", hdr(|h| m(h.erh)))
        .add("header_erz", hdr(|h| m(h.erz)))
        .add("header_n_valid", hdr_i(|h| h.n_valid))
        .add(
            "header_crust_model",
            u.text(events.iter().map(|e| e.header.crust_model.as_str())),
        )
        .add("header_event_id", hdr_i(|h| h.event_id))
        .add("header_datum", hdr(|h| h.datum))
        .add("header_geoid_depth", hdr(|h| m(h.geoid_depth)));

    let term = |f: fn(&ArchiveTerminator) -> f64| {
        events
            .iter()
            .map(|e| e.terminator.as_ref().map_or(f64::NAN, f))
            .collect::<Vec<_>>()
    };
    let term_i = |f: fn(&ArchiveTerminator) -> i64| {
        events
            .iter()
            .map(|e| e.terminator.as_ref().map_or(-1, f))
            .collect::<Vec<_>>()
    };
    let fix = u.text(events.iter().map(|e| {
        e.terminator
            .as_ref()
            .map_or_else(String::new, |t| t.fix.to_string())
    }));
    out.add(
        "has_terminator",
        events
            .iter()
            .map(|e| e.terminator.is_some())
            .collect::<Vec<bool>>(),
    )
    .add("terminator_hour", term_i(|t| t.hour))
    .add("terminator_minute", term_i(|t| t.minute))
    .add("terminator_seconds", term(|t| t.seconds))
    .add("terminator_latitude", term(|t| t.latitude))
    .add("terminator_longitude", term(|t| t.longitude))
    .add("terminator_depth", term(|t| m(t.depth)))
    .add("terminator_fix", fix)
    .add("terminator_event_id", term_i(|t| t.event_id));

    let phases: Vec<(i64, &ArchivePhase)> = events
        .iter()
        .enumerate()
        .flat_map(|(i, e)| e.phases.iter().map(move |p| (i as i64, p)))
        .collect();
    let ph = |f: fn(&ArchivePhase) -> f64| phases.iter().map(|(_, p)| f(p)).collect::<Vec<_>>();
    let ph_s = |f: fn(&ArchivePhase) -> &str| u.text(phases.iter().map(|(_, p)| f(p)));
    out.add(
        "phase_event",
        phases.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
    )
    .add(
        "phase_line",
        phases.iter().map(|(_, p)| p.line).collect::<Vec<_>>(),
    )
    .add("phase_station", ph_s(|p| &p.station))
    .add("phase_network", ph_s(|p| &p.network))
    .add("phase_component", ph_s(|p| &p.component1))
    .add("phase_channel", ph_s(|p| &p.channel))
    .add("phase_location", ph_s(|p| &p.location))
    .add("phase_minute", ph(|p| p.minute))
    .add("phase_distance", ph(|p| m(p.distance)))
    .add("phase_takeoff", ph(|p| p.takeoff))
    .add("phase_azimuth", ph(|p| p.azimuth));
    for (prefix, get) in [
        (
            "p",
            (|p: &ArchivePhase| p.p.as_ref()) as fn(&ArchivePhase) -> Option<&ArchiveReading>,
        ),
        ("s", |p: &ArchivePhase| p.s.as_ref()),
    ] {
        let rd = |f: fn(&ArchiveReading) -> f64| {
            phases
                .iter()
                .map(|(_, p)| get(p).map_or(f64::NAN, f))
                .collect::<Vec<_>>()
        };
        let has: Vec<bool> = phases.iter().map(|(_, p)| get(p).is_some()).collect();
        let remark = u.text(
            phases
                .iter()
                .map(|(_, p)| get(p).map_or("", |r| r.remark.as_str())),
        );
        let codes: Vec<i64> = phases
            .iter()
            .map(|(_, p)| get(p).map_or(-1, |r| r.weight_code))
            .collect();
        out.add(format!("has_{prefix}"), has)
            .add(format!("{prefix}_remark"), remark)
            .add(format!("{prefix}_weight_code"), codes)
            .add(format!("{prefix}_time"), rd(|r| r.time))
            .add(format!("{prefix}_residual"), rd(|r| r.residual))
            .add(format!("{prefix}_weight"), rd(|r| r.weight))
            .add(format!("{prefix}_delay"), rd(|r| r.delay))
            .add(format!("{prefix}_importance"), rd(|r| r.importance));
    }
    out
}

/// Read a Y2000 archive (phase) file into columns (see
/// :func:`write_archive` for the layout), text as pyarrow ``large_string``.
#[pyfunction]
fn read_archive<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    // Every column is built, and the events freed, without the GIL.
    let built = detach_serial(py, |u| {
        formats::read_archive(text).map(|events| archive_columns(u, &events))
    })
    .map_err(value_error)?;
    let out = Columns::new(py);
    out.put_built(built)?;
    Ok(out.into_dict())
}

/// The one-character values of the text column `column` (an empty value
/// is `blank`).
fn chars(t: &Table<'_>, column: &str, blank: char) -> PyResult<Vec<char>> {
    t.text(column)?
        .iter()
        .map(|s| {
            let mut it = s.unwrap_or_default().chars();
            match (it.next(), it.next()) {
                (None, _) => Ok(blank),
                (Some(c), None) => Ok(c),
                _ => Err(value_error(format!(
                    "{}: one character per value",
                    t.label(column)
                ))),
            }
        })
        .collect()
}

/// The columns of an archive dict.
fn archive_table<'py>(columns: &Bound<'py, PyDict>) -> Table<'py> {
    Table::new("archive", columns).missing_message(|c| format!("missing archive column {c:?}"))
}

/// The `(n, 3)` column `column` of error axes, a view (its rows are
/// counted with the other columns before anything is copied).
fn axes<'a>(t: &'a Table<'_>, column: &str) -> PyResult<ArrayView2<'a, f64>> {
    let a = t.f64_2d(column)?;
    if a.ncols() != 3 {
        return Err(value_error(format!(
            "{} must have shape (n, 3), not {:?}",
            t.label(column),
            a.dim()
        )));
    }
    Ok(a)
}

/// The values of a text column without nulls, borrowed.
fn texts(s: &Strings) -> Vec<&str> {
    s.iter().map(Option::unwrap_or_default).collect()
}

/// A text column of `n` values without nulls ([`Strings`]: an Arrow string
/// array, such as the readers return, a pandas ``str`` Series, a list or a
/// numpy ``U`` array), its length checked before it is copied.
fn text_column(obj: &Bound<'_, PyAny>, name: &str, n: usize) -> PyResult<Vec<String>> {
    let len = obj.len().map_err(|e| value_error(format!("{name}: {e}")))?;
    if len != n {
        return Err(value_error(format!(
            "{name}: must have length {n}, got {len}"
        )));
    }
    Strings::extract_owned(obj, name)
}

/// Write a Y2000 archive (phase) file from columns as returned by
/// :func:`read_archive`: per event ``header_*`` (``header_error_*`` of
/// shape ``(n, 3)``), ``has_terminator`` and ``terminator_*``, and per
/// station line ``phase_event`` (event index, non-decreasing),
/// ``phase_*``, ``has_p``/``has_s`` and ``p_*``/``s_*``. Only the input
/// fields are written (times, epicenters, depths, event IDs, codes,
/// remarks, weight codes and fix codes), as a phase file for locating;
/// the other columns must be present but are not written. Depths,
/// distances and errors are metres. Errors name a column as
/// ``archive['column']``.
#[pyfunction]
fn write_archive(py: Python<'_>, columns: &Bound<'_, PyDict>) -> PyResult<String> {
    // The event columns.
    let h = archive_table(columns);
    let (minute, sec, lat, lon, depth) = (
        h.f64("header_minute")?,
        h.f64("header_seconds")?,
        h.f64("header_latitude")?,
        h.f64("header_longitude")?,
        h.f64("header_depth")?,
    );
    let (nw, gap, dmin, rms) = (
        h.i64("header_n_weighted")?,
        h.f64("header_gap")?,
        h.f64("header_min_distance")?,
        h.f64("header_rms")?,
    );
    let (az, dip, size) = (
        axes(&h, "header_error_azimuth")?,
        axes(&h, "header_error_dip")?,
        axes(&h, "header_error_length")?,
    );
    let (remark, nws, erh, erz, nvr) = (
        chars(&h, "header_remark", ' ')?,
        h.i64("header_n_s_weighted")?,
        h.f64("header_erh")?,
        h.f64("header_erz")?,
        h.i64("header_n_valid")?,
    );
    let (model, id, datum, geoid) = (
        h.text("header_crust_model")?,
        h.i64("header_event_id")?,
        h.f64("header_datum")?,
        h.f64("header_geoid_depth")?,
    );
    let (has_term, th, tm, ts) = (
        h.bool("has_terminator")?,
        h.i64("terminator_hour")?,
        h.i64("terminator_minute")?,
        h.f64("terminator_seconds")?,
    );
    let (tlat, tlon, tdep, tfix, tid) = (
        h.f64("terminator_latitude")?,
        h.f64("terminator_longitude")?,
        h.f64("terminator_depth")?,
        chars(&h, "terminator_fix", ' ')?,
        h.i64("terminator_event_id")?,
    );
    let ne = h.same_len(MAX_EVENTS)?;
    let model = texts(&model);
    let build_events = move || -> Vec<ArchiveEvent> {
        (0..ne)
            .map(|i| ArchiveEvent {
                header: ArchiveHeader {
                    minute: minute[i],
                    seconds: sec[i],
                    latitude: lat[i],
                    longitude: lon[i],
                    depth: km(depth[i]),
                    n_weighted: nw[i],
                    gap: gap[i],
                    min_distance: km(dmin[i]),
                    rms: rms[i],
                    error_axes: [0, 1, 2].map(|k| (az[[i, k]], dip[[i, k]], km(size[[i, k]]))),
                    remark: remark[i],
                    n_s_weighted: nws[i],
                    erh: km(erh[i]),
                    erz: km(erz[i]),
                    n_valid: nvr[i],
                    crust_model: model[i].to_string(),
                    event_id: id[i],
                    datum: datum[i],
                    geoid_depth: km(geoid[i]),
                },
                phases: Vec::new(),
                terminator: has_term[i].then(|| ArchiveTerminator {
                    hour: th[i],
                    minute: tm[i],
                    seconds: ts[i],
                    latitude: tlat[i],
                    longitude: tlon[i],
                    depth: km(tdep[i]),
                    fix: tfix[i],
                    event_id: tid[i],
                }),
            })
            .collect()
    };

    // The station-line columns.
    let p = archive_table(columns);
    let (event, line) = (p.i64("phase_event")?, p.i64("phase_line")?);
    let (sta, net, comp, cha, loc) = (
        p.text("phase_station")?,
        p.text("phase_network")?,
        p.text("phase_component")?,
        p.text("phase_channel")?,
        p.text("phase_location")?,
    );
    let (minute, dist, takeoff, azimuth) = (
        p.f64("phase_minute")?,
        p.f64("phase_distance")?,
        p.f64("phase_takeoff")?,
        p.f64("phase_azimuth")?,
    );
    let mut readings = Vec::new();
    for prefix in ["p", "s"] {
        let column = |k: &str| format!("{prefix}_{k}");
        readings.push((
            p.bool(&format!("has_{prefix}"))?,
            p.text(&column("remark"))?,
            p.i64(&column("weight_code"))?,
            [
                p.f64(&column("time"))?,
                p.f64(&column("residual"))?,
                p.f64(&column("weight"))?,
                p.f64(&column("delay"))?,
                p.f64(&column("importance"))?,
            ],
        ));
    }
    let np = p.same_len(MAX_PICKS)?;
    let readings: Vec<_> = readings
        .iter()
        .map(|(has, remark, code, values)| (*has, texts(remark), *code, *values))
        .collect();
    let (sta, net, comp, cha, loc) = (
        texts(&sta),
        texts(&net),
        texts(&comp),
        texts(&cha),
        texts(&loc),
    );
    // The rows are built and written without the GIL.
    py.detach(|| {
        let mut events = build_events();
        let readings: Vec<Vec<Option<ArchiveReading>>> = readings
            .iter()
            .map(
                |(has, remark, code, [time, residual, weight, delay, importance])| {
                    (0..np)
                        .map(|i| {
                            has[i].then(|| ArchiveReading {
                                remark: remark[i].to_string(),
                                weight_code: code[i],
                                time: time[i],
                                residual: residual[i],
                                weight: weight[i],
                                delay: delay[i],
                                importance: importance[i],
                            })
                        })
                        .collect()
                },
            )
            .collect();
        let mut last = 0;
        for i in 0..np {
            let e = event[i];
            if e < last || e >= ne as i64 {
                return Err(
                    "phase_event: must be non-decreasing event indices below the number of events"
                        .to_string(),
                );
            }
            last = e;
            events[e as usize].phases.push(ArchivePhase {
                line: line[i],
                station: sta[i].to_string(),
                network: net[i].to_string(),
                component1: comp[i].to_string(),
                channel: cha[i].to_string(),
                location: loc[i].to_string(),
                minute: minute[i],
                p: readings[0][i].clone(),
                s: readings[1][i].clone(),
                distance: km(dist[i]),
                takeoff: takeoff[i],
                azimuth: azimuth[i],
            });
        }
        formats::write_archive(&events).map_err(|e| e.to_string())
    })
    .map_err(value_error)
}

/// Station, pick and trial arrays for :func:`locate` from the texts of a
/// station file, an archive (phase) file and optionally a delay file, as
/// Hypoinverse matches them (``letters`` as the ``LET`` command; trials
/// from ``"none"``, ``"terminator"`` or ``"header"`` lines). Returns a
/// dict of columns, including ``pick_line`` (station line within the
/// event) and the skipped lines (``skipped_event``, ``skipped_line``).
/// ``trial_model_depth`` is metres.
#[pyfunction]
#[pyo3(signature = (stations, archive, *, delays="", letters=(5, 2, 3, 2), trials="terminator"))]
fn read_dataset<'py>(
    py: Python<'py>,
    stations: &str,
    archive: &str,
    delays: &str,
    letters: (i64, i64, i64, i64),
    trials: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let source = match trials {
        "none" => TrialSource::None,
        "terminator" => TrialSource::Terminator,
        "header" => TrialSource::Header,
        other => {
            return Err(value_error(format!(
                "trials: must be \"none\", \"terminator\" or \"header\", got {other:?}"
            )));
        }
    };
    let letters = Letters {
        station: letters.0,
        network: letters.1,
        channel: letters.2,
        location: letters.3,
    };
    // the files are parsed and matched without the GIL
    let mut d = py
        .detach(|| {
            let st = formats::read_stations(stations)?;
            let ev = formats::read_archive(archive)?;
            let de = formats::read_delays(delays)?;
            formats::build_dataset(&st, &de, &ev, letters, source)
        })
        .map_err(value_error)?;
    to_m(&mut d.trial_depth);
    let out = columns!(py, d;
        "station_latitude" => latitude, "station_longitude" => longitude,
        "station_elevation" => elevation, "station_p_delay" => p_delay,
        "station_weight" => weight, "station_site" => site, event_offsets, pick_station,
        pick_phase, pick_time, pick_weight_code, pick_line, trial_latitude, trial_longitude,
        "trial_model_depth" => trial_depth, trial_origin_time, trial_fix, skipped_event,
        skipped_line,
    );
    Ok(out.into_dict())
}

/// Epicentral distances (m) and azimuths (degrees clockwise from north,
/// 0 to 360) from epicenters to stations, as Hypoinverse computes
/// them (all arrays of one length, degrees).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn distance_azimuth<'py>(
    py: Python<'py>,
    latitude: PyReadonlyArray1<'py, f64>,
    longitude: PyReadonlyArray1<'py, f64>,
    station_latitude: PyReadonlyArray1<'py, f64>,
    station_longitude: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let (a, b) = (view(&latitude, "latitude")?, view(&longitude, "longitude")?);
    let c = view(&station_latitude, "station_latitude")?;
    let d = view(&station_longitude, "station_longitude")?;
    let n = rows_checked(
        &[
            ("latitude", &a),
            ("longitude", &b),
            ("station_latitude", &c),
            ("station_longitude", &d),
        ],
        MAX_ROWS,
    )?;
    let (dist, az): (Vec<f64>, Vec<f64>) = detach(py, || {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let (dist, az) = seis_hypoinverse::distance_azimuth(a[i], b[i], c[i], d[i]);
                (m(dist), az.rem_euclid(360.0))
            })
            .unzip()
    })?;
    Ok((dist.into_pyarray(py), az.into_pyarray(py)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCrustModel>()?;
    functions!(m;
        defaults, check_params, locate, trial_datums, read_stations, write_stations,
        read_delays, write_delays, read_crh, write_crh, read_crt, write_crt, read_archive,
        write_archive, read_dataset, distance_azimuth,
    );
    m.add("DEFAULTS", all_defaults(m.py())?)?;
    // Centiseconds after the P's minute that an S on its phase card may have.
    m.add("CARD_CENTISECONDS", CARD_CENTISECONDS)?;
    Ok(())
}
