//! Bindings of the Hypoinverse rewrite (``aseis._aseis.hypoinverse``).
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

use std::sync::Arc;

use aseis_hypoinverse::formats::{
    self, ArchiveEvent, ArchiveHeader, ArchivePhase, ArchiveReading, ArchiveTerminator,
    DelayRecord, Letters, StationRecord, TrialSource,
};
use aseis_hypoinverse::{
    CARD_CENTISECONDS, Config, CrustModel, DistanceWeighting, GradientOverHalfspace, LayeredModel,
    LinearGradient, Locations, MAX_EVENTS, MAX_PICKS, MAX_STATIONS, MAX_TRIAL_DEPTHS, Picks,
    ResidualWeighting, SModel, Stations, TableGrid, TravelTimeTable, Trials, VelocityModel,
};
use numpy::ndarray::{Array2, ArrayView1};
use numpy::{Element, IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use crate::common::{
    Addresses, Columns, MAX_ROWS, Strings, detach, limit, rows_checked, same_len, value_error,
    view, view_opt,
};

/// A P or S velocity model of one of the four supported types (shared,
/// not copied, by every call that uses it).
#[pyclass(frozen, name = "CrustModel", module = "aseis._aseis.hypoinverse")]
struct PyCrustModel(Arc<VelocityModel>);

fn wrap(model: VelocityModel) -> PyResult<PyCrustModel> {
    model.validate().map_err(value_error)?;
    Ok(PyCrustModel(Arc::new(model)))
}

#[pymethods]
impl PyCrustModel {
    /// Homogeneous layers (CRH): layer ``velocity`` (km/s) and ``top``
    /// depths (km below the model surface, starting at 0, increasing).
    /// Velocities are at least 0.001 km/s.
    #[staticmethod]
    fn layered(
        velocity: PyReadonlyArray1<'_, f64>,
        top: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Self> {
        let m = LayeredModel::new(view(&velocity, "velocity")?, view(&top, "top")?)
            .map_err(value_error)?;
        wrap(VelocityModel::Layered(m))
    }

    /// Linear velocity increase with depth (CRL): ``velocity`` (km/s) at
    /// ``reference_elevation`` (km above sea level), at least 0.001 km/s,
    /// and ``gradient`` (1/s). With ``use_station_elevation`` rays start at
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
            reference_elevation,
            velocity,
            gradient,
            use_station_elevation,
        }))
    }

    /// A gradient layer over a half space (CRV): ``sea_level_velocity``
    /// (km/s), ``gradient`` (1/s), layer ``thickness`` (km below sea level)
    /// and ``halfspace_velocity`` (km/s), with ``reference_elevation`` (km
    /// above sea level) the model top. The velocity there is at least 0.001
    /// km/s. With ``use_station_elevation`` rays start at the station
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
                sea_level_velocity,
                gradient,
                thickness,
                halfspace_velocity,
                reference_elevation,
                use_station_elevation,
            },
        ))
    }

    /// Travel-time table (CRT). ``grid`` holds the spacings and interval
    /// counts ``dd1, nd1, dd2, nd2, dz1, nz1, dz2, nz2``; ``kdhr`` has one
    /// value per table depth and ``kt`` the condensed times, shape
    /// ``(nz1 + nz2 + 1, nd1 + nd2 + 1)``.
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
            dd1,
            nd1,
            dd2,
            nd2,
            dz1,
            nz1,
            dz2,
            nz2,
        };
        let t = TravelTimeTable::new(
            name,
            redv,
            view(&depths, "depths")?,
            view(&velocities, "velocities")?,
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

    /// Smallest allowed source depth (km, model depth).
    #[getter]
    fn min_depth(&self) -> f64 {
        // + 0.0 turns -0.0 into 0.0.
        self.0.min_depth() + 0.0
    }

    /// The model's parameters, as accepted by its constructor.
    fn parameters<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        match &*self.0 {
            VelocityModel::Layered(m) => {
                out.set_item("velocity", m.velocity().to_vec().into_pyarray(py))?;
                out.set_item("top", m.top().to_vec().into_pyarray(py))?;
            }
            VelocityModel::Table(t) => {
                let g = t.grid();
                out.set_item("name", t.name())?;
                out.set_item("redv", t.redv())?;
                out.set_item("depths", t.depths().to_vec().into_pyarray(py))?;
                out.set_item("velocities", t.velocities().to_vec().into_pyarray(py))?;
                out.set_item(
                    "grid",
                    (g.dd1, g.nd1, g.dd2, g.nd2, g.dz1, g.nz1, g.dz2, g.nz2),
                )?;
                let kdhr: Vec<i64> = t.kdhr().iter().map(|&k| i64::from(k)).collect();
                out.set_item("kdhr", kdhr.into_pyarray(py))?;
                out.set_item("kt", t.kt().mapv(i64::from).into_pyarray(py))?;
            }
            VelocityModel::Gradient(g) => {
                out.set_item("velocity", g.velocity)?;
                out.set_item("gradient", g.gradient)?;
                out.set_item("reference_elevation", g.reference_elevation)?;
                out.set_item("use_station_elevation", g.use_station_elevation)?;
            }
            VelocityModel::GradientOverHalfspace(g) => {
                out.set_item("sea_level_velocity", g.sea_level_velocity)?;
                out.set_item("gradient", g.gradient)?;
                out.set_item("thickness", g.thickness)?;
                out.set_item("halfspace_velocity", g.halfspace_velocity)?;
                out.set_item("reference_elevation", g.reference_elevation)?;
                out.set_item("use_station_elevation", g.use_station_elevation)?;
            }
        }
        Ok(out)
    }

    /// Rays from sources at ``depth`` (km, model depth) to stations at
    /// epicentral ``distance`` (km) and ``elevation`` (m above sea level).
    /// Returns a dict of ``time`` (s), ``dtdr`` (s/km), ``dtdz`` (s/km),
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
        let rays: Vec<_> = detach(py, || {
            (0..n)
                .into_par_iter()
                .map(|i| {
                    if legacy_hypoinverse141 {
                        model.legacy_ray(x[i], z[i], e[i])
                    } else {
                        model.ray(x[i], z[i], e[i])
                    }
                })
                .collect()
        })?;
        let column = |f: fn(&aseis_hypoinverse::Ray) -> f64| -> Vec<f64> {
            rays.iter()
                .map(|r| r.as_ref().map_or(f64::NAN, f))
                .collect()
        };
        let out = Columns::new(py);
        out.put("time", column(|r| r.time))?
            .put("dtdr", column(|r| r.dtdr))?
            .put("dtdz", column(|r| r.dtdz))?
            .put("takeoff", column(|r| r.takeoff))?
            .put(
                "valid",
                rays.iter().map(Option::is_some).collect::<Vec<_>>(),
            )?;
        Ok(out.into_dict())
    }

    fn __repr__(&self) -> String {
        format!("CrustModel(kind={:?})", self.kind())
    }
}

/// Apply `$m` to the settings of [`Config`], in groups: top-level fields,
/// `damping` fields and the weighting fields (4-tuples). The one list of
/// settings for [`config`] and [`defaults`].
macro_rules! settings {
    ($m:ident) => {
        $m!(
            [
                trial_depths,
                fix_depth,
                min_stations,
                reading_error,
                rms_error_factor,
                max_iterations,
                min_adjustment,
                min_rms_change,
                keep_weak_events,
                s_weight,
                code_weights,
                min_datum_elevation,
                legacy_hypoinverse141
            ],
            [dxfix, dzmax, dzair, damp, eigtol, rback, bacfac, dxmax, d2far],
            [
                distance_weighting,
                initial_distance_weighting,
                residual_weighting
            ]
        )
    };
}

/// A weighting setting as `(start_iteration, cutoff, factor1, factor2)`.
trait Weighting: Sized {
    fn tuple(&self) -> (i64, f64, f64, f64);
    fn from_tuple(t: (i64, f64, f64, f64)) -> Self;
}

macro_rules! weighting {
    ($t:ty) => {
        impl Weighting for $t {
            fn tuple(&self) -> (i64, f64, f64, f64) {
                (
                    self.start_iteration,
                    self.cutoff,
                    self.factor1,
                    self.factor2,
                )
            }
            fn from_tuple(t: (i64, f64, f64, f64)) -> Self {
                Self {
                    start_iteration: t.0,
                    cutoff: t.1,
                    factor1: t.2,
                    factor2: t.3,
                }
            }
        }
    };
}
weighting!(DistanceWeighting);
weighting!(ResidualWeighting);

fn setting<'py, T: FromPyObjectOwned<'py>>(v: &Bound<'py, PyAny>, key: &str) -> PyResult<T> {
    v.extract::<T>().map_err(|e| {
        let e: PyErr = e.into();
        value_error(format!("{key}: {e}"))
    })
}

/// The configuration: the aseis defaults (or Hypoinverse's own with
/// `hypoinverse`) with the given settings (flat keyword arguments).
fn config(settings: Option<&Bound<'_, PyDict>>, hypoinverse: bool) -> PyResult<Config> {
    let mut c = if hypoinverse {
        Config::hypoinverse()
    } else {
        Config::default()
    };
    let Some(settings) = settings else {
        return Ok(c);
    };
    for (key, v) in settings.iter() {
        let key: String = key.extract()?;
        if v.is_none() {
            continue;
        }
        macro_rules! parse {
            ([$($f:ident),*], [$($d:ident),*], [$($w:ident),*]) => {
                match key.as_str() {
                    // Bound the length before extracting a sequence.
                    "trial_depths" if v.len().is_ok_and(|n| n > MAX_TRIAL_DEPTHS) => {
                        return Err(value_error(format!(
                            "trial_depths: more than {MAX_TRIAL_DEPTHS} depths"
                        )));
                    }
                    $(stringify!($f) => c.$f = setting(&v, &key)?,)*
                    $(stringify!($d) => c.damping.$d = setting(&v, &key)?,)*
                    $(stringify!($w) => c.$w = Weighting::from_tuple(setting(&v, &key)?),)*
                    _ => {
                        return Err(PyTypeError::new_err(format!(
                            "got an unexpected keyword argument '{key}'"
                        )));
                    }
                }
            };
        }
        settings!(parse);
    }
    Ok(c)
}

/// The settings with their default values, as flat keyword arguments of
/// :func:`locate`: aseis's defaults (the command file of the reference
/// wrapper), or with ``hypoinverse=True`` the built-in defaults of
/// Hypoinverse 1.41. Weightings are ``(start_iteration, cutoff, factor1,
/// factor2)``.
#[pyfunction]
#[pyo3(signature = (*, hypoinverse=false))]
fn defaults(py: Python<'_>, hypoinverse: bool) -> PyResult<Bound<'_, PyDict>> {
    let c = config(None, hypoinverse)?;
    let out = PyDict::new(py);
    macro_rules! dump {
        ([$($f:ident),*], [$($d:ident),*], [$($w:ident),*]) => {
            $(out.set_item(stringify!($f), c.$f.clone())?;)*
            $(out.set_item(stringify!($d), c.damping.$d)?;)*
            $(out.set_item(stringify!($w), c.$w.tuple())?;)*
        };
    }
    settings!(dump);
    Ok(out)
}

/// P/S velocity ratio when neither `s_model` nor `vp_vs` is given.
const DEFAULT_VP_VS: f64 = 1.73;

/// Pick uncertainties (s) at or below which the catalog API assigns weight
/// codes 0, 1, 2 and 3 (larger ones get code 4, unused).
const WEIGHT_THRESHOLDS: [f64; 4] = [0.05, 0.1, 0.2, 0.4];

/// ``DEFAULTS``: the settings of :func:`defaults`, the S model defaults
/// ``vp_vs`` and ``s_offset``, and the catalog API's ``use_catalog_trial``
/// and ``weight_thresholds``.
fn all_defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let out = defaults(py, false)?;
    out.set_item("vp_vs", DEFAULT_VP_VS)?;
    out.set_item("s_offset", 0.0)?;
    out.set_item("use_catalog_trial", true)?;
    out.set_item("weight_thresholds", WEIGHT_THRESHOLDS.to_vec())?;
    Ok(out)
}

fn location_columns<'py>(py: Python<'py>, r: Locations) -> PyResult<Bound<'py, PyDict>> {
    let out = Columns::new(py);
    // The remark and quality letters (ASCII) as text.
    let letters =
        |v: &[u8]| -> Vec<String> { v.iter().map(|&c| char::from(c).to_string()).collect() };
    out.put_str("remark", &letters(&r.remark))?;
    out.put_str("quality", &letters(&r.quality))?;
    macro_rules! put {
        ([$($v:ident),*], [$($a:ident),*]) => {
            $(out.put(stringify!($v), r.$v)?;)*
            $(out.put_array(stringify!($a), r.$a)?;)*
        };
    }
    put!(
        [
            status,
            invalid_pick,
            origin_time,
            latitude,
            longitude,
            depth,
            model_depth,
            depth_datum,
            datum_stations,
            rms,
            erh,
            erz,
            n_weighted,
            n_s_weighted,
            n_valid,
            gap,
            min_distance,
            iterations,
            n_free,
            stopped_far,
            trial_depth,
            pick_skipped,
            pick_residual,
            pick_weight,
            pick_distance,
            pick_azimuth,
            pick_takeoff,
            pick_travel_time,
            pick_delay,
            pick_importance
        ],
        [
            error_axis_length,
            error_axis_azimuth,
            error_axis_dip,
            covariance,
            singular_values
        ]
    );
    Ok(out.into_dict())
}

/// The P and S models: S from ``s_model`` or from ``vp_vs`` and
/// ``s_offset``. The models are shared, not copied.
fn crust_model(
    p_model: &Bound<'_, PyCrustModel>,
    s_model: Option<&Bound<'_, PyCrustModel>>,
    vp_vs: Option<f64>,
    s_offset: Option<f64>,
) -> PyResult<CrustModel> {
    let p = Arc::clone(&p_model.get().0);
    match (s_model, vp_vs, s_offset) {
        (Some(s), None, None) => Ok(CrustModel::with_s_model(p, Arc::clone(&s.get().0))),
        (None, vp_vs, offset) => Ok(CrustModel {
            p,
            s: SModel::Ratio {
                vp_vs: vp_vs.unwrap_or(DEFAULT_VP_VS),
                offset: offset.unwrap_or(0.0),
            },
        }),
        _ => Err(value_error("give either s_model or vp_vs and s_offset")),
    }
}

/// Locate many events (Hypoinverse's ``LOC``).
///
/// Stations are rows ``station_*``; picks of event ``i`` are rows
/// ``event_offsets[i]:event_offsets[i + 1]`` of ``pick_*``, with
/// ``pick_station`` a station row, ``pick_phase`` 0 (P) or 1 (S),
/// ``pick_time`` absolute times (e.g. epoch seconds) and
/// ``pick_weight_code`` 0-9. Optional ``trial_*`` arrays have one value
/// per event (NaN for none; ``trial_model_depth`` in km, model depth;
/// ``trial_fix`` 0 free, 1 depth, 2 hypocenter, 3 hypocenter and origin
/// time). S travel times come from ``s_model`` or from ``vp_vs`` and
/// ``s_offset``. The keyword ``settings`` override :func:`defaults`.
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
    p_model, s_model=None, vp_vs=None, s_offset=None,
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
    vp_vs: Option<f64>,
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
    let cfg = config(settings, hypoinverse_defaults)?;
    let model = crust_model(p_model, s_model, vp_vs, s_offset)?;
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
    let trials = match (
        a.view_opt(&trial_latitude, "trial_latitude")?,
        a.view_opt(&trial_longitude, "trial_longitude")?,
        a.view_opt(&trial_model_depth, "trial_model_depth")?,
        a.view_opt(&trial_origin_time, "trial_origin_time")?,
        a.view_opt(&trial_fix, "trial_fix")?,
    ) {
        (Some(latitude), Some(longitude), Some(depth), Some(origin_time), Some(fix)) => {
            Some(Trials {
                latitude,
                longitude,
                depth,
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
    let result = detach(py, || {
        aseis_hypoinverse::locate(&cfg, &model, &stations, &picks, trials.as_ref())
    })?
    .map_err(value_error)?;
    let out = location_columns(py, result)?;
    a.attach(&out)?;
    Ok(out)
}

/// Depth datum (m above sea level) of each event at a trial epicenter
/// (``trial_latitude``, ``trial_longitude``, with the trial origin time
/// choosing the event's picks as :func:`locate` does), computed as for a
/// location there: a depth below sea level plus ``datum / 1000`` is the
/// model depth. 0 for gradient models (whose depths are below sea level);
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
    let cfg = config(settings, hypoinverse_defaults)?;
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
        aseis_hypoinverse::trial_datums(&cfg, &model, &stations, &picks, &trials)
    })?
    .map_err(value_error)?;
    Ok(datums.into_pyarray(py))
}

/// Text values as a pyarrow ``large_string`` array (conventions: binding
/// text is Arrow, [`Columns::put_str`]).
fn strings<'py>(
    py: Python<'py>,
    items: impl IntoIterator<Item = String>,
) -> PyResult<Bound<'py, PyAny>> {
    let values: Vec<String> = items.into_iter().collect();
    let columns = Columns::new(py);
    columns.put_str("v", &values)?;
    columns.into_dict().as_any().get_item("v")
}

/// Read a station file (format #2). Returns a dict of columns, text as
/// pyarrow ``large_string``.
#[pyfunction]
fn read_stations<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let recs = py
        .detach(|| formats::read_stations(text))
        .map_err(value_error)?;
    let out = PyDict::new(py);
    out.set_item(
        "station",
        strings(py, recs.iter().map(|r| r.station.clone()))?,
    )?;
    out.set_item(
        "network",
        strings(py, recs.iter().map(|r| r.network.clone()))?,
    )?;
    out.set_item(
        "component",
        strings(py, recs.iter().map(|r| r.component1.clone()))?,
    )?;
    out.set_item(
        "channel",
        strings(py, recs.iter().map(|r| r.channel.clone()))?,
    )?;
    out.set_item(
        "location",
        strings(py, recs.iter().map(|r| r.location.clone()))?,
    )?;
    let col = |f: fn(&StationRecord) -> f64| recs.iter().map(f).collect::<Vec<_>>();
    out.set_item("latitude", col(|r| r.latitude).into_pyarray(py))?;
    out.set_item("longitude", col(|r| r.longitude).into_pyarray(py))?;
    out.set_item("elevation", col(|r| r.elevation).into_pyarray(py))?;
    out.set_item("weight", col(|r| r.weight).into_pyarray(py))?;
    Ok(out)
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
    let recs = py
        .detach(|| formats::read_delays(text))
        .map_err(value_error)?;
    let out = PyDict::new(py);
    out.set_item(
        "station",
        strings(py, recs.iter().map(|r| r.station.clone()))?,
    )?;
    out.set_item(
        "network",
        strings(py, recs.iter().map(|r| r.network.clone()))?,
    )?;
    let delay: Vec<f64> = recs.iter().map(|r| r.delay).collect();
    out.set_item("delay", delay.into_pyarray(py))?;
    Ok(out)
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
/// ``terminator_*``) and per station line (``phase_*``, ``p_*``, ``s_*``).
/// Missing readings have ``has_p``/``has_s`` False, NaN values, weight code
/// -1 and an empty remark; a missing terminator has ``has_terminator``
/// False.
fn archive_columns<'py>(py: Python<'py>, events: &[ArchiveEvent]) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let n = events.len();
    let hdr =
        |f: fn(&ArchiveHeader) -> f64| events.iter().map(|e| f(&e.header)).collect::<Vec<_>>();
    let hdr_i =
        |f: fn(&ArchiveHeader) -> i64| events.iter().map(|e| f(&e.header)).collect::<Vec<_>>();
    out.set_item("header_minute", hdr(|h| h.minute).into_pyarray(py))?;
    out.set_item("header_seconds", hdr(|h| h.seconds).into_pyarray(py))?;
    out.set_item("header_latitude", hdr(|h| h.latitude).into_pyarray(py))?;
    out.set_item("header_longitude", hdr(|h| h.longitude).into_pyarray(py))?;
    out.set_item("header_depth", hdr(|h| h.depth).into_pyarray(py))?;
    out.set_item(
        "header_n_weighted",
        hdr_i(|h| h.n_weighted).into_pyarray(py),
    )?;
    out.set_item("header_gap", hdr(|h| h.gap).into_pyarray(py))?;
    out.set_item(
        "header_min_distance",
        hdr(|h| h.min_distance).into_pyarray(py),
    )?;
    out.set_item("header_rms", hdr(|h| h.rms).into_pyarray(py))?;
    let mut axes = [
        Array2::<f64>::zeros((n, 3)),
        Array2::zeros((n, 3)),
        Array2::zeros((n, 3)),
    ];
    for (i, e) in events.iter().enumerate() {
        for (k, (az, dip, size)) in e.header.error_axes.iter().enumerate() {
            axes[0][[i, k]] = *az;
            axes[1][[i, k]] = *dip;
            axes[2][[i, k]] = *size;
        }
    }
    let [az, dip, size] = axes;
    out.set_item("header_error_azimuth", az.into_pyarray(py))?;
    out.set_item("header_error_dip", dip.into_pyarray(py))?;
    out.set_item("header_error_length", size.into_pyarray(py))?;
    out.set_item(
        "header_remark",
        strings(py, events.iter().map(|e| e.header.remark.to_string()))?,
    )?;
    out.set_item(
        "header_n_s_weighted",
        hdr_i(|h| h.n_s_weighted).into_pyarray(py),
    )?;
    out.set_item("header_erh", hdr(|h| h.erh).into_pyarray(py))?;
    out.set_item("header_erz", hdr(|h| h.erz).into_pyarray(py))?;
    out.set_item("header_n_valid", hdr_i(|h| h.n_valid).into_pyarray(py))?;
    out.set_item(
        "header_crust_model",
        strings(py, events.iter().map(|e| e.header.crust_model.clone()))?,
    )?;
    out.set_item("header_event_id", hdr_i(|h| h.event_id).into_pyarray(py))?;
    out.set_item("header_datum", hdr(|h| h.datum).into_pyarray(py))?;
    out.set_item(
        "header_geoid_depth",
        hdr(|h| h.geoid_depth).into_pyarray(py),
    )?;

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
    let has_term: Vec<bool> = events.iter().map(|e| e.terminator.is_some()).collect();
    out.set_item("has_terminator", has_term.into_pyarray(py))?;
    out.set_item("terminator_hour", term_i(|t| t.hour).into_pyarray(py))?;
    out.set_item("terminator_minute", term_i(|t| t.minute).into_pyarray(py))?;
    out.set_item("terminator_seconds", term(|t| t.seconds).into_pyarray(py))?;
    out.set_item("terminator_latitude", term(|t| t.latitude).into_pyarray(py))?;
    out.set_item(
        "terminator_longitude",
        term(|t| t.longitude).into_pyarray(py),
    )?;
    out.set_item("terminator_depth", term(|t| t.depth).into_pyarray(py))?;
    out.set_item(
        "terminator_fix",
        strings(
            py,
            events.iter().map(|e| {
                e.terminator
                    .as_ref()
                    .map_or_else(String::new, |t| t.fix.to_string())
            }),
        )?,
    )?;
    out.set_item(
        "terminator_event_id",
        term_i(|t| t.event_id).into_pyarray(py),
    )?;

    let phases: Vec<(i64, &ArchivePhase)> = events
        .iter()
        .enumerate()
        .flat_map(|(i, e)| e.phases.iter().map(move |p| (i as i64, p)))
        .collect();
    let ph = |f: fn(&ArchivePhase) -> f64| phases.iter().map(|(_, p)| f(p)).collect::<Vec<_>>();
    let ph_s =
        |f: fn(&ArchivePhase) -> &str| strings(py, phases.iter().map(|(_, p)| f(p).to_string()));
    out.set_item(
        "phase_event",
        phases
            .iter()
            .map(|(i, _)| *i)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    out.set_item(
        "phase_line",
        phases
            .iter()
            .map(|(_, p)| p.line)
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    out.set_item("phase_station", ph_s(|p| &p.station)?)?;
    out.set_item("phase_network", ph_s(|p| &p.network)?)?;
    out.set_item("phase_component", ph_s(|p| &p.component1)?)?;
    out.set_item("phase_channel", ph_s(|p| &p.channel)?)?;
    out.set_item("phase_location", ph_s(|p| &p.location)?)?;
    out.set_item("phase_minute", ph(|p| p.minute).into_pyarray(py))?;
    out.set_item("phase_distance", ph(|p| p.distance).into_pyarray(py))?;
    out.set_item("phase_takeoff", ph(|p| p.takeoff).into_pyarray(py))?;
    out.set_item("phase_azimuth", ph(|p| p.azimuth).into_pyarray(py))?;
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
        out.set_item(format!("has_{prefix}"), has.into_pyarray(py))?;
        out.set_item(
            format!("{prefix}_remark"),
            strings(
                py,
                phases
                    .iter()
                    .map(|(_, p)| get(p).map_or_else(String::new, |r| r.remark.clone())),
            )?,
        )?;
        let codes: Vec<i64> = phases
            .iter()
            .map(|(_, p)| get(p).map_or(-1, |r| r.weight_code))
            .collect();
        out.set_item(format!("{prefix}_weight_code"), codes.into_pyarray(py))?;
        out.set_item(format!("{prefix}_time"), rd(|r| r.time).into_pyarray(py))?;
        out.set_item(
            format!("{prefix}_residual"),
            rd(|r| r.residual).into_pyarray(py),
        )?;
        out.set_item(
            format!("{prefix}_weight"),
            rd(|r| r.weight).into_pyarray(py),
        )?;
        out.set_item(format!("{prefix}_delay"), rd(|r| r.delay).into_pyarray(py))?;
        out.set_item(
            format!("{prefix}_importance"),
            rd(|r| r.importance).into_pyarray(py),
        )?;
    }
    Ok(out)
}

/// Read a Y2000 archive (phase) file into columns (see
/// :func:`write_archive` for the layout), text as pyarrow ``large_string``.
#[pyfunction]
fn read_archive<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let events = py
        .detach(|| formats::read_archive(text))
        .map_err(value_error)?;
    archive_columns(py, &events)
}

/// Typed access to the columns of an archive dict.
struct ArchiveColumns<'a, 'py> {
    d: &'a Bound<'py, PyDict>,
}

impl<'py> ArchiveColumns<'_, 'py> {
    fn item(&self, key: &str) -> PyResult<Bound<'py, PyAny>> {
        self.d
            .get_item(key)?
            .ok_or_else(|| value_error(format!("missing archive column {key:?}")))
    }

    /// A numeric column of length `n`, checked before it is copied.
    fn array<T: Element + Copy>(&self, key: &str, n: usize) -> PyResult<Vec<T>> {
        let a: PyReadonlyArray1<'py, T> = self
            .item(key)?
            .extract()
            .map_err(|e| value_error(format!("archive column {key:?}: {e}")))?;
        let a = view(&a, key)?;
        if a.len() != n {
            return Err(value_error(format!(
                "archive column {key:?} must have length {n}"
            )));
        }
        Ok(a.to_vec())
    }

    fn f64(&self, key: &str, n: usize) -> PyResult<Vec<f64>> {
        self.array(key, n)
    }

    fn i64(&self, key: &str, n: usize) -> PyResult<Vec<i64>> {
        self.array(key, n)
    }

    fn bool(&self, key: &str, n: usize) -> PyResult<Vec<bool>> {
        self.array(key, n)
    }

    /// The length of a text column (at most `limit`), the row count of
    /// its table.
    fn count(&self, key: &str, max: usize) -> PyResult<usize> {
        limit(
            &format!("the length of archive column {key:?}"),
            self.item(key)?.len()?,
            max,
        )
    }

    fn str(&self, key: &str, n: usize) -> PyResult<Vec<String>> {
        text_column(&self.item(key)?, key, n)
    }

    fn char(&self, key: &str, n: usize, blank: char) -> PyResult<Vec<char>> {
        self.str(key, n)?
            .into_iter()
            .map(|s| {
                let mut it = s.chars();
                match (it.next(), it.next()) {
                    (None, _) => Ok(blank),
                    (Some(c), None) => Ok(c),
                    _ => Err(value_error(format!(
                        "archive column {key:?}: one character per value"
                    ))),
                }
            })
            .collect()
    }

    fn axes(&self, key: &str, n: usize) -> PyResult<Vec<[f64; 3]>> {
        let a: PyReadonlyArray2<'py, f64> = self
            .item(key)?
            .extract()
            .map_err(|e| value_error(format!("archive column {key:?}: {e}")))?;
        let a = view(&a, key)?;
        if a.dim() != (n, 3) {
            return Err(value_error(format!(
                "archive column {key:?} must have shape ({n}, 3)"
            )));
        }
        Ok(a.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect())
    }
}

/// A text column of `n` values without nulls ([`Strings`]: an Arrow string
/// array, such as the readers return, a pandas ``str`` Series, a list or a
/// numpy ``U`` array), its length checked before it is copied.
fn text_column(obj: &Bound<'_, PyAny>, name: &str, n: usize) -> PyResult<Vec<String>> {
    let len = obj.len().map_err(|e| value_error(format!("{name}: {e}")))?;
    if len != n {
        return Err(value_error(format!(
            "{name} must have length {n}, got {len}"
        )));
    }
    let column = Strings::extract_valid(obj, name)?;
    Ok(column
        .iter()
        .map(|s| s.unwrap_or_default().to_string())
        .collect())
}

/// Write a Y2000 archive (phase) file from columns as returned by
/// :func:`read_archive`: per event ``header_*`` (``header_error_*`` of
/// shape ``(n, 3)``), ``has_terminator`` and ``terminator_*``, and per
/// station line ``phase_event`` (event index, non-decreasing),
/// ``phase_*``, ``has_p``/``has_s`` and ``p_*``/``s_*``. Only the input
/// fields are written (times, epicenters, depths, event IDs, codes,
/// remarks, weight codes and fix codes), as a phase file for locating;
/// the other columns must be present but are not written.
#[pyfunction]
fn write_archive(py: Python<'_>, columns: &Bound<'_, PyDict>) -> PyResult<String> {
    let c = ArchiveColumns { d: columns };
    let ne = c.count("header_crust_model", MAX_EVENTS)?;
    let n = c.f64("header_minute", ne)?;
    let (az, dip, size) = (
        c.axes("header_error_azimuth", ne)?,
        c.axes("header_error_dip", ne)?,
        c.axes("header_error_length", ne)?,
    );
    let (sec, lat, lon, depth) = (
        c.f64("header_seconds", ne)?,
        c.f64("header_latitude", ne)?,
        c.f64("header_longitude", ne)?,
        c.f64("header_depth", ne)?,
    );
    let (nw, gap, dmin, rms) = (
        c.i64("header_n_weighted", ne)?,
        c.f64("header_gap", ne)?,
        c.f64("header_min_distance", ne)?,
        c.f64("header_rms", ne)?,
    );
    let (remark, nws, erh, erz) = (
        c.char("header_remark", ne, ' ')?,
        c.i64("header_n_s_weighted", ne)?,
        c.f64("header_erh", ne)?,
        c.f64("header_erz", ne)?,
    );
    let (nvr, model, id, datum, geoid) = (
        c.i64("header_n_valid", ne)?,
        c.str("header_crust_model", ne)?,
        c.i64("header_event_id", ne)?,
        c.f64("header_datum", ne)?,
        c.f64("header_geoid_depth", ne)?,
    );
    let has_term = c.bool("has_terminator", ne)?;
    let (th, tm, ts) = (
        c.i64("terminator_hour", ne)?,
        c.i64("terminator_minute", ne)?,
        c.f64("terminator_seconds", ne)?,
    );
    let (tlat, tlon, tdep, tfix, tid) = (
        c.f64("terminator_latitude", ne)?,
        c.f64("terminator_longitude", ne)?,
        c.f64("terminator_depth", ne)?,
        c.char("terminator_fix", ne, ' ')?,
        c.i64("terminator_event_id", ne)?,
    );
    let mut events: Vec<ArchiveEvent> = (0..ne)
        .map(|i| ArchiveEvent {
            header: ArchiveHeader {
                minute: n[i],
                seconds: sec[i],
                latitude: lat[i],
                longitude: lon[i],
                depth: depth[i],
                n_weighted: nw[i],
                gap: gap[i],
                min_distance: dmin[i],
                rms: rms[i],
                error_axes: [0, 1, 2].map(|k| (az[i][k], dip[i][k], size[i][k])),
                remark: remark[i],
                n_s_weighted: nws[i],
                erh: erh[i],
                erz: erz[i],
                n_valid: nvr[i],
                crust_model: model[i].clone(),
                event_id: id[i],
                datum: datum[i],
                geoid_depth: geoid[i],
            },
            phases: Vec::new(),
            terminator: has_term[i].then(|| ArchiveTerminator {
                hour: th[i],
                minute: tm[i],
                seconds: ts[i],
                latitude: tlat[i],
                longitude: tlon[i],
                depth: tdep[i],
                fix: tfix[i],
                event_id: tid[i],
            }),
        })
        .collect();

    let np = c.count("phase_station", MAX_PICKS)?;
    let event = c.i64("phase_event", np)?;
    let (line, sta, net, comp, cha, loc) = (
        c.i64("phase_line", np)?,
        c.str("phase_station", np)?,
        c.str("phase_network", np)?,
        c.str("phase_component", np)?,
        c.str("phase_channel", np)?,
        c.str("phase_location", np)?,
    );
    let (minute, dist, takeoff, azimuth) = (
        c.f64("phase_minute", np)?,
        c.f64("phase_distance", np)?,
        c.f64("phase_takeoff", np)?,
        c.f64("phase_azimuth", np)?,
    );
    let mut readings = Vec::new();
    for prefix in ["p", "s"] {
        let has = c.bool(&format!("has_{prefix}"), np)?;
        let remark = c.str(&format!("{prefix}_remark"), np)?;
        let code = c.i64(&format!("{prefix}_weight_code"), np)?;
        let cols: Vec<Vec<f64>> = ["time", "residual", "weight", "delay", "importance"]
            .iter()
            .map(|k| c.f64(&format!("{prefix}_{k}"), np))
            .collect::<PyResult<_>>()?;
        readings.push(
            (0..np)
                .map(|i| {
                    has[i].then(|| ArchiveReading {
                        remark: remark[i].clone(),
                        weight_code: code[i],
                        time: cols[0][i],
                        residual: cols[1][i],
                        weight: cols[2][i],
                        delay: cols[3][i],
                        importance: cols[4][i],
                    })
                })
                .collect::<Vec<_>>(),
        );
    }
    let mut last = 0;
    for i in 0..np {
        let e = event[i];
        if e < last || e >= ne as i64 {
            return Err(value_error(
                "phase_event must be non-decreasing event indices below the number of events",
            ));
        }
        last = e;
        events[e as usize].phases.push(ArchivePhase {
            line: line[i],
            station: sta[i].clone(),
            network: net[i].clone(),
            component1: comp[i].clone(),
            channel: cha[i].clone(),
            location: loc[i].clone(),
            minute: minute[i],
            p: readings[0][i].clone(),
            s: readings[1][i].clone(),
            distance: dist[i],
            takeoff: takeoff[i],
            azimuth: azimuth[i],
        });
    }
    py.detach(|| formats::write_archive(&events))
        .map_err(value_error)
}

/// Station, pick and trial arrays for :func:`locate` from the texts of a
/// station file, an archive (phase) file and optionally a delay file, as
/// Hypoinverse matches them (``letters`` as the ``LET`` command; trials
/// from ``"none"``, ``"terminator"`` or ``"header"`` lines). Returns a
/// dict of columns, including ``pick_line`` (station line within the
/// event) and the skipped lines (``skipped_event``, ``skipped_line``).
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
                "trials must be \"none\", \"terminator\" or \"header\", got {other:?}"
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
    let d = py
        .detach(|| {
            let st = formats::read_stations(stations)?;
            let ev = formats::read_archive(archive)?;
            let de = formats::read_delays(delays)?;
            formats::build_dataset(&st, &de, &ev, letters, source)
        })
        .map_err(value_error)?;
    let out = PyDict::new(py);
    macro_rules! put {
        ($($src:ident => $name:literal),*) => {
            $(out.set_item($name, d.$src.into_pyarray(py))?;)*
        };
    }
    put!(
        latitude => "station_latitude",
        longitude => "station_longitude",
        elevation => "station_elevation",
        p_delay => "station_p_delay",
        weight => "station_weight",
        site => "station_site",
        event_offsets => "event_offsets",
        pick_station => "pick_station",
        pick_phase => "pick_phase",
        pick_time => "pick_time",
        pick_weight_code => "pick_weight_code",
        pick_line => "pick_line",
        trial_latitude => "trial_latitude",
        trial_longitude => "trial_longitude",
        trial_depth => "trial_model_depth",
        trial_origin_time => "trial_origin_time",
        trial_fix => "trial_fix",
        skipped_event => "skipped_event",
        skipped_line => "skipped_line"
    );
    Ok(out)
}

/// Epicentral distances (km) and azimuths (degrees clockwise from north,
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
                let (dist, az) = aseis_hypoinverse::distance_azimuth(a[i], b[i], c[i], d[i]);
                (dist, az.rem_euclid(360.0))
            })
            .unzip()
    })?;
    Ok((dist.into_pyarray(py), az.into_pyarray(py)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCrustModel>()?;
    m.add_function(wrap_pyfunction!(defaults, m)?)?;
    m.add_function(wrap_pyfunction!(locate, m)?)?;
    m.add_function(wrap_pyfunction!(trial_datums, m)?)?;
    m.add_function(wrap_pyfunction!(read_stations, m)?)?;
    m.add_function(wrap_pyfunction!(write_stations, m)?)?;
    m.add_function(wrap_pyfunction!(read_delays, m)?)?;
    m.add_function(wrap_pyfunction!(write_delays, m)?)?;
    m.add_function(wrap_pyfunction!(read_crh, m)?)?;
    m.add_function(wrap_pyfunction!(write_crh, m)?)?;
    m.add_function(wrap_pyfunction!(read_crt, m)?)?;
    m.add_function(wrap_pyfunction!(write_crt, m)?)?;
    m.add_function(wrap_pyfunction!(read_archive, m)?)?;
    m.add_function(wrap_pyfunction!(write_archive, m)?)?;
    m.add_function(wrap_pyfunction!(read_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(distance_azimuth, m)?)?;
    m.add("DEFAULTS", all_defaults(m.py())?)?;
    // Centiseconds after the P's minute that an S on its phase card may have.
    m.add("CARD_CENTISECONDS", CARD_CENTISECONDS)?;
    Ok(())
}
