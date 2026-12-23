//! Bindings of the PyOcto port (``seis._seis.octo``).
//!
//! Inputs are borrowed numpy arrays (any strides, but aligned and with
//! strides that are whole items); outputs are Rust vectors moved into
//! numpy. Settings are keyword arguments (``**params``) that default to
//! ``None``, which means the Rust default (``seis_octo::Config::new``;
//! see ``DEFAULTS``); ``check_params`` checks them without data. Unknown
//! settings raise ``TypeError``, other invalid input ``ValueError``.
//!
//! Units are SI (m, m/s, s; ``min_node_size`` m, a second counting as
//! 5000 m), converted here to and from the crate's km as each value is
//! read or written. ``associate`` and ``check_params`` also take
//! ``_km=True``, used only by ``seis.associate.octo.compat``: PyOcto's own km,
//! passed through unconverted, so that the compatibility layer reproduces
//! PyOcto exactly (a km value converted to m and back is not always the
//! same float). PyOcto's table files keep their km.

use std::sync::Arc;

use numpy::ndarray::{Array1, Array2, Zip};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seis_octo::{
    Config, Homogeneous, Phase, Picks, Solver, Station, StationTables, TableModel, TravelTimeTable,
    VelocityModel, associate as run_associate,
};

use crate::common::settings::{apply, dump};
use crate::common::units::{km, m, to_m};
use crate::common::{
    Addresses, MAX_ROWS, columns, detach, functions, rows_checked, same_len, settings, value_error,
    view,
};

/// A 1D travel-time table: P and S first-arrival times (s) on ``nx`` x
/// ``nz`` nodes spaced ``grid_spacing`` m, by epicentral distance (first axis)
/// and depth below the station (second axis). Build it with
/// :meth:`read` (PyOcto's binary table files), :meth:`from_velocities`
/// (2D eikonal solver), :meth:`from_times` or :meth:`homogeneous`.
/// Tables are immutable and shared, not copied, by the models.
#[pyclass(frozen, name = "TravelTimeTable", module = "seis._seis.octo")]
struct PyTable(Arc<TravelTimeTable>);

fn solver(name: &str) -> PyResult<Solver> {
    Solver::parse(name).map_err(value_error)
}

#[pymethods]
impl PyTable {
    /// Read a table file in PyOcto's format (``VelocityModel1D.create_model``).
    #[staticmethod]
    fn read(py: Python<'_>, path: std::path::PathBuf) -> PyResult<Self> {
        let t = py
            .detach(|| TravelTimeTable::read(path))
            .map_err(value_error)?;
        Ok(Self(Arc::new(t)))
    }

    /// Write the table in PyOcto's file format.
    fn write(&self, py: Python<'_>, path: std::path::PathBuf) -> PyResult<()> {
        py.detach(|| self.0.write(path)).map_err(value_error)
    }

    /// A table of the given P and S times, arrays of shape ``(nx, nz)``
    /// (at least 2 x 2), finite, on nodes spaced ``grid_spacing`` m.
    #[staticmethod]
    fn from_times(
        py: Python<'_>,
        p_times: PyReadonlyArray2<'_, f64>,
        s_times: PyReadonlyArray2<'_, f64>,
        grid_spacing: f64,
    ) -> PyResult<Self> {
        let delta = km(grid_spacing);
        let p = view(&p_times, "p_times")?;
        let s = view(&s_times, "s_times")?;
        if p.dim() != s.dim() {
            return Err(value_error(format!(
                "p_times has shape {:?} but s_times {:?}",
                p.dim(),
                s.dim()
            )));
        }
        let (nx, nz) = p.dim();
        // (before gathering the times: broadcast arrays can be huge)
        TravelTimeTable::check_dims(nx, nz, delta).map_err(value_error)?;
        let t = py
            .detach(|| {
                TravelTimeTable::from_times(
                    nx,
                    nz,
                    delta,
                    p.iter().copied().collect(),
                    s.iter().copied().collect(),
                )
            })
            .map_err(value_error)?;
        Ok(Self(Arc::new(t)))
    }

    /// The straight-ray table of a homogeneous half-space (``vp``, ``vs``
    /// m/s, ``grid_spacing`` m).
    #[staticmethod]
    fn homogeneous(vp: f64, vs: f64, grid_spacing: f64, nx: usize, nz: usize) -> PyResult<Self> {
        let t = TravelTimeTable::homogeneous(km(vp), km(vs), km(grid_spacing), nx, nz)
            .map_err(value_error)?;
        Ok(Self(Arc::new(t)))
    }

    /// First-arrival times through a laterally homogeneous model: ``vp``
    /// and ``vs`` (m/s) are the velocities of the ``nz - 1`` cells
    /// between consecutive depth nodes ``grid_spacing`` m apart; the station is at distance 0 and
    /// depth node ``source``; ``solver`` is ``"plfd"`` (Podvin-Lecomte) or
    /// ``"fmm"`` (fast marching).
    #[staticmethod]
    #[pyo3(signature = (vp, vs, grid_spacing, nx, nz, *, source=0, solver="plfd"))]
    #[allow(clippy::too_many_arguments)]
    fn from_velocities(
        py: Python<'_>,
        vp: PyReadonlyArray1<'_, f64>,
        vs: PyReadonlyArray1<'_, f64>,
        grid_spacing: f64,
        nx: usize,
        nz: usize,
        source: usize,
        solver: &str,
    ) -> PyResult<Self> {
        let solver = self::solver(solver)?;
        let delta = km(grid_spacing);
        let (vp, vs) = (view(&vp, "vp")?, view(&vs, "vs")?);
        // (sizes before the km copies)
        TravelTimeTable::check_dims(nx, nz, delta).map_err(value_error)?;
        if vp.len() != nz - 1 || vs.len() != nz - 1 {
            return Err(value_error(format!(
                "{nz} depth nodes need {} cell velocities, not {} (P) and {} (S)",
                nz - 1,
                vp.len(),
                vs.len()
            )));
        }
        // the crate's km/s, one value per cell
        let (vp, vs): (Vec<f64>, Vec<f64>) = (
            vp.iter().map(|&v| km(v)).collect(),
            vs.iter().map(|&v| km(v)).collect(),
        );
        let t = detach(py, || {
            TravelTimeTable::from_velocities(&vp, &vs, delta, (nx, nz), source, solver)
        })?
        .map_err(value_error)?;
        Ok(Self(Arc::new(t)))
    }

    #[getter]
    fn nx(&self) -> usize {
        self.0.nx()
    }

    #[getter]
    fn nz(&self) -> usize {
        self.0.nz()
    }

    /// Node spacing (m).
    #[getter]
    fn grid_spacing(&self) -> f64 {
        m(self.0.delta())
    }

    /// The P times, shape ``(nx, nz)`` (a copy).
    #[getter]
    fn p_times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.times(py, self.0.p_times())
    }

    /// The S times, shape ``(nx, nz)`` (a copy).
    #[getter]
    fn s_times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.times(py, self.0.s_times())
    }

    /// Bilinear travel times (s) of ``phase`` (``"P"`` or ``"S"``) at
    /// epicentral ``distance`` and ``depth`` (m, 1-D arrays of one
    /// length); NaN outside the table.
    fn interpolate<'py>(
        &self,
        py: Python<'py>,
        distance: PyReadonlyArray1<'py, f64>,
        depth: PyReadonlyArray1<'py, f64>,
        phase: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let phase = parse_phase(phase)?;
        let x = view(&distance, "distance")?;
        let z = view(&depth, "depth")?;
        rows_checked(&[("distance", &x), ("depth", &z)], MAX_ROWS)?;
        let table = &self.0;
        let out = py.detach(|| {
            let mut out = Array1::zeros(x.len());
            Zip::from(&mut out)
                .and(&x)
                .and(&z)
                .for_each(|o, &x, &z| *o = table.interpolate(km(x), km(z), phase));
            out
        });
        Ok(numpy::IntoPyArray::into_pyarray(out, py).into_any())
    }

    fn __repr__(&self) -> String {
        format!(
            "TravelTimeTable(nx={}, nz={}, grid_spacing={})",
            self.0.nx(),
            self.0.nz(),
            m(self.0.delta())
        )
    }
}

impl PyTable {
    fn times<'py>(&self, py: Python<'py>, t: &[f64]) -> Bound<'py, PyArray2<f64>> {
        let a =
            Array2::from_shape_vec((self.0.nx(), self.0.nz()), t.to_vec()).expect("table shape");
        numpy::IntoPyArray::into_pyarray(a, py)
    }
}

fn parse_phase(phase: &str) -> PyResult<Phase> {
    match phase {
        "P" => Ok(Phase::P),
        "S" => Ok(Phase::S),
        _ => Err(value_error(format!(
            "phase: must be \"P\" or \"S\", got {phase:?}"
        ))),
    }
}

/// A velocity model of the associator: :meth:`homogeneous` (PyOcto's
/// ``VelocityModel0D``), :meth:`table` (``VelocityModel1D``) or
/// :meth:`station_tables` (``StationSpecificVelocityModel1D``). Largest
/// distances of ``None`` or ``inf`` are no limit (PyOcto's 1e9 km).
#[pyclass(frozen, name = "TravelTimeModel", module = "seis._seis.octo")]
struct PyModel(VelocityModel);

const NO_CUTOFF: f64 = 1e9;

/// The cutoff (km) of a largest distance in m; None and ``inf`` are none.
fn cutoff(max_distance: Option<f64>) -> f64 {
    match max_distance {
        Some(d) if d < f64::INFINITY || d.is_nan() => km(d),
        _ => NO_CUTOFF,
    }
}

#[pymethods]
impl PyModel {
    /// Constant velocities (m/s); ``tolerance`` (s) widens the arrival
    /// windows of the octree search; cutoffs (m, hypocentral) limit the
    /// stations of the search and of the travel times.
    #[staticmethod]
    #[pyo3(signature = (p_velocity, s_velocity, tolerance, *, max_station_distance=None, max_location_station_distance=None))]
    fn homogeneous(
        p_velocity: f64,
        s_velocity: f64,
        tolerance: f64,
        max_station_distance: Option<f64>,
        max_location_station_distance: Option<f64>,
    ) -> PyResult<Self> {
        let h = Homogeneous {
            p_velocity: km(p_velocity),
            s_velocity: km(s_velocity),
            tolerance,
            association_cutoff_distance: cutoff(max_station_distance),
            location_cutoff_distance: cutoff(max_location_station_distance),
        }
        .checked()
        .map_err(value_error)?;
        Ok(Self(VelocityModel::Homogeneous(h)))
    }

    /// A 1D table for every station, with stations at their depth moved
    /// to the table's datum at ``surface_p_velocity`` and
    /// ``surface_s_velocity`` (m/s); cutoffs are epicentral (m). The
    /// table's top is at depth ``datum`` (m below sea level; PyOcto's 0):
    /// points above it have no travel times.
    #[staticmethod]
    #[pyo3(signature = (
        table, tolerance, *, max_station_distance=None, max_location_station_distance=None,
        surface_p_velocity=5300.0, surface_s_velocity=3100.0, datum=0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn table(
        table: &PyTable,
        tolerance: f64,
        max_station_distance: Option<f64>,
        max_location_station_distance: Option<f64>,
        surface_p_velocity: f64,
        surface_s_velocity: f64,
        datum: f64,
    ) -> PyResult<Self> {
        let t = TableModel {
            table: table.0.clone(),
            tolerance,
            association_cutoff_distance: cutoff(max_station_distance),
            location_cutoff_distance: cutoff(max_location_station_distance),
            surface_p_velocity: km(surface_p_velocity),
            surface_s_velocity: km(surface_s_velocity),
            datum: km(datum),
        }
        .checked()
        .map_err(value_error)?;
        Ok(Self(VelocityModel::Table(t)))
    }

    /// One table per station (by station row), each with the station
    /// ``n_padding`` nodes below its top; the cutoff is in m.
    #[staticmethod]
    #[pyo3(signature = (tables, n_padding, tolerance, *, max_station_distance=None))]
    fn station_tables(
        tables: Vec<PyRef<'_, PyTable>>,
        n_padding: u32,
        tolerance: f64,
        max_station_distance: Option<f64>,
    ) -> PyResult<Self> {
        let s = StationTables {
            tables: tables.iter().map(|t| t.0.clone()).collect(),
            n_padding,
            tolerance,
            association_cutoff_distance: cutoff(max_station_distance),
        }
        .checked()
        .map_err(value_error)?;
        Ok(Self(VelocityModel::StationTables(s)))
    }

    /// ``"homogeneous"``, ``"table"`` or ``"station_tables"``.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            VelocityModel::Homogeneous(_) => "homogeneous",
            VelocityModel::Table(_) => "table",
            VelocityModel::StationTables(_) => "station_tables",
        }
    }

    /// The largest distance (m) of a station in the octree search, ``inf``
    /// without a limit.
    #[getter]
    fn max_station_distance(&self) -> f64 {
        let d = match &self.0 {
            VelocityModel::Homogeneous(h) => h.association_cutoff_distance,
            VelocityModel::Table(t) => t.association_cutoff_distance,
            VelocityModel::StationTables(s) => s.association_cutoff_distance,
        };
        if d == NO_CUTOFF { f64::INFINITY } else { m(d) }
    }

    /// The depth (m below sea level) of a table model's top, above which
    /// it has no travel times; None for the other kinds.
    #[getter]
    fn datum(&self) -> Option<f64> {
        match &self.0 {
            VelocityModel::Table(t) => Some(m(t.datum)),
            _ => None,
        }
    }

    /// The thickness (m) of each station's table above the station
    /// (``n_padding`` times the table's node spacing), by station row, of
    /// a station-specific model: a station at depth ``z`` has no travel
    /// times from sources above ``z - z_padding_thickness``. None for the
    /// other kinds.
    #[getter]
    fn z_padding_thickness<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        match &self.0 {
            VelocityModel::StationTables(s) => {
                let pad = f64::from(s.n_padding);
                let out: Vec<f64> = s.tables.iter().map(|t| m(pad * t.delta())).collect();
                Some(numpy::IntoPyArray::into_pyarray(out, py))
            }
            _ => None,
        }
    }

    /// Travel times (s) of ``phase`` from points ``(x, y, depth)`` (m,
    /// depths below sea level; 1-D arrays of one length) to station
    /// ``(station_x, station_y, station_depth)`` with corrections
    /// ``station_delay``; ``station`` is the station's table row for
    /// station-specific models.
    #[pyo3(signature = (
        x, y, depth, phase, station_x, station_y, station_depth, *,
        station_delay=0.0, station=0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn travel_time<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        depth: PyReadonlyArray1<'py, f64>,
        phase: &str,
        station_x: f64,
        station_y: f64,
        station_depth: f64,
        station_delay: f64,
        station: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let phase = parse_phase(phase)?;
        let (x, y, z) = (view(&x, "x")?, view(&y, "y")?, view(&depth, "depth")?);
        rows_checked(&[("x", &x), ("y", &y), ("depth", &z)], MAX_ROWS)?;
        let n_stations = match &self.0 {
            VelocityModel::StationTables(s) => s.tables.len(),
            _ => 1,
        };
        if station >= n_stations {
            return Err(value_error(format!(
                "station {station} is not a table row of this model ({n_stations})"
            )));
        }
        let st = Station {
            x: km(station_x),
            y: km(station_y),
            z: km(station_depth),
            p_residual: station_delay,
            s_residual: station_delay,
        };
        let mut stations = vec![st; n_stations];
        stations[station] = st;
        let model = &self.0;
        let out = py.detach(|| {
            let mut out = Array1::zeros(x.len());
            Zip::from(&mut out)
                .and(&x)
                .and(&y)
                .and(&z)
                .for_each(|o, &x, &y, &z| {
                    let v = seis_octo::Volume::new(km(x), km(y), km(z), 0.0, 0.0, 0.0, 0.0, 0.0);
                    *o = model.travel_time(&v, phase, station, &stations);
                });
            out
        });
        Ok(numpy::IntoPyArray::into_pyarray(out, py).into_any())
    }

    fn __repr__(&self) -> String {
        format!("TravelTimeModel(kind={:?})", self.kind())
    }
}

// The settings of :func:`associate` (keyword arguments).
settings! { Config {
    time_slicing, min_node_size, min_node_size_location, pick_match_tolerance,
    min_interevent_time, exponential_edt, edt_pick_std, max_pick_overlap, "min_picks" => n_picks,
    "min_p_picks" => n_p_picks, "min_s_picks" => n_s_picks,
    "min_p_and_s_picks" => n_p_and_s_picks, refinement_iterations, queue_memory_protection_dfs_size,
    location_split_depth, location_split_return, min_pick_fraction, legacy_pyocto,
} }

/// The settings that are lengths (m; the crate's km).
const LENGTHS: [&str; 2] = ["min_node_size", "min_node_size_location"];

/// The configuration for the search limits and the settings (keyword
/// arguments of `function`), validated (``Config::checked``): lengths in
/// m, or in km with `in_km` (the compatibility layer). ``depth_range`` is
/// PyOcto's ``zlim``, and an error names it as the caller's API does.
#[allow(clippy::too_many_arguments)]
fn config(
    xlim: (f64, f64),
    ylim: (f64, f64),
    depth_range: (f64, f64),
    time_before: f64,
    params: Option<&Bound<'_, PyDict>>,
    function: &str,
    in_km: bool,
) -> PyResult<Config> {
    let to_km = |v: f64| if in_km { v } else { km(v) };
    let lim = |(a, b): (f64, f64)| (to_km(a), to_km(b));
    let mut c = Config::new(lim(xlim), lim(ylim), lim(depth_range), time_before);
    let params = match params {
        Some(p) if !in_km => {
            // the length settings in km; a value that is not a number is
            // left for the settings' own error
            let p = p.copy()?;
            for name in LENGTHS {
                if let Some(v) = p.get_item(name)?
                    && let Ok(x) = v.extract::<f64>()
                    && !v.is_instance_of::<pyo3::types::PyBool>()
                {
                    p.set_item(name, km(x))?;
                }
            }
            Some(p)
        }
        p => p.cloned(),
    };
    apply(&mut c, params.as_ref(), function)?;
    c.checked().map_err(|e| {
        let msg = e.to_string();
        match msg.strip_prefix("zlim: ") {
            Some(rest) if !in_km => value_error(format!("depth_range: {rest}")),
            _ => value_error(msg),
        }
    })
}

/// The defaults of the settings (``Config::new``), lengths in m.
fn defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = dump(py, &Config::new((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), 0.0))?;
    for name in LENGTHS {
        let v: f64 = d.get_item(name)?.expect("a setting").extract()?;
        d.set_item(name, m(v))?;
    }
    Ok(d)
}

/// Check the settings of :func:`associate` (keyword arguments) and, when
/// given, its search limits ``xlim``, ``ylim``, ``depth_range`` (PyOcto's
/// ``zlim``) and ``time_before`` without any data: ``TypeError`` for an
/// unknown name, ``ValueError`` for a bad value or an invalid combination
/// (``Config::checked``, which :func:`associate` runs first).
#[pyfunction]
#[pyo3(signature = (
    *, xlim=None, ylim=None, depth_range=None, time_before=None, _km=false, **params
))]
fn check_params(
    xlim: Option<(f64, f64)>,
    ylim: Option<(f64, f64)>,
    depth_range: Option<(f64, f64)>,
    time_before: Option<f64>,
    _km: bool,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let limit = |l: Option<(f64, f64)>| l.unwrap_or((0.0, 0.0));
    config(
        limit(xlim),
        limit(ylim),
        limit(depth_range),
        time_before.unwrap_or(0.0),
        params,
        "check_params",
        _km,
    )
    .map(drop)
}

/// Associate picks into events.
///
/// Stations are rows of the ``station_*`` arrays (x, y in m, depth in m
/// below sea level, i.e. minus the elevation; delays in s, added to the
/// predicted times, default 0). Picks are rows of ``pick_time`` (s, any
/// epoch), ``pick_station`` (station row, or -1 to leave the pick out) and
/// ``pick_phase`` (0 for P, 1 for S). ``model`` is the association model
/// and ``location_model`` (default ``model``) the location model, both
/// :class:`TravelTimeModel`. ``xlim``, ``ylim``, ``depth_range`` (m)
/// bound the search; ``time_before`` (s) is the overlap of the time slices. The
/// settings (``**params``) are those of ``DEFAULTS`` (see
/// :func:`check_params`); ``None`` takes the default.
///
/// Returns a dict: per event (in time order) ``time``, ``x``, ``y``,
/// ``depth`` (m) and ``n_picks``; per assignment (grouped by event)
/// ``assignment_event``, ``assignment_pick`` (pick row) and
/// ``assignment_residual`` (s, observed minus predicted).
#[pyfunction]
#[pyo3(signature = (
    station_x, station_y, station_depth, pick_time, pick_station, pick_phase, *,
    model, xlim, ylim, depth_range, time_before, location_model=None,
    station_p_delay=None, station_s_delay=None, _debug_input_addresses=false,
    _km=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn associate<'py>(
    py: Python<'py>,
    station_x: PyReadonlyArray1<'py, f64>,
    station_y: PyReadonlyArray1<'py, f64>,
    station_depth: PyReadonlyArray1<'py, f64>,
    pick_time: PyReadonlyArray1<'py, f64>,
    pick_station: PyReadonlyArray1<'py, i64>,
    pick_phase: PyReadonlyArray1<'py, i64>,
    model: &PyModel,
    xlim: (f64, f64),
    ylim: (f64, f64),
    depth_range: (f64, f64),
    time_before: f64,
    location_model: Option<&PyModel>,
    station_p_delay: Option<PyReadonlyArray1<'py, f64>>,
    station_s_delay: Option<PyReadonlyArray1<'py, f64>>,
    _debug_input_addresses: bool,
    _km: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let c = config(
        xlim,
        ylim,
        depth_range,
        time_before,
        params,
        "associate",
        _km,
    )?;
    let to_km = |v: f64| if _km { v } else { km(v) };
    let mut addr = Addresses::new(_debug_input_addresses);
    let sx = addr.view(&station_x, "station_x")?;
    let sy = addr.view(&station_y, "station_y")?;
    let sz = addr.view(&station_depth, "station_depth")?;
    let sp = addr.view_opt(&station_p_delay, "station_p_delay")?;
    let ss = addr.view_opt(&station_s_delay, "station_s_delay")?;
    let mut lens = vec![
        ("station_x", sx.len()),
        ("station_y", sy.len()),
        ("station_depth", sz.len()),
    ];
    if let Some(a) = &sp {
        lens.push(("station_p_delay", a.len()));
    }
    if let Some(a) = &ss {
        lens.push(("station_s_delay", a.len()));
    }
    let n_stations = same_len(&lens, u32::MAX as usize)?;
    let time = addr.view(&pick_time, "pick_time")?;
    let station = addr.view(&pick_station, "pick_station")?;
    let phase = addr.view(&pick_phase, "pick_phase")?;
    same_len(
        &[
            ("pick_time", time.len()),
            ("pick_station", station.len()),
            ("pick_phase", phase.len()),
        ],
        u32::MAX as usize,
    )?;
    let stations: Vec<Station> = (0..n_stations)
        .map(|i| Station {
            x: to_km(sx[i]),
            y: to_km(sy[i]),
            z: to_km(sz[i]),
            p_residual: sp.as_ref().map_or(0.0, |a| a[i]),
            s_residual: ss.as_ref().map_or(0.0, |a| a[i]),
        })
        .collect();
    let picks = Picks {
        time,
        station,
        phase,
    };
    let assoc = &model.0;
    let loc = location_model.map_or(assoc, |m| &m.0);
    let mut out =
        detach(py, || run_associate(&stations, picks, &c, assoc, loc))?.map_err(value_error)?;
    if !_km {
        to_m(&mut out.x);
        to_m(&mut out.y);
        to_m(&mut out.z);
    }
    let to_i64 = |v: Vec<usize>| v.into_iter().map(|x| x as i64).collect::<Vec<i64>>();
    let cols = columns!(py, out; time, x, y, "depth" => z);
    cols.put("n_picks", to_i64(out.n_picks))?
        .put("assignment_event", to_i64(out.assignment_event))?
        .put("assignment_pick", to_i64(out.assignment_pick))?
        .put("assignment_residual", out.assignment_residual)?;
    let dict = cols.into_dict();
    addr.attach(&dict)?;
    Ok(dict)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTable>()?;
    m.add_class::<PyModel>()?;
    functions!(m; associate, check_params);
    m.add("DEFAULTS", defaults(m.py())?)?;
    Ok(())
}
