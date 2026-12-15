//! Bindings of the PyOcto port (``aseis._aseis.pyocto``).
//!
//! Inputs are borrowed numpy arrays (any strides, but aligned and with
//! strides that are whole items); outputs are Rust vectors moved into
//! numpy. Settings are keyword arguments (``**params``) that default to
//! ``None``, which means the Rust default (``aseis_pyocto::Config::new``;
//! see ``DEFAULTS``); ``check_params`` checks them without data. Unknown
//! settings raise ``TypeError``, other invalid input ``ValueError``.

use std::sync::Arc;

use aseis_pyocto::{
    Config, Homogeneous, Phase, Picks, Solver, Station, StationTables, TableModel, TravelTimeTable,
    VelocityModel, associate as run_associate,
};
use numpy::ndarray::{Array1, Array2, Zip};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::common::settings::{apply, dump};
use crate::common::{
    Addresses, MAX_ROWS, columns, detach, functions, rows_checked, same_len, settings, value_error,
    view,
};

/// A 1D travel-time table: P and S first-arrival times (s) on ``nx`` x
/// ``nz`` nodes spaced ``delta`` km, by epicentral distance (first axis)
/// and depth below the station (second axis). Build it with
/// :meth:`read` (PyOcto's binary table files), :meth:`from_velocities`
/// (2D eikonal solver), :meth:`from_times` or :meth:`homogeneous`.
/// Tables are immutable and shared, not copied, by the models.
#[pyclass(frozen, name = "TravelTimeTable", module = "aseis._aseis.pyocto")]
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
    /// (at least 2 x 2), finite.
    #[staticmethod]
    fn from_times(
        py: Python<'_>,
        p_times: PyReadonlyArray2<'_, f64>,
        s_times: PyReadonlyArray2<'_, f64>,
        delta: f64,
    ) -> PyResult<Self> {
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

    /// The straight-ray table of a homogeneous half-space.
    #[staticmethod]
    fn homogeneous(vp: f64, vs: f64, delta: f64, nx: usize, nz: usize) -> PyResult<Self> {
        let t = TravelTimeTable::homogeneous(vp, vs, delta, nx, nz).map_err(value_error)?;
        Ok(Self(Arc::new(t)))
    }

    /// First-arrival times through a laterally homogeneous model: ``vp``
    /// and ``vs`` (km/s) are the velocities of the ``nz - 1`` cells
    /// between consecutive depth nodes; the station is at distance 0 and
    /// depth node ``source``; ``solver`` is ``"plfd"`` (Podvin-Lecomte) or
    /// ``"fmm"`` (fast marching).
    #[staticmethod]
    #[pyo3(signature = (vp, vs, delta, nx, nz, *, source=0, solver="plfd"))]
    #[allow(clippy::too_many_arguments)]
    fn from_velocities(
        py: Python<'_>,
        vp: PyReadonlyArray1<'_, f64>,
        vs: PyReadonlyArray1<'_, f64>,
        delta: f64,
        nx: usize,
        nz: usize,
        source: usize,
        solver: &str,
    ) -> PyResult<Self> {
        let solver = self::solver(solver)?;
        // (contiguous arrays are read in place)
        let (vp, vs) = (view(&vp, "vp")?, view(&vs, "vs")?);
        // (sizes before any copy of a strided array)
        TravelTimeTable::check_dims(nx, nz, delta).map_err(value_error)?;
        if vp.len() != nz - 1 || vs.len() != nz - 1 {
            return Err(value_error(format!(
                "{nz} depth nodes need {} cell velocities, not {} (P) and {} (S)",
                nz - 1,
                vp.len(),
                vs.len()
            )));
        }
        let (vp, vs) = (vp.as_standard_layout(), vs.as_standard_layout());
        let (vp, vs) = (
            vp.as_slice().expect("standard layout"),
            vs.as_slice().expect("standard layout"),
        );
        let t = detach(py, || {
            TravelTimeTable::from_velocities(vp, vs, delta, (nx, nz), source, solver)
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

    #[getter]
    fn delta(&self) -> f64 {
        self.0.delta()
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
    /// epicentral ``distance`` and ``depth`` (km, 1-D arrays of one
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
                .for_each(|o, &x, &z| *o = table.interpolate(x, z, phase));
            out
        });
        Ok(numpy::IntoPyArray::into_pyarray(out, py).into_any())
    }

    fn __repr__(&self) -> String {
        format!(
            "TravelTimeTable(nx={}, nz={}, delta={})",
            self.0.nx(),
            self.0.nz(),
            self.0.delta()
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
            "phase must be \"P\" or \"S\", not {phase:?}"
        ))),
    }
}

/// A velocity model of the associator: :meth:`homogeneous` (PyOcto's
/// ``VelocityModel0D``), :meth:`table` (``VelocityModel1D``) or
/// :meth:`station_tables` (``StationSpecificVelocityModel1D``). Cutoffs of
/// ``None`` are PyOcto's 1e9 km (none).
#[pyclass(frozen, name = "TravelTimeModel", module = "aseis._aseis.pyocto")]
struct PyModel(VelocityModel);

const NO_CUTOFF: f64 = 1e9;

#[pymethods]
impl PyModel {
    /// Constant velocities (km/s); ``tolerance`` (s) widens the arrival
    /// windows of the octree search; cutoffs (km, hypocentral) limit the
    /// stations of the search and of the travel times.
    #[staticmethod]
    #[pyo3(signature = (p_velocity, s_velocity, tolerance, *, association_cutoff_distance=None, location_cutoff_distance=None))]
    fn homogeneous(
        p_velocity: f64,
        s_velocity: f64,
        tolerance: f64,
        association_cutoff_distance: Option<f64>,
        location_cutoff_distance: Option<f64>,
    ) -> PyResult<Self> {
        let m = Homogeneous {
            p_velocity,
            s_velocity,
            tolerance,
            association_cutoff_distance: association_cutoff_distance.unwrap_or(NO_CUTOFF),
            location_cutoff_distance: location_cutoff_distance.unwrap_or(NO_CUTOFF),
        }
        .checked()
        .map_err(value_error)?;
        Ok(Self(VelocityModel::Homogeneous(m)))
    }

    /// A 1D table for every station, with stations at their depth moved
    /// to the table's datum at ``surface_p_velocity`` and
    /// ``surface_s_velocity`` (km/s); cutoffs are epicentral (km). The
    /// table's top is at depth ``datum`` (km below sea level; PyOcto's 0):
    /// points above it have no travel times.
    #[staticmethod]
    #[pyo3(signature = (
        table, tolerance, *, association_cutoff_distance=None, location_cutoff_distance=None,
        surface_p_velocity=5.3, surface_s_velocity=3.1, datum=0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn table(
        table: &PyTable,
        tolerance: f64,
        association_cutoff_distance: Option<f64>,
        location_cutoff_distance: Option<f64>,
        surface_p_velocity: f64,
        surface_s_velocity: f64,
        datum: f64,
    ) -> PyResult<Self> {
        let m = TableModel {
            table: table.0.clone(),
            tolerance,
            association_cutoff_distance: association_cutoff_distance.unwrap_or(NO_CUTOFF),
            location_cutoff_distance: location_cutoff_distance.unwrap_or(NO_CUTOFF),
            surface_p_velocity,
            surface_s_velocity,
            datum,
        }
        .checked()
        .map_err(value_error)?;
        Ok(Self(VelocityModel::Table(m)))
    }

    /// One table per station (by station row), each with the station
    /// ``n_padding`` nodes below its top.
    #[staticmethod]
    #[pyo3(signature = (tables, n_padding, tolerance, *, association_cutoff_distance=None))]
    fn station_tables(
        tables: Vec<PyRef<'_, PyTable>>,
        n_padding: u32,
        tolerance: f64,
        association_cutoff_distance: Option<f64>,
    ) -> PyResult<Self> {
        let m = StationTables {
            tables: tables.iter().map(|t| t.0.clone()).collect(),
            n_padding,
            tolerance,
            association_cutoff_distance: association_cutoff_distance.unwrap_or(NO_CUTOFF),
        }
        .checked()
        .map_err(value_error)?;
        Ok(Self(VelocityModel::StationTables(m)))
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

    /// The depth (km below sea level) of a table model's top, above which
    /// it has no travel times; None for the other kinds.
    #[getter]
    fn datum(&self) -> Option<f64> {
        match &self.0 {
            VelocityModel::Table(m) => Some(m.datum),
            _ => None,
        }
    }

    /// The thickness (km) of each station's table above the station
    /// (``n_padding`` times the table's node spacing), by station row, of
    /// a station-specific model: a station at depth ``z`` has no travel
    /// times from sources above ``z - z_padding_thickness``. None for the
    /// other kinds.
    #[getter]
    fn z_padding_thickness<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        match &self.0 {
            VelocityModel::StationTables(m) => {
                let pad = f64::from(m.n_padding);
                let out: Vec<f64> = m.tables.iter().map(|t| pad * t.delta()).collect();
                Some(numpy::IntoPyArray::into_pyarray(out, py))
            }
            _ => None,
        }
    }

    /// Travel times (s) of ``phase`` from points ``(x, y, z)`` (km, 1-D
    /// arrays of one length) to station ``(station_x, station_y,
    /// station_z)`` with corrections ``station_residual``; ``table`` is the
    /// station's table row for station-specific models.
    #[pyo3(signature = (x, y, z, phase, station_x, station_y, station_z, *, station_residual=0.0, station=0))]
    #[allow(clippy::too_many_arguments)]
    fn travel_time<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'py, f64>,
        y: PyReadonlyArray1<'py, f64>,
        z: PyReadonlyArray1<'py, f64>,
        phase: &str,
        station_x: f64,
        station_y: f64,
        station_z: f64,
        station_residual: f64,
        station: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let phase = parse_phase(phase)?;
        let (x, y, z) = (view(&x, "x")?, view(&y, "y")?, view(&z, "z")?);
        rows_checked(&[("x", &x), ("y", &y), ("z", &z)], MAX_ROWS)?;
        let n_stations = match &self.0 {
            VelocityModel::StationTables(m) => m.tables.len(),
            _ => 1,
        };
        if station >= n_stations {
            return Err(value_error(format!(
                "station {station} is not a table row of this model ({n_stations})"
            )));
        }
        let st = Station {
            x: station_x,
            y: station_y,
            z: station_z,
            p_residual: station_residual,
            s_residual: station_residual,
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
                    let v = aseis_pyocto::Volume::new(x, y, z, 0.0, 0.0, 0.0, 0.0, 0.0);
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
    min_interevent_time, exponential_edt, edt_pick_std, max_pick_overlap, n_picks, n_p_picks,
    n_s_picks, n_p_and_s_picks, refinement_iterations, queue_memory_protection_dfs_size,
    location_split_depth, location_split_return, min_pick_fraction, legacy_pyocto,
} }

/// The configuration for the search limits and the settings (keyword
/// arguments of `function`), validated (``Config::checked``).
fn config(
    xlim: (f64, f64),
    ylim: (f64, f64),
    zlim: (f64, f64),
    time_before: f64,
    params: Option<&Bound<'_, PyDict>>,
    function: &str,
) -> PyResult<Config> {
    let mut c = Config::new(xlim, ylim, zlim, time_before);
    apply(&mut c, params, function)?;
    c.checked().map_err(value_error)
}

/// The defaults of the settings (``Config::new``).
fn defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    dump(py, &Config::new((0.0, 0.0), (0.0, 0.0), (0.0, 0.0), 0.0))
}

/// Check the settings of :func:`associate` (keyword arguments) and, when
/// given, its search limits ``xlim``, ``ylim``, ``zlim`` and
/// ``time_before`` without any data: ``TypeError`` for an unknown name,
/// ``ValueError`` for a bad value or an invalid combination
/// (``Config::checked``, which :func:`associate` runs first).
#[pyfunction]
#[pyo3(signature = (*, xlim=None, ylim=None, zlim=None, time_before=None, **params))]
fn check_params(
    xlim: Option<(f64, f64)>,
    ylim: Option<(f64, f64)>,
    zlim: Option<(f64, f64)>,
    time_before: Option<f64>,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let limit = |l: Option<(f64, f64)>| l.unwrap_or((0.0, 0.0));
    config(
        limit(xlim),
        limit(ylim),
        limit(zlim),
        time_before.unwrap_or(0.0),
        params,
        "check_params",
    )
    .map(drop)
}

/// Associate picks into events.
///
/// Stations are rows of the ``station_*`` arrays (x, y in km, z in km
/// positive down, i.e. minus the elevation; residuals in s, added to the
/// predicted times, default 0). Picks are rows of ``pick_time`` (s, any
/// epoch), ``pick_station`` (station row, or -1 to leave the pick out) and
/// ``pick_phase`` (0 for P, 1 for S). ``model`` is the association model
/// and ``location_model`` (default ``model``) the location model, both
/// :class:`TravelTimeModel`. ``xlim``, ``ylim``, ``zlim`` (km) bound the
/// search; ``time_before`` (s) is the overlap of the time slices. The
/// settings (``**params``) are those of ``DEFAULTS`` (see
/// :func:`check_params`); ``None`` takes the default.
///
/// Returns a dict: per event (in time order) ``time``, ``x``, ``y``,
/// ``z`` and ``n_picks``; per assignment (grouped by event)
/// ``assignment_event``, ``assignment_pick`` (pick row) and
/// ``assignment_residual`` (s, observed minus predicted).
#[pyfunction]
#[pyo3(signature = (
    station_x, station_y, station_z, pick_time, pick_station, pick_phase, *,
    model, xlim, ylim, zlim, time_before, location_model=None,
    station_p_residual=None, station_s_residual=None, _debug_input_addresses=false,
    **params
))]
#[allow(clippy::too_many_arguments)]
fn associate<'py>(
    py: Python<'py>,
    station_x: PyReadonlyArray1<'py, f64>,
    station_y: PyReadonlyArray1<'py, f64>,
    station_z: PyReadonlyArray1<'py, f64>,
    pick_time: PyReadonlyArray1<'py, f64>,
    pick_station: PyReadonlyArray1<'py, i64>,
    pick_phase: PyReadonlyArray1<'py, i64>,
    model: &PyModel,
    xlim: (f64, f64),
    ylim: (f64, f64),
    zlim: (f64, f64),
    time_before: f64,
    location_model: Option<&PyModel>,
    station_p_residual: Option<PyReadonlyArray1<'py, f64>>,
    station_s_residual: Option<PyReadonlyArray1<'py, f64>>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let c = config(xlim, ylim, zlim, time_before, params, "associate")?;
    let mut addr = Addresses::new(_debug_input_addresses);
    let sx = addr.view(&station_x, "station_x")?;
    let sy = addr.view(&station_y, "station_y")?;
    let sz = addr.view(&station_z, "station_z")?;
    let sp = addr.view_opt(&station_p_residual, "station_p_residual")?;
    let ss = addr.view_opt(&station_s_residual, "station_s_residual")?;
    let mut lens = vec![
        ("station_x", sx.len()),
        ("station_y", sy.len()),
        ("station_z", sz.len()),
    ];
    if let Some(a) = &sp {
        lens.push(("station_p_residual", a.len()));
    }
    if let Some(a) = &ss {
        lens.push(("station_s_residual", a.len()));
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
            x: sx[i],
            y: sy[i],
            z: sz[i],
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
    let out =
        detach(py, || run_associate(&stations, picks, &c, assoc, loc))?.map_err(value_error)?;
    let to_i64 = |v: Vec<usize>| v.into_iter().map(|x| x as i64).collect::<Vec<i64>>();
    let cols = columns!(py, out; time, x, y, z);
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
