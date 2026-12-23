//! Bindings of the NonLinLoc rewrite (``seis._seis.nonlinloc``).
//!
//! Array inputs are borrowed numpy arrays (any strides, but aligned and
//! with strides that are whole items); travel-time and other grids may be
//! float32 or float64 (e.g. memory-mapped ``.buf`` files). Outputs are Rust
//! vectors and arrays moved into numpy. Coordinates are NonLinLoc's
//! rectangular frame in metres: x east, y north, z depth positive down
//! (negative above sea level); velocities are m/s. The crate works in km:
//! every function here converts at its boundary (`crate::common::units`),
//! scalars as they are read, arrays element by element as they are read or
//! as the outputs are filled (`to_metres`). NonLinLoc file text stays in
//! the program's km and km/s. Take-off angles are degrees: ``takeoff_angle`` from the
//! downward vertical (QuakeML), ``ray_azimuth`` clockwise from north.
//! Parameters default to ``None``, which means the Rust default (see
//! ``DEFAULTS``); ``locate`` takes its location parameters as ``**params``
//! (one ``settings!`` list), which ``check_params`` checks without data.
//! Invalid input raises ``ValueError``, an unknown keyword ``TypeError``.
//! Work that reaches rayon (Grid2Time, the location) runs in
//! ``common::detach``; serial work (model grids, the result columns, file
//! parsing and formatting) releases the GIL with ``py.detach``.

use seis_nonlinloc::angles::AngleValues;
use seis_nonlinloc::control::{Control, Statement, Value};
use seis_nonlinloc::grid::GridValues;
use seis_nonlinloc::hyp::{HypEvent, PHASE_VALUES, parse_hyp as rs_parse_hyp};
use seis_nonlinloc::locate::{
    MAX_ARRIVALS, MAX_EVENTS, MAX_OCTREE_NODES, MAX_SCATTER, MAX_SEARCH_NODES, SearchInfo,
};
use seis_nonlinloc::{
    Arrival, DuplicatePolicy, Events, Exclude, Gaussian2, GridGeometry, Layer, LocateConfig,
    Locations, MAX_GRID_NODES, Method, ModelGridType, NllError, ObsOptions, OctTreeParams,
    PhaseIds, Picks, Projection, Search, Station, StationDelay, TimeGridMode, TimeGridOptions,
    TravelTimeGrid, WaveType,
};
use std::path::PathBuf;

use numpy::ndarray::{Array1, Array2, ArrayView3};
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyTuple};

use crate::common::grid::{Grid3, geometry, shape3};
use crate::common::proj::PyProjection;
use crate::common::settings::{Setting, Settings, apply, choice, choice_name, dump, expected};
use crate::common::units::{Metres, km, m, to_m};
use crate::common::{
    Addresses, Built, Columns, MAX_ROWS, Strings, Text, Unlocked, columns, detach, detach_serial,
    functions, limit, same_len, settings, value_error, view,
};

// ---------------------------------------------------------------- grids

/// kg/m³ per g/cm³, NonLinLoc's density unit (a density gradient, per km
/// in NonLinLoc, is the same number in kg/m³ per m).
const KG_M3_PER_G_CM3: f64 = 1000.0;

/// Model grid of a 1D layered model (Vel2Grid). ``layers`` is ``(n, 7)``:
/// top depth (m), vp, vp gradient, vs, vs gradient (m/s, 1/s), density
/// (kg/m³), density gradient (kg/m³ per m); ``origin`` and ``spacing`` are m; ``wave`` is ``"P"``
/// or ``"S"``; ``grid_type`` a NonLinLoc model grid type (``SLOW_LEN``, s,
/// for Grid2Time), whose values are in NonLinLoc's units for the type.
#[pyfunction]
#[pyo3(signature = (layers, shape, origin, spacing, *, wave, grid_type=None))]
fn vel2grid<'py>(
    py: Python<'py>,
    layers: PyReadonlyArray2<'py, f64>,
    shape: Vec<i64>,
    origin: Vec<f64>,
    spacing: Vec<f64>,
    wave: &str,
    grid_type: Option<&str>,
) -> PyResult<Bound<'py, numpy::PyArray3<f64>>> {
    let l = view(&layers, "layers")?;
    if l.ncols() != 7 {
        return Err(value_error("layers: must have 7 columns"));
    }
    let layers: Vec<Layer> = l
        .rows()
        .into_iter()
        .map(|r| Layer {
            depth: km(r[0]),
            vp: km(r[1]),
            vp_grad: r[2],
            vs: km(r[3]),
            vs_grad: r[4],
            density: r[5] / KG_M3_PER_G_CM3,
            density_grad: r[6],
        })
        .collect();
    let g = geometry(shape3(shape)?, origin, spacing)?;
    let wave = WaveType::parse(wave).map_err(value_error)?;
    let t = ModelGridType::parse(grid_type.unwrap_or("SLOW_LEN")).map_err(value_error)?;
    let m = py
        .detach(|| seis_nonlinloc::vel2grid(&layers, &g, wave, t))
        .map_err(value_error)?;
    Ok(m.into_pyarray(py))
}

/// Model grid of a 3D velocity model: ``velocity`` (m/s, float32 or
/// float64, shape ``(nx, ny, nz)``, any strides, borrowed) holds NonLinLoc's
/// cell values (the velocity of the cell extending from each node in +x, +y
/// and +z, as Vel2Grid writes them) on a grid of node ``spacing`` (m);
/// each value is converted to ``grid_type`` as ``vel2grid`` converts its
/// velocities (``SLOW_LEN``, the default, is ``spacing / velocity`` in s,
/// the model Grid2Time reads; other types are in NonLinLoc's units).
/// Returns a new float64 array.
#[pyfunction]
#[pyo3(signature = (velocity, spacing, *, grid_type=None, _debug_input_addresses=false))]
fn model_grid<'py>(
    py: Python<'py>,
    velocity: &Bound<'py, PyAny>,
    spacing: f64,
    grid_type: Option<&str>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let mut addresses = Addresses::new(_debug_input_addresses);
    let v = Grid3::extract("velocity", velocity)?;
    let values = v.values("velocity", &mut addresses)?;
    let t = ModelGridType::parse(grid_type.unwrap_or("SLOW_LEN")).map_err(value_error)?;
    // checked and copied as they are (m/s), then each value converted in
    // place from km/s and km
    let m = py
        .detach(|| {
            seis_nonlinloc::velocity::model_from_velocity(values, spacing, ModelGridType::Velocity)
                .map(|mut a| {
                    a.mapv_inplace(|v| t.from_velocity(km(v), km(spacing)));
                    a
                })
        })
        .map_err(value_error)?
        .into_pyarray(py)
        .into_any();
    if _debug_input_addresses {
        let d = PyDict::new(py);
        addresses.attach(&d)?;
        return Ok((m, d.get_item("_input_addresses")?)
            .into_pyobject(py)?
            .into_any());
    }
    Ok(m)
}

type NllResult<T> = Result<T, NllError>;

/// One value or a list of them.
#[derive(FromPyObject)]
enum OneOrMany<T> {
    One(T),
    Many(Vec<T>),
}

impl<T> OneOrMany<T> {
    fn into_vec(self) -> Vec<T> {
        match self {
            Self::One(v) => vec![v],
            Self::Many(v) => v,
        }
    }
}

/// Travel-time grids (Grid2Time) of ``SLOW_LEN`` model grid ``model``
/// (float64, borrowed) on the grid of ``origin`` and ``spacing`` (m) for
/// stations ``station`` at ``station_xyz`` ``(n, 3)`` (m), computed in parallel with at most about ``max_memory``
/// bytes of working memory. ``model`` and ``phase`` may also be equal-length
/// lists (one model per phase, same geometry): the grids of all phases
/// then run in one parallel loop. Returns one dict per phase and station
/// (phase-major): ``times`` (s, float32) and with angles ``angles``
/// (packed float32 NonLinLoc words), or ``error`` (a message) for a station
/// that failed. With ``directory`` each grid is written as it finishes, to
/// ``<directory>/<prefix>.<phase>.<station>.time`` (and ``.angle``) with
/// the ``TRANSFORM`` line of ``projection`` (a ``Projection`` NonLinLoc can
/// express; ``NONE`` without one) in the headers, and the dict holds that
/// ``root`` instead of arrays. ``solver`` is ``"plfd"`` (Podvin-Lecomte finite differences,
/// the original's method; the default) or ``"fmm"`` (fast marching).
#[pyfunction]
#[pyo3(signature = (
    model, origin, spacing, station, station_xyz, *, phase, mode=None, angles=None,
    max_memory=None, directory=None, prefix=None, projection=None, solver=None,
    _debug_input_addresses=false
))]
#[allow(clippy::too_many_arguments)]
fn grid2time<'py>(
    py: Python<'py>,
    model: OneOrMany<PyReadonlyArray3<'py, f64>>,
    origin: Vec<f64>,
    spacing: Vec<f64>,
    station: &Bound<'py, PyAny>,
    station_xyz: PyReadonlyArray2<'py, f64>,
    phase: OneOrMany<String>,
    mode: Option<&str>,
    angles: Option<bool>,
    max_memory: Option<u64>,
    directory: Option<std::path::PathBuf>,
    prefix: Option<String>,
    projection: Option<PyRef<'py, PyProjection>>,
    solver: Option<&str>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyList>> {
    let station = Strings::extract_owned(station, "station")?;
    let (arrays, phases) = (model.into_vec(), phase.into_vec());
    if arrays.len() != phases.len() {
        return Err(value_error(format!(
            "{} models for {} phases",
            arrays.len(),
            phases.len()
        )));
    }
    let mut addresses = Addresses::new(_debug_input_addresses);
    let views = arrays
        .iter()
        .enumerate()
        .map(|(i, a)| addresses.view(a, &format!("model[{i}]")))
        .collect::<PyResult<Vec<_>>>()?;
    let Some(first) = views.first() else {
        return Err(value_error("no models"));
    };
    let (nx, ny, nz) = first.dim();
    let g = geometry([nx, ny, nz], origin, spacing)?;
    let models: Vec<(&str, ArrayView3<f64>)> = phases
        .iter()
        .map(String::as_str)
        .zip(views.iter().cloned())
        .collect();
    let xyz = addresses.view(&station_xyz, "station_xyz")?;
    if xyz.dim() != (station.len(), 3) {
        return Err(value_error("station_xyz: must be (len(station), 3)"));
    }
    let stations: Vec<Station> = station
        .iter()
        .zip(xyz.rows())
        .map(|(l, r)| Station {
            label: l.clone(),
            x: km(r[0]),
            y: km(r[1]),
            z: km(r[2]),
        })
        .collect();
    let mut opts = TimeGridOptions::default();
    if let Some(m) = mode {
        opts.mode = parse_mode(m)?;
    }
    if let Some(a) = angles {
        opts.angles = a;
    }
    if let Some(b) = max_memory {
        opts.max_memory = usize::try_from(b).unwrap_or(usize::MAX);
    }
    if let Some(s) = solver {
        opts.solver = seis_nonlinloc::Solver::parse(s).map_err(value_error)?;
    }
    enum Out {
        Grid(Box<seis_nonlinloc::TimeGrid>),
        Root(String),
    }
    let each = |sink: &(
                     dyn Fn(usize, usize, NllResult<seis_nonlinloc::TimeGrid>) -> NllResult<Out>
                         + Sync
                 )| {
        detach(py, || {
            seis_nonlinloc::grid2time::grid2time_phases_each(&models, &g, &stations, &opts, sink)
        })?
        .map_err(value_error)
    };
    let out: Vec<NllResult<Out>> = match &directory {
        None => each(&|_, _, r| r.map(|g| Out::Grid(Box::new(g))))?,
        Some(dir) => {
            let prefix = prefix.unwrap_or_else(|| "seis".into());
            let transform = transform_line(projection.as_deref())?;
            for name in [prefix.as_str()]
                .into_iter()
                .chain(phases.iter().map(String::as_str))
                .chain(station.iter().map(String::as_str))
            {
                if name.is_empty()
                    || name.contains(['/', '\\', '\0'])
                    || name == "."
                    || name == ".."
                {
                    return Err(value_error(format!(
                        "{name:?} cannot be part of a file name"
                    )));
                }
            }
            if !dir.is_dir() {
                return Err(value_error(format!(
                    "directory {} does not exist",
                    dir.display()
                )));
            }
            // one file root per grid (phase-major, as the results): two
            // grids writing one root would leave one, or a time and an
            // angle file of different grids. Names are compared ignoring
            // case, as case-insensitive file systems (the macOS and
            // Windows defaults) do.
            let names: Vec<String> = phases
                .iter()
                .flat_map(|p| {
                    let prefix = &prefix;
                    station.iter().map(move |s| format!("{prefix}.{p}.{s}"))
                })
                .collect();
            let mut seen = std::collections::HashSet::with_capacity(names.len());
            if let Some(dup) = names.iter().find(|n| !seen.insert(n.to_lowercase())) {
                return Err(value_error(format!(
                    "two grids would be written to {} (phase or station names repeated, \
                     also ignoring case)",
                    dir.join(dup).display()
                )));
            }
            let roots: Vec<std::path::PathBuf> = names.iter().map(|n| dir.join(n)).collect();
            each(&|p, i, r| {
                let root = &roots[p * station.len() + i];
                let tg = r?;
                seis_nonlinloc::io::write_time_grid(root, &tg, &transform)?;
                Ok(Out::Root(root.to_string_lossy().into_owned()))
            })?
        }
    };
    let list = PyList::empty(py);
    for r in out {
        let d = PyDict::new(py);
        match r {
            Ok(Out::Grid(tg)) => {
                d.set_item("times", tg.times.into_pyarray(py))?;
                if let Some(a) = tg.angles {
                    d.set_item("angles", a.packed.into_pyarray(py))?;
                }
            }
            Ok(Out::Root(root)) => d.set_item("root", root)?,
            Err(e) => d.set_item("error", e.to_string())?,
        }
        list.append(d)?;
    }
    if _debug_input_addresses {
        let d = PyDict::new(py);
        addresses.attach(&d)?;
        list.append(d)?;
    }
    Ok(list)
}

/// The ``TRANSFORM`` line of grid headers for ``projection`` (``NONE``
/// without one).
fn transform_line(projection: Option<&PyProjection>) -> PyResult<String> {
    let Some(p) = projection else {
        return Ok("TRANSFORM  NONE".into());
    };
    p.inner.nll_transform_line().ok_or_else(|| {
        value_error(format!(
            "projection {} cannot be written in a NonLinLoc header (PROJ or custom \
             ellipsoid, aeqd or merc, or an origin outside NonLinLoc's ranges)",
            p.inner
        ))
    })
}

/// A shared ``Projection`` (the identity for ``TRANS NONE``, so passing it
/// on keeps the frame).
fn projection_object(p: Projection) -> PyProjection {
    PyProjection { inner: p }
}

fn parse_mode(m: &str) -> PyResult<TimeGridMode> {
    match m {
        "2D" | "GRID2D" => Ok(TimeGridMode::Grid2D),
        "3D" | "GRID3D" => Ok(TimeGridMode::Grid3D),
        _ => Err(value_error(format!("mode {m:?} is not \"2D\" or \"3D\""))),
    }
}

// ---------------------------------------------------------------- locate

/// The search algorithm (``search``) by name.
#[derive(Clone, Copy, PartialEq)]
enum SearchKind {
    OctTree,
    Grid,
}

const SEARCH_NAMES: &[(&str, SearchKind)] =
    &[("octree", SearchKind::OctTree), ("grid", SearchKind::Grid)];

impl Setting for SearchKind {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        choice(value, name, SEARCH_NAMES)
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        choice_name(self, SEARCH_NAMES).to_string().put(py)
    }
}

/// ``octree``: ``(nx, ny, nz, min_node_size, max_nodes,
/// stop_on_min_node_size)`` of ``LOCSEARCH OCT``, ``min_node_size`` in m
/// (the scatter count is
/// ``n_samples``). `given` records whether the caller set it, as only an
/// oct-tree search takes it.
#[derive(Clone, Copy)]
struct Octree {
    params: OctTreeParams,
    given: bool,
}

impl Setting for Octree {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let t = match value.cast::<PyTuple>() {
            Ok(t) if t.len() == 6 => t,
            _ => return Err(expected(name, "a tuple of 6 values", value)),
        };
        let params = OctTreeParams {
            init_num_cells: [
                usize::get(&t.get_item(0)?, name)?,
                usize::get(&t.get_item(1)?, name)?,
                usize::get(&t.get_item(2)?, name)?,
            ],
            min_node_size: km(f64::get(&t.get_item(3)?, name)?),
            max_num_nodes: usize::get(&t.get_item(4)?, name)?,
            stop_on_min_node_size: bool::get(&t.get_item(5)?, name)?,
            ..OctTreeParams::default()
        };
        Ok(Self {
            params,
            given: true,
        })
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let p = &self.params;
        let [nx, ny, nz] = p.init_num_cells;
        let t = (
            nx,
            ny,
            nz,
            m(p.min_node_size),
            p.max_num_nodes,
            p.stop_on_min_node_size,
        );
        Ok(t.into_pyobject(py)?.into_any())
    }
}

impl Setting for Method {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        Method::parse(&String::get(value, name)?).map_err(|e| value_error(format!("{name}: {e}")))
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.as_str().to_string().put(py)
    }
}

/// ``gau2``: ``LOCGAU2`` ``(fraction, min, max)``, or ``False`` for none.
struct Gau2(Option<Gaussian2>);

impl From<Gau2> for Option<Gaussian2> {
    fn from(g: Gau2) -> Self {
        g.0
    }
}

impl From<Option<Gaussian2>> for Gau2 {
    fn from(g: Option<Gaussian2>) -> Self {
        Self(g)
    }
}

impl Setting for Gau2 {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        if value.extract::<bool>().is_ok_and(|b| !b) {
            return Ok(Self(None));
        }
        let (fraction, min, max) = value
            .extract::<(f64, f64, f64)>()
            .map_err(|_| expected(name, "(fraction, min, max) or False", value))?;
        Ok(Self(Some(Gaussian2 { fraction, min, max })))
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(match self.0 {
            Some(g) => (g.fraction, g.min, g.max).into_pyobject(py)?.into_any(),
            None => PyBool::new(py, false).to_owned().into_any(),
        })
    }
}

const DUPLICATE_NAMES: &[(&str, DuplicatePolicy)] = &[
    ("reject", DuplicatePolicy::RejectAll),
    ("same_time", DuplicatePolicy::RejectSameTime),
    ("keep", DuplicatePolicy::Keep),
];

impl Setting for DuplicatePolicy {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        choice(value, name, DUPLICATE_NAMES)
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        choice_name(self, DUPLICATE_NAMES).to_string().put(py)
    }
}

/// ``LOCPHASEID`` ``(phase, [codes])`` pairs.
fn phase_ids(ids: &[(String, Vec<String>)]) -> PhaseIds {
    let mut p = PhaseIds::new();
    for (phase, codes) in ids {
        let codes: Vec<&str> = codes.iter().map(String::as_str).collect();
        p.add(phase, &codes);
    }
    p
}

impl Setting for PhaseIds {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let ids: Vec<(String, Vec<String>)> = value
            .extract()
            .map_err(|_| expected(name, "a sequence of (phase, [codes]) pairs", value))?;
        Ok(phase_ids(&ids))
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(self.entries().to_vec().into_pyobject(py)?.into_any())
    }
}

impl Setting for Projection {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let p = value
            .cast::<PyProjection>()
            .map_err(|_| expected(name, "a seis Projection", value))?;
        Ok(p.get().inner.clone())
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(projection_object(self.clone())
            .into_pyobject(py)?
            .into_any())
    }
}

impl Setting for Vec<StationDelay> {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let rows: Vec<(String, String, f64)> = value
            .extract()
            .map_err(|_| expected(name, "a sequence of (station, phase, delay)", value))?;
        Ok(rows
            .into_iter()
            .map(|(station, phase, delay)| StationDelay {
                station,
                phase,
                delay,
            })
            .collect())
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let rows: Vec<(String, String, f64)> = self
            .iter()
            .map(|x| (x.station.clone(), x.phase.clone(), x.delay))
            .collect();
        Ok(rows.into_pyobject(py)?.into_any())
    }
}

impl Setting for Vec<Exclude> {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        let rows: Vec<(String, String)> = value
            .extract()
            .map_err(|_| expected(name, "a sequence of (station, phase)", value))?;
        Ok(rows
            .into_iter()
            .map(|(station, phase)| Exclude { station, phase })
            .collect())
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let rows: Vec<(String, String)> = self
            .iter()
            .map(|x| (x.station.clone(), x.phase.clone()))
            .collect();
        Ok(rows.into_pyobject(py)?.into_any())
    }
}

/// The keyword parameters of ``locate`` (``**params``): NLLoc's location
/// statements but the search grid. ``search``, ``octree`` and
/// ``n_samples`` together make ``LOCSEARCH`` ([`Params::config`]).
struct Params {
    search: SearchKind,
    octree: Octree,
    num_scatter: usize,
    config: LocateConfig,
}

settings! { Params {
    search, octree, "n_samples" => num_scatter,
    "method" => config.method,
    "sigma_time" => config.gaussian.sigma_t,
    "correlation_length" => config.gaussian.corr_len as Metres,
    "gau2" => config.gaussian2 as Gau2,
    "min_picks" => config.min_num_arrivals,
    "max_picks" => config.max_num_arrivals,
    "min_s_picks" => config.min_num_s_arrivals,
    "vp_vs_ratio" => config.vp_vs_ratio,
    "max_station_grid_distance" => config.max_dist_sta_grid as Metres,
    "min_station_grid_distance" => config.min_dist_sta_grid as Metres,
    "duplicates" => config.duplicates,
    "use_prior_weights" => config.use_prior_weights,
    "angles" => config.angles,
    "phase_ids" => config.phase_ids,
    "projection" => config.projection,
    "delays" => config.delays,
    "exclude" => config.exclude,
    "seed" => config.seed,
    "keep_scatter" => config.keep_scatter,
    "keep_pdf" => config.keep_pdf,
    "legacy_nonlinloc" => config.legacy_nonlinloc,
} }

/// The search grid of a call without one (``check_params`` and the
/// defaults): 2 nodes per axis, the fewest an oct-tree search takes.
fn placeholder_grid() -> GridGeometry {
    GridGeometry::new([2, 2, 2], [0.0; 3], [1.0; 3]).expect("a 2x2x2 grid of 1 km cells is valid")
}

impl Params {
    /// The settings of `config` (``given`` false: as defaults).
    fn of(config: &LocateConfig) -> Self {
        let (octree, num_scatter, search) = match config.search {
            Search::OctTree(p) => (p, p.num_scatter, SearchKind::OctTree),
            Search::Grid { num_scatter } => {
                (OctTreeParams::default(), num_scatter, SearchKind::Grid)
            }
        };
        Self {
            search,
            octree: Octree {
                params: octree,
                given: false,
            },
            num_scatter,
            config: config.clone(),
        }
    }

    /// The location configuration on the search grid `grid`, validated.
    fn config(mut self, grid: GridGeometry) -> PyResult<LocateConfig> {
        self.config.search = match self.search {
            SearchKind::OctTree => Search::OctTree(OctTreeParams {
                num_scatter: self.num_scatter,
                ..self.octree.params
            }),
            SearchKind::Grid if self.octree.given => {
                return Err(value_error("octree applies only to search=\"octree\""));
            }
            SearchKind::Grid => Search::Grid {
                num_scatter: self.num_scatter,
            },
        };
        self.config.grid = grid;
        self.config.validate().map_err(value_error)?;
        Ok(self.config)
    }
}

/// [`Params`] from the keyword parameters of `function` (``None``: the
/// default).
fn params(params: Option<&Bound<'_, PyDict>>, function: &str) -> PyResult<Params> {
    let mut p = Params::of(&LocateConfig::with_defaults(placeholder_grid()));
    apply(&mut p, params, function)?;
    Ok(p)
}

/// Check the keyword parameters of ``locate`` without any picks or grids:
/// ``TypeError`` for an unknown name, ``ValueError`` for a bad value. The
/// search grid (``search_shape``, ``search_origin``, ``search_spacing``,
/// all or none; origin and spacing in m) is checked with them when given.
#[pyfunction]
#[pyo3(signature = (*, search_shape=None, search_origin=None, search_spacing=None, **params))]
fn check_params(
    search_shape: Option<Vec<i64>>,
    search_origin: Option<Vec<f64>>,
    search_spacing: Option<Vec<f64>>,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let grid = match (search_shape, search_origin, search_spacing) {
        (Some(shape), Some(origin), Some(spacing)) => geometry(shape3(shape)?, origin, spacing)?,
        (None, None, None) => placeholder_grid(),
        _ => {
            return Err(value_error(
                "give all of search_shape, search_origin and search_spacing, or none",
            ));
        }
    };
    self::params(params, "check_params")?.config(grid).map(drop)
}

/// Locate events (NLLoc).
///
/// Picks are columns: ``station`` labels, ``phase``, ``time`` (s since
/// 1970-01-01), ``error`` (s), optional ``weight`` and ``instrument``;
/// ``offsets`` (int64, length events + 1) delimit the events and
/// ``random_stream`` (int64) optionally names each event's random stream.
/// Travel-time grids are parallel lists: ``grid_times`` (float32 or
/// float64 3D arrays, borrowed), ``grid_station``, ``grid_phase``,
/// ``grid_mode`` ("2D"/"3D"), ``grid_origin`` / ``grid_spacing`` /
/// ``grid_source`` (``(k, 3)`` m) and optional packed ``grid_angles``
/// (float32 3D or None). The search grid is ``search_shape``,
/// ``search_origin``, ``search_spacing`` (m). The keyword parameters
/// (``**params``, see ``DEFAULTS``) left ``None`` take their defaults.
/// Returns a dict of columns (see ``seis.locate.nonlinloc.locate_arrays``).
#[pyfunction]
#[pyo3(signature = (
    station, phase, time, error, offsets, grid_times, grid_station, grid_phase, grid_mode,
    grid_origin, grid_spacing, grid_source, search_shape, search_origin, search_spacing, *,
    weight=None, instrument=None, random_stream=None, grid_angles=None,
    _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn locate<'py>(
    py: Python<'py>,
    station: &Bound<'py, PyAny>,
    phase: &Bound<'py, PyAny>,
    time: PyReadonlyArray1<'py, f64>,
    error: PyReadonlyArray1<'py, f64>,
    offsets: PyReadonlyArray1<'py, i64>,
    grid_times: Vec<Bound<'py, PyAny>>,
    grid_station: &Bound<'py, PyAny>,
    grid_phase: &Bound<'py, PyAny>,
    grid_mode: &Bound<'py, PyAny>,
    grid_origin: PyReadonlyArray2<'py, f64>,
    grid_spacing: PyReadonlyArray2<'py, f64>,
    grid_source: PyReadonlyArray2<'py, f64>,
    search_shape: Vec<i64>,
    search_origin: Vec<f64>,
    search_spacing: Vec<f64>,
    weight: Option<PyReadonlyArray1<'py, f64>>,
    instrument: Option<&Bound<'py, PyAny>>,
    random_stream: Option<PyReadonlyArray1<'py, i64>>,
    grid_angles: Option<Vec<Option<PyReadonlyArray3<'py, f32>>>>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let params = self::params(params, "locate")?;
    let c = params.config(geometry(
        shape3(search_shape)?,
        search_origin,
        search_spacing,
    )?)?;

    // Picks and events.
    let station = Strings::extract_owned(station, "station")?;
    let phase = Strings::extract_owned(phase, "phase")?;
    let instrument = instrument
        .map(|v| Strings::extract_owned(v, "instrument"))
        .transpose()?;
    let mut addresses = Addresses::new(_debug_input_addresses);
    let picks = Picks {
        station: &station,
        phase: &phase,
        time: addresses.view(&time, "time")?,
        error: addresses.view(&error, "error")?,
        weight: addresses.view_opt(&weight, "weight")?,
        instrument: instrument.as_deref(),
    };
    let events = Events {
        offsets: addresses.view(&offsets, "offsets")?,
        stream: addresses.view_opt(&random_stream, "random_stream")?,
    };

    // Grids.
    let grid_station = Strings::extract_owned(grid_station, "grid_station")?;
    let grid_phase = Strings::extract_owned(grid_phase, "grid_phase")?;
    let grid_mode = Strings::extract_owned(grid_mode, "grid_mode")?;
    let k = grid_times.len();
    let (go, gs, gx) = (
        view(&grid_origin, "grid_origin")?,
        view(&grid_spacing, "grid_spacing")?,
        view(&grid_source, "grid_source")?,
    );
    let angles_in = grid_angles.unwrap_or_default();
    if grid_station.len() != k
        || grid_phase.len() != k
        || grid_mode.len() != k
        || go.dim() != (k, 3)
        || gs.dim() != (k, 3)
        || gx.dim() != (k, 3)
        || !(angles_in.is_empty() || angles_in.len() == k)
    {
        return Err(value_error(
            "grid_* inputs must describe the same number of grids ((k, 3) for coordinates)",
        ));
    }
    let arrays: Vec<Grid3> = grid_times
        .iter()
        .enumerate()
        .map(|(i, a)| Grid3::extract(&format!("grid_times[{i}]"), a))
        .collect::<PyResult<_>>()?;
    let mut grids = Vec::with_capacity(k);
    for i in 0..k {
        let name = format!("grid_times[{i}]");
        // recorded below, from the grids as built
        let times = arrays[i].values(&name, &mut Addresses::new(false))?;
        let s = times.shape();
        let geo = GridGeometry::new(
            s,
            [km(go[[i, 0]]), km(go[[i, 1]]), km(go[[i, 2]])],
            [km(gs[[i, 0]]), km(gs[[i, 1]]), km(gs[[i, 2]])],
        )
        .map_err(|e| value_error(format!("{name}: {e}")))?;
        let ang = match angles_in.get(i) {
            Some(Some(a)) => Some(AngleValues::Packed(view(a, &format!("grid_angles[{i}]"))?)),
            _ => None,
        };
        let g = TravelTimeGrid::new(
            Station {
                label: grid_station[i].clone(),
                x: km(gx[[i, 0]]),
                y: km(gx[[i, 1]]),
                z: km(gx[[i, 2]]),
            },
            &grid_phase[i],
            parse_mode(&grid_mode[i])?,
            geo,
            times,
            ang,
        )
        .map_err(|e| value_error(format!("{name}: {e}")))?;
        grids.push(g);
    }
    // the buffers the location reads, from the grids as built
    for (i, g) in grids.iter().enumerate() {
        match &g.times {
            GridValues::F32(v) => addresses.record(&format!("grid_times[{i}]"), v.as_ptr()),
            GridValues::F64(v) => addresses.record(&format!("grid_times[{i}]"), v.as_ptr()),
        }
        if let Some(AngleValues::Packed(a)) = &g.angles {
            addresses.record(&format!("grid_angles[{i}]"), a.as_ptr());
        }
    }
    let legacy = c.legacy_nonlinloc;
    // NLLoc's oct-tree Pmax is a likelihood; its grid search's a density
    let likelihood = legacy && matches!(c.search, Search::OctTree(_));
    let result = detach(py, || {
        seis_nonlinloc::locate_events(&picks, &events, &grids, &c)
    })?
    .map_err(value_error)?;
    // serial: the GIL is released without seis's pool
    let (out, search_info) = detach_serial(py, |u| {
        let o = to_metres(Locations::from_events(&result, legacy), likelihood);
        let search: Vec<String> = o.search.iter().map(SearchInfo::text).collect();
        (o, u.text(&search))
    });
    let d = columns(py, out, search_info)?;
    addresses.attach(&d)?;
    Ok(d)
}

/// Natural log of the cubic metres in a cubic kilometre.
const LN_M3_PER_KM3: f64 = 9.0 * std::f64::consts::LN_10;

/// Columns `c` of every row of `a` in metres.
fn columns_to_m(a: &mut Array2<f64>, c: std::ops::Range<usize>) {
    for mut row in a.rows_mut() {
        for j in c.clone() {
            row[j] = m(row[j]);
        }
    }
}

/// The crate's results (km) in metres: coordinates, distances and axis
/// lengths in m, covariances in m², the search's smallest cell in m and its
/// volumes (the integral and the scatter volume) in m³, and the pdf
/// normalized to unit integral over m³ (``prob_max``, the ``ln pdf`` of
/// ``pdf`` and of the scatter samples, which a grid search normalizes as
/// ``pdf``). With
/// ``likelihood`` (a legacy oct-tree search), ``prob_max`` is NLLoc's
/// unnormalized ``Pmax`` (a likelihood without a volume) and stays as it
/// is; a legacy grid search's is a density, converted as the others.
fn to_metres(mut o: Locations, likelihood: bool) -> Locations {
    o.hypocenter.mapv_inplace(m);
    o.expectation.mapv_inplace(m);
    o.covariance.mapv_inplace(|v| m(m(v)));
    for c in [2, 5, 8] {
        columns_to_m(&mut o.ellipsoid, c..c + 1);
    }
    columns_to_m(&mut o.ellipse, 1..3);
    columns_to_m(&mut o.confidence_ellipsoid, 0..3);
    o.arrival_station.mapv_inplace(m);
    columns_to_m(&mut o.scatter, 0..3);
    for mut row in o.scatter.rows_mut() {
        row[3] -= LN_M3_PER_KM3;
    }
    columns_to_m(&mut o.pdf, 0..6);
    for mut row in o.pdf.rows_mut() {
        row[6] -= LN_M3_PER_KM3;
    }
    if !likelihood {
        for p in &mut o.prob_max {
            *p /= m(m(m(1.0)));
        }
    }
    for s in &mut o.search {
        if let SearchInfo::OctTree {
            smallest,
            integral,
            scatter_volume,
            ..
        } = s
        {
            to_m(smallest);
            for v in scatter_volume.iter_mut().chain([integral]) {
                *v = m(m(m(*v)));
            }
        }
    }
    for v in [
        &mut o.min_distance,
        &mut o.max_distance,
        &mut o.median_distance,
        &mut o.arrival_distance,
    ] {
        to_m(v);
    }
    o
}

/// The result columns, moved into numpy without a copy, with the
/// ``search_info`` text of `o`'s searches, built without the GIL.
fn columns(py: Python<'_>, o: Locations, search_info: Text) -> PyResult<Bound<'_, PyDict>> {
    let out = columns!(py, o;
        status, reason, failure_index, array hypocenter, origin_time, latitude, longitude,
        prob_max, misfit, misfit_max, rms, "used_phase_count" => n_phases,
        "azimuthal_gap" => gap, "secondary_azimuthal_gap" => gap_secondary,
        associated_phase_count, used_station_count, "minimum_distance" => min_distance,
        "maximum_distance" => max_distance, median_distance, vp_vs, vp_vs_pairs,
        array expectation, array expectation_latlon, array covariance, array ellipsoid,
        array ellipse, array confidence_ellipsoid, arrival_event, arrival_pick,
        arrival_ignored, arrival_travel_time, arrival_residual, arrival_weight,
        array "arrival_station_xyz" => arrival_station, arrival_distance, arrival_azimuth,
        arrival_ray_azimuth, "arrival_takeoff_angle" => arrival_ray_dip, arrival_ray_quality,
        "arrival_travel_time_error" => arrival_tt_error, arrival_delay, dropped_event,
        dropped_pick, dropped_reason, scatter_event, array scatter, pdf_event, array pdf,
        text "search_info" = search_info,
    );
    Ok(out.into_dict())
}

// ---------------------------------------------------------------- files

/// Parse a NonLinLoc scatter file's bytes: ``(prob_max, samples)`` with
/// samples ``(n, 4)``: x, y, z (m), pdf value (as written; the file's x, y,
/// z are km).
#[pyfunction]
fn parse_scatter<'py>(
    py: Python<'py>,
    data: &[u8],
) -> PyResult<(f64, Bound<'py, numpy::PyArray2<f64>>)> {
    let (p, mut s) = py
        .detach(|| seis_nonlinloc::io::parse_scatter(data))
        .map_err(value_error)?;
    columns_to_m(&mut s, 0..3);
    Ok((p, s.into_pyarray(py)))
}

/// Scatter file bytes of ``samples`` ``(n, 4)``: x, y, z (m), pdf value
/// (the inverse of ``parse_scatter``; float32 km on disk).
#[pyfunction]
fn format_scatter<'py>(
    py: Python<'py>,
    prob_max: f64,
    samples: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyBytes>> {
    // checked before the km copy (a broadcast array may hold billions)
    let v = view(&samples, "samples")?;
    if v.ncols() != 4 {
        return Err(value_error("scatter samples need 4 columns"));
    }
    limit(
        "the number of scatter samples",
        v.nrows(),
        i32::MAX as usize,
    )?;
    let mut s = v.to_owned();
    for mut row in s.rows_mut() {
        for j in 0..3 {
            row[j] = km(row[j]);
        }
    }
    let b = py
        .detach(|| seis_nonlinloc::io::format_scatter(prob_max, s.view()))
        .map_err(value_error)?;
    Ok(PyBytes::new(py, &b))
}

fn obs_options(
    qual2err: Option<Vec<f64>>,
    phase_ids: Option<Vec<(String, Vec<String>)>>,
) -> ObsOptions {
    let mut o = ObsOptions::default();
    if let Some(q) = qual2err {
        o.qual2err = q;
    }
    if let Some(ids) = phase_ids {
        o.phase_ids = self::phase_ids(&ids);
    }
    o
}

/// The values of `a`, a new contiguous array, moved out.
fn into_vec<T>(a: Array1<T>) -> Vec<T> {
    let (v, start) = a.into_raw_vec_and_offset();
    debug_assert!(start.unwrap_or(0) == 0, "the array is not sliced");
    v
}

/// The columns of `arrivals`, with `weight` as ``weight``; built without
/// the GIL.
fn arrival_columns(u: &Unlocked, arrivals: &[&Arrival], weight: Vec<f64>) -> Built {
    let x = |f: fn(&Arrival) -> f64| arrivals.iter().map(|a| f(a)).collect::<Vec<f64>>();
    let [
        station,
        instrument,
        component,
        onset,
        phase,
        first_motion,
        error_type,
    ] = u.fields(
        arrivals,
        [
            |a| &a.station,
            |a| &a.instrument,
            |a| &a.component,
            |a| &a.onset,
            |a| &a.phase,
            |a| &a.first_motion,
            |a| &a.error_type,
        ],
    );
    let mut b = Built::default();
    b.add("station", station)
        .add("instrument", instrument)
        .add("component", component)
        .add("onset", onset)
        .add("phase", phase)
        .add("first_motion", first_motion)
        .add("error_type", error_type)
        .add("time", x(Arrival::epoch))
        .add("error", x(|a| a.error))
        .add("coda_duration", x(|a| a.coda_duration))
        .add("amplitude", x(|a| a.amplitude))
        .add("period", x(|a| a.period))
        .add("weight", weight);
    b
}

/// Parse NLLOC_OBS text into pick columns (``station``, ``instrument``,
/// ``component``, ``onset``, ``phase``, ``first_motion``, ``time`` (s
/// since 1970), ``error_type``, ``error`` (s), ``coda_duration``,
/// ``amplitude``, ``period``, ``weight``), ``offsets`` (int64, per event)
/// and ``public_id`` (a list, per event, None if absent). Text columns are
/// pyarrow ``large_string`` arrays. ``qual2err`` and ``phase_ids`` as for
/// ``LOCQUAL2ERR`` and ``LOCPHASEID``.
#[pyfunction]
#[pyo3(signature = (text, *, qual2err=None, phase_ids=None))]
fn parse_obs<'py>(
    py: Python<'py>,
    text: &str,
    qual2err: Option<Vec<f64>>,
    phase_ids: Option<Vec<(String, Vec<String>)>>,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = obs_options(qual2err, phase_ids);
    let (built, public_ids) = detach_serial(py, |u| {
        seis_nonlinloc::parse_nlloc_obs(text, &opts).map(|obs| {
            let all: Vec<&Arrival> = obs.arrivals.iter().collect();
            let weight = all.iter().map(|a| a.prior_weight).collect();
            let mut b = arrival_columns(u, &all, weight);
            b.add("offsets", into_vec(obs.offsets()));
            (b, obs.public_ids)
        })
    })
    .map_err(value_error)?;
    let c = Columns::new(py);
    c.put_built(built)?.put_value("public_id", public_ids)?;
    Ok(c.into_dict())
}

/// Pick columns of NLLOC_OBS text as ``locate_arrays`` reads them:
/// ``station``, ``phase``, ``instrument`` (text), ``time`` (s since
/// 1970), ``error`` (s), ``weight`` (the prior weight; 0 for ``BOX``
/// errors, which NLLoc ignores) and ``offsets`` (int64, per event).
/// ``qual2err`` and ``phase_ids`` as for ``parse_obs``.
#[pyfunction]
#[pyo3(signature = (text, *, qual2err=None, phase_ids=None))]
fn obs_inputs<'py>(
    py: Python<'py>,
    text: &str,
    qual2err: Option<Vec<f64>>,
    phase_ids: Option<Vec<(String, Vec<String>)>>,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = obs_options(qual2err, phase_ids);
    let built = detach_serial(py, |u| {
        seis_nonlinloc::parse_nlloc_obs(text, &opts).map(|obs| {
            let mut p = obs.picks();
            let [station, phase, instrument] =
                u.take([&mut p.station, &mut p.phase, &mut p.instrument]);
            let mut b = Built::default();
            b.add("station", station)
                .add("phase", phase)
                .add("instrument", instrument)
                .add("time", into_vec(p.time))
                .add("error", into_vec(p.error))
                .add("weight", into_vec(p.weight))
                .add("offsets", into_vec(obs.offsets()));
            b
        })
    })
    .map_err(value_error)?;
    let c = Columns::new(py);
    c.put_built(built)?;
    Ok(c.into_dict())
}

/// NLLOC_OBS text of pick columns (those of ``parse_obs``): ``station``,
/// ``phase``, ``time`` (s since 1970), ``error`` (s) and ``offsets`` (per
/// event) are needed; the other text columns default to ``"?"``,
/// ``error_type`` to ``"GAU"``, ``coda_duration``, ``amplitude`` and
/// ``period`` to -1, ``weight`` to 1 and ``public_id`` to None. Raises
/// ``ValueError`` on columns of other lengths, invalid offsets, an event
/// without picks, text that is empty or not printable ASCII, stations named
/// like a directive, numbers that are not finite or too large for the
/// format, negative ``GAU`` errors or times outside the years 0-9999.
#[pyfunction]
#[pyo3(signature = (station, phase, time, error, offsets, *, instrument=None,
    component=None, onset=None, first_motion=None, error_type=None,
    coda_duration=None, amplitude=None, period=None, weight=None, public_id=None))]
#[allow(clippy::too_many_arguments)]
fn format_obs(
    py: Python<'_>,
    station: &Bound<'_, PyAny>,
    phase: &Bound<'_, PyAny>,
    time: PyReadonlyArray1<'_, f64>,
    error: PyReadonlyArray1<'_, f64>,
    offsets: PyReadonlyArray1<'_, i64>,
    instrument: Option<&Bound<'_, PyAny>>,
    component: Option<&Bound<'_, PyAny>>,
    onset: Option<&Bound<'_, PyAny>>,
    first_motion: Option<&Bound<'_, PyAny>>,
    error_type: Option<&Bound<'_, PyAny>>,
    coda_duration: Option<PyReadonlyArray1<'_, f64>>,
    amplitude: Option<PyReadonlyArray1<'_, f64>>,
    period: Option<PyReadonlyArray1<'_, f64>>,
    weight: Option<PyReadonlyArray1<'_, f64>>,
    public_id: Option<Vec<Option<String>>>,
) -> PyResult<String> {
    let time = view(&time, "time")?;
    let error = view(&error, "error")?;
    let offsets = view(&offsets, "offsets")?;
    let numbers = [
        ("coda_duration", &coda_duration),
        ("amplitude", &amplitude),
        ("period", &period),
        ("weight", &weight),
    ]
    .map(|(name, a)| Ok::<_, PyErr>((name, a.as_ref().map(|a| view(a, name)).transpose()?)));
    let mut num = Vec::with_capacity(4);
    for r in numbers {
        num.push(r?);
    }
    let station = Strings::extract_owned(station, "station")?;
    let phase = Strings::extract_owned(phase, "phase")?;
    let mut texts = Vec::with_capacity(5);
    for (name, values) in [
        ("instrument", instrument),
        ("component", component),
        ("onset", onset),
        ("first_motion", first_motion),
        ("error_type", error_type),
    ] {
        let column = values.map(|v| Strings::extract_owned(v, name));
        texts.push((name, column.transpose()?));
    }
    let mut lens = vec![
        ("station", station.len()),
        ("phase", phase.len()),
        ("time", time.len()),
        ("error", error.len()),
    ];
    lens.extend(
        texts
            .iter()
            .filter_map(|(n, v)| v.as_ref().map(|v| (*n, v.len()))),
    );
    lens.extend(
        num.iter()
            .filter_map(|(n, v)| v.as_ref().map(|v| (*n, v.len()))),
    );
    let n = same_len(&lens, MAX_ROWS)?;
    let n_events = crate::common::offsets("offsets", offsets, n, MAX_EVENTS)?;
    for (e, w) in offsets.windows(2).into_iter().enumerate() {
        let name = format!("the number of picks of event {e}");
        limit(&name, (w[1] - w[0]) as usize, MAX_ARRIVALS)?;
    }
    let public_ids = public_id.unwrap_or_else(|| vec![None; n_events]);
    if public_ids.len() != n_events {
        return Err(value_error(format!(
            "public_id has {} elements for {n_events} events",
            public_ids.len()
        )));
    }
    // the arrivals are built and formatted without the GIL
    py.detach(|| {
        let text = |k: usize, i: usize, null: &str| {
            let column = texts[k].1.as_ref();
            column.map_or_else(|| null.to_string(), |v| v[i].clone())
        };
        let number = |k: usize, i: usize, null: f64| num[k].1.as_ref().map_or(null, |v| v[i]);
        let arrivals = (0..n)
            .map(|i| {
                let day = (time[i] / 86400.0).floor();
                Arrival {
                    station: station[i].clone(),
                    instrument: text(0, i, "?"),
                    component: text(1, i, "?"),
                    onset: text(2, i, "?"),
                    phase: phase[i].clone(),
                    first_motion: text(3, i, "?"),
                    day: day as i64,
                    second: time[i] - day * 86400.0,
                    error_type: text(4, i, "GAU"),
                    error: error[i],
                    coda_duration: number(0, i, -1.0),
                    amplitude: number(1, i, -1.0),
                    period: number(2, i, -1.0),
                    prior_weight: number(3, i, 1.0),
                }
            })
            .collect();
        let obs = seis_nonlinloc::Observations {
            arrivals,
            event_offsets: offsets.iter().map(|&o| o as usize).collect(),
            public_ids,
        };
        seis_nonlinloc::obs::format_nlloc_obs(&obs)
    })
    .map_err(value_error)
}

/// The hyp values in km, by key: the power of 1000 that gives SI units
/// (1 m, 2 m², 3 m³) and whether a negative value is NonLinLoc's
/// "unknown" (-1), kept as it is.
const HYP_UNITS: &[(&str, i32, bool)] = &[
    ("HYPOCENTER.x", 1, false),
    ("HYPOCENTER.y", 1, false),
    ("HYPOCENTER.z", 1, false),
    ("GEOGRAPHIC.Depth", 1, false),
    ("QUALITY.Dist", 1, true),
    ("STATISTICS.ExpectX", 1, false),
    ("STATISTICS.Y", 1, false),
    ("STATISTICS.Z", 1, false),
    ("STATISTICS.CovXX", 2, false),
    ("STATISTICS.XY", 2, false),
    ("STATISTICS.XZ", 2, false),
    ("STATISTICS.YY", 2, false),
    ("STATISTICS.YZ", 2, false),
    ("STATISTICS.ZZ", 2, false),
    ("STATISTICS.Len1", 1, true),
    ("STATISTICS.Len2", 1, true),
    ("STATISTICS.Len3", 1, true),
    ("STAT_GEOG.Depth", 1, false),
    ("MAXIMUM_LIKELIHOOD.Depth", 1, false),
    ("SED_Origin.errx", 1, true),
    ("SED_Origin.erry", 1, true),
    ("SED_Origin.errz", 1, true),
    ("SED_Origin.diffMaxLikeExpect", 1, true),
    ("QML_OriginQuality.minDist", 1, true),
    ("QML_OriginQuality.maxDist", 1, true),
    ("QML_OriginQuality.medDist", 1, true),
    ("QML_OriginUncertainty.horUnc", 1, true),
    ("QML_OriginUncertainty.minHorUnc", 1, true),
    ("QML_OriginUncertainty.maxHorUnc", 1, true),
    ("QML_ConfidenceEllipsoid.semiMajorAxisLength", 1, true),
    ("QML_ConfidenceEllipsoid.semiMinorAxisLength", 1, true),
    (
        "QML_ConfidenceEllipsoid.semiIntermediateAxisLength",
        1,
        true,
    ),
    ("SEARCH.oct_tree_integral", 3, false),
    ("SEARCH.scatter_volume", 3, false),
];

/// Hyp value `x` of `key` in SI units (see [`HYP_UNITS`]).
fn hyp_value(key: &str, x: f64) -> f64 {
    match HYP_UNITS.iter().find(|(k, _, _)| *k == key) {
        Some(&(_, _, true)) if x < 0.0 => x,
        Some(&(_, power, _)) => x * m(1.0).powi(power),
        None => x,
    }
}

/// The phase columns of the hyp `events` (see [`parse_hyp`]), built
/// without the GIL.
fn hyp_phases(u: &Unlocked, events: &[HypEvent]) -> Result<Built, String> {
    let phases = || events.iter().flat_map(|e| &e.phases);
    let arrivals: Vec<&Arrival> = phases().map(|x| &x.0).collect();
    let values = |name: &str| {
        let j = PHASE_VALUES.iter().position(|n| *n == name);
        let j = j.expect("a phase value");
        phases().map(|x| x.1[j]).collect::<Vec<f64>>()
    };
    let mut end = 0;
    let ends = events.iter().map(|e| {
        end += e.phases.len() as i64;
        end
    });
    let offsets: Vec<i64> = std::iter::once(0).chain(ends).collect();
    let mut b = arrival_columns(u, &arrivals, values("weight"));
    b.add(
        "prior_weight",
        arrivals.iter().map(|a| a.prior_weight).collect::<Vec<_>>(),
    );
    for name in PHASE_VALUES {
        let mut col = values(name);
        match name {
            "weight" => {}
            "station_x" | "station_y" | "station_z" | "distance" => {
                to_m(&mut col);
                b.add(name, col);
            }
            "ray_dip" => {
                b.add("takeoff_angle", col);
            }
            "tt_error" => {
                b.add("travel_time_error", col);
            }
            "ray_quality" => {
                let class = |q: &f64| q.fract() == 0.0 && (0.0..=10.0).contains(q);
                if let Some(mut k) = col.iter().position(|q| !class(q)) {
                    let mut event = 0; // (the position, then, in its event)
                    while k >= events[event].phases.len() {
                        k -= events[event].phases.len();
                        event += 1;
                    }
                    return Err(format!(
                        "hyp event {event}, phase {k}: the ray quality must be an integer \
                         from 0 to 10"
                    ));
                }
                b.add(name, col.iter().map(|&q| q as i64).collect::<Vec<_>>());
            }
            _ => {
                b.add(name, col);
            }
        }
    }
    b.add("offsets", offsets);
    Ok(b)
}

/// Parse hyp text (one or more ``NLLOC ... END_NLLOC`` blocks). Returns
/// ``(events, phases)``. ``events`` has one dict per event: ``file_root``,
/// ``status``, ``status_comment``, ``text`` (tag -> text of ``PUBLIC_ID``,
/// ``SIGNATURE``, ``COMMENT``, ``GRID``, ``SEARCH``, ``TRANSFORM``...),
/// ``values`` ("TAG.key" -> number, e.g. ``"HYPOCENTER.x"``,
/// ``"QUALITY.RMS"``; lengths in m, covariances in m², volumes in m³
/// (`HYP_UNITS`), a grid search's ``QUALITY.Pmax`` per m³ (an oct-tree's is
/// a likelihood, as written), NonLinLoc's -1 for an unknown length kept)
/// and ``origin_time`` (s since 1970, NaN if absent). ``phases`` holds the
/// phase lines of every event: pick columns as ``parse_obs`` (``offsets``,
/// int64, per event) plus ``prior_weight``, ``travel_time``, ``residual``,
/// ``weight`` (posterior), ``station_x``, ``station_y``, ``station_z``,
/// ``distance`` (m), ``azimuth``, ``ray_azimuth``, ``takeoff_angle``,
/// ``ray_quality``, ``delay`` and ``travel_time_error``. The ``text`` lines
/// are as written (km).
#[pyfunction]
fn parse_hyp<'py>(
    py: Python<'py>,
    text: &str,
) -> PyResult<(Bound<'py, PyList>, Bound<'py, PyDict>)> {
    let (events, phases) = detach_serial(py, |u| -> Result<_, String> {
        let mut events = rs_parse_hyp(text).map_err(|e| e.to_string())?;
        let phases = hyp_phases(u, &events)?;
        for e in &mut events {
            e.phases = Vec::new(); // (freed here, without the GIL)
        }
        Ok((events, phases))
    })
    .map_err(value_error)?;
    let out = PyList::empty(py);
    for e in events {
        // TRANSFORM GLOBAL's x and y are degrees, not km: they cannot be
        // read as lengths (a repeated TRANSFORM must not hide one).
        if let Some((_, t)) = e
            .text
            .iter()
            .find(|(k, t)| k == "TRANSFORM" && t.split_whitespace().next() == Some("GLOBAL"))
        {
            return Err(value_error(format!(
                "hyp TRANSFORM {}: x and y are degrees in a GLOBAL transform; \
                 only projected transforms (x and y in km) are supported",
                t.trim()
            )));
        }
        let d = PyDict::new(py);
        d.set_item("file_root", &e.file_root)?;
        d.set_item("status", &e.status)?;
        d.set_item("status_comment", &e.status_comment)?;
        let t = PyDict::new(py);
        for (k, v) in &e.text {
            t.set_item(k, v)?;
        }
        d.set_item("text", t)?;
        // a grid search's Pmax is a density (per km^3 in the file), an
        // oct-tree's a likelihood without a volume
        let grid_search = e
            .text
            .iter()
            .any(|(k, t)| k == "SEARCH" && t.split_whitespace().next() == Some("GRID"));
        let v = PyDict::new(py);
        for (k, x) in &e.values {
            if !v.contains(k)? {
                let x = if grid_search && k == "QUALITY.Pmax" {
                    *x / m(m(m(1.0)))
                } else {
                    hyp_value(k, *x)
                };
                v.set_item(k, x)?;
            }
        }
        d.set_item("values", v)?;
        d.set_item("origin_time", e.origin_time)?;
        out.append(d)?;
    }
    let c = Columns::new(py);
    c.put_built(phases)?;
    Ok((out, c.into_dict()))
}

fn value_py<'py>(py: Python<'py>, v: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match v {
        Value::Int(i) => i.into_pyobject(py)?.into_any(),
        Value::Float(f) => f.into_pyobject(py)?.into_any(),
        Value::Str(s) => s.into_pyobject(py)?.into_any(),
        Value::Words(w) => PyList::new(py, w)?.into_any(),
        Value::Floats(f) => PyList::new(py, f)?.into_any(),
    })
}

/// Control-file text parsed with its ``INCLUDE`` files read in place, a
/// relative one from ``root``; an unreadable include file raises the
/// ``OSError`` of its kind (``FileNotFoundError``...), other errors
/// ``ValueError``.
fn read_control(py: Python<'_>, text: &str, root: Option<PathBuf>) -> PyResult<Control> {
    py.detach(|| Control::parse_including(text, root.as_deref()))
        .map_err(|e| match e {
            NllError::Io(e) => PyErr::from(e),
            e => value_error(e),
        })
}

/// Parse control-file text: a list of ``(keyword, fields)`` in file order
/// (comments dropped, ``INCLUDE`` files read in place, relative to
/// ``root``). Known statements have named fields (see ``CONTROL_FIELDS``);
/// others a single ``text`` field.
#[pyfunction]
#[pyo3(signature = (text, *, root=None))]
fn parse_control<'py>(
    py: Python<'py>,
    text: &str,
    root: Option<PathBuf>,
) -> PyResult<Bound<'py, PyList>> {
    let c = read_control(py, text, root)?;
    let out = PyList::empty(py);
    for s in &c.statements {
        let d = PyDict::new(py);
        for (k, v) in &s.fields {
            d.set_item(k, value_py(py, v)?)?;
        }
        out.append((s.keyword.clone(), d))?;
    }
    Ok(out)
}

/// Control-file text of ``(keyword, fields)`` statements (the inverse of
/// ``parse_control``). Field values are written in the schema's order.
#[pyfunction]
fn format_control(statements: Vec<(String, Bound<'_, PyDict>)>) -> PyResult<String> {
    let mut c = Control::default();
    for (kw, fields) in statements {
        let schema = seis_nonlinloc::control::SCHEMAS
            .iter()
            .find(|(k, _)| *k == kw);
        let names: Vec<String> = match schema {
            Some((_, f)) => f.iter().map(|(n, _)| n.to_string()).collect(),
            None => vec!["text".into()],
        };
        for k in fields.keys() {
            let k: String = k.extract()?;
            if !names.contains(&k) {
                return Err(value_error(format!("{kw}: unknown field {k:?}")));
            }
        }
        let mut out = Vec::new();
        for n in names {
            let Some(v) = fields.get_item(&n)? else {
                continue;
            };
            let value = if let Ok(i) = v.extract::<i64>() {
                Value::Int(i)
            } else if let Ok(f) = v.extract::<f64>() {
                Value::Float(f)
            } else if let Ok(s) = v.extract::<String>() {
                Value::Str(s)
            } else if let Ok(f) = v.extract::<Vec<f64>>() {
                Value::Floats(f)
            } else if let Ok(w) = v.extract::<Vec<String>>() {
                Value::Words(w)
            } else {
                return Err(value_error(format!("{kw}.{n}: unsupported value")));
            };
            out.push((n, value));
        }
        c.statements.push(Statement {
            keyword: kw,
            fields: out,
        });
    }
    let text = c.text();
    // the text must read back to the same statements
    Control::parse(&text).map_err(value_error)?;
    Ok(text)
}

/// Inputs derived from a control file, in metres and m/s: ``layers``
/// ``(n, 7)`` (as ``vel2grid`` takes them), ``model_grid`` (shape, origin,
/// spacing, grid type) or None, ``mode`` and ``angles`` (GTMODE) or None,
/// ``stations`` (labels, ``(n, 3)`` m),
/// ``projection`` (TRANS arguments), ``qual2err``, ``phase_ids`` and
/// ``locate`` (keyword arguments of ``locate``, or None without the LOC
/// statements it needs). ``INCLUDE`` files are read as ``parse_control``
/// reads them.
#[pyfunction]
#[pyo3(signature = (text, *, root=None))]
fn control_inputs<'py>(
    py: Python<'py>,
    text: &str,
    root: Option<PathBuf>,
) -> PyResult<Bound<'py, PyDict>> {
    let c = read_control(py, text, root)?;
    let d = PyDict::new(py);
    let layers = c.layers().map_err(value_error)?;
    let rows: Vec<[f64; 7]> = layers
        .iter()
        .map(|l| {
            [
                m(l.depth),
                m(l.vp),
                l.vp_grad,
                m(l.vs),
                l.vs_grad,
                l.density * KG_M3_PER_G_CM3,
                l.density_grad,
            ]
        })
        .collect();
    let n = rows.len();
    d.set_item(
        "layers",
        Array2::from_shape_vec((n, 7), rows.into_flattened())
            .expect("7 per row")
            .into_pyarray(py),
    )?;
    match c.model_grid() {
        Ok((g, t)) => d.set_item(
            "model_grid",
            (
                g.shape.to_vec(),
                g.origin.map(m).to_vec(),
                g.spacing.map(m).to_vec(),
                t,
            ),
        )?,
        Err(_) => d.set_item("model_grid", py.None())?,
    }
    match c.time_mode() {
        Ok((m, a)) => {
            d.set_item(
                "mode",
                if m == TimeGridMode::Grid2D {
                    "2D"
                } else {
                    "3D"
                },
            )?;
            d.set_item("angles", a)?;
        }
        Err(_) => {
            d.set_item("mode", py.None())?;
            d.set_item("angles", py.None())?;
        }
    }
    let st = c.stations().map_err(value_error)?;
    d.set_item(
        "station",
        st.iter().map(|s| s.label.clone()).collect::<Vec<_>>(),
    )?;
    let xyz: Vec<f64> = st.iter().flat_map(|s| [m(s.x), m(s.y), m(s.z)]).collect();
    d.set_item(
        "station_xyz",
        Array2::from_shape_vec((st.len(), 3), xyz)
            .expect("3 per row")
            .into_pyarray(py),
    )?;
    d.set_item(
        "projection",
        projection_object(c.projection().map_err(value_error)?),
    )?;
    d.set_item("qual2err", c.qual2err())?;
    let ids: Vec<(String, Vec<String>)> = c
        .all("LOCPHASEID")
        .filter_map(|s| match (s.get("phase"), s.get("codes")) {
            (Some(Value::Str(p)), Some(Value::Words(w))) => Some((p.clone(), w.clone())),
            _ => None,
        })
        .collect();
    d.set_item("phase_ids", if ids.is_empty() { None } else { Some(ids) })?;
    let loc = match c.locate_config() {
        Ok(cfg) => Some(config_kwargs(py, &cfg)?),
        Err(_) if c.last("LOCGRID").is_none() || c.last("LOCSEARCH").is_none() => None,
        Err(e) => return Err(value_error(e)),
    };
    d.set_item("locate", loc)?;
    Ok(d)
}

/// Keyword arguments of ``locate`` of `c`, the search grid included.
fn config_kwargs<'py>(py: Python<'py>, c: &LocateConfig) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let g = &c.grid;
    d.set_item("search_shape", g.shape.to_vec())?;
    d.set_item("search_origin", g.origin.map(m).to_vec())?;
    d.set_item("search_spacing", g.spacing.map(m).to_vec())?;
    let p = Params::of(c);
    p.dump(&d)?;
    // a control file's negative seed reads back as before (``CONTROL``)
    d.set_item("seed", c.seed as i64)?;
    if p.search == SearchKind::Grid {
        // only an oct-tree search takes it
        d.del_item("octree")?;
    }
    Ok(d)
}

/// The Rust defaults of the parameters, by their Python names: those of
/// ``locate`` (``**params``), then those of ``grid2time``, ``model_grid``
/// and the NLLOC_OBS readers.
fn defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = dump(py, &params(None, "defaults")?)?;
    debug_assert_eq!(d.len(), Params::NAMES.len());
    let t = TimeGridOptions::default();
    d.set_item(
        "mode",
        if t.mode == TimeGridMode::Grid2D {
            "2D"
        } else {
            "3D"
        },
    )?;
    d.set_item("max_memory", t.max_memory)?;
    d.set_item("solver", t.solver.name())?;
    d.set_item("grid_type", "SLOW_LEN")?;
    d.set_item("qual2err", ObsOptions::default().qual2err)?;
    Ok(d)
}

/// The largest inputs of a call (``seis.locate.nonlinloc.LIMITS``).
fn limits(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let limits = PyDict::new(py);
    limits.set_item("max_grid_nodes", MAX_GRID_NODES)?;
    limits.set_item("max_search_nodes", MAX_SEARCH_NODES)?;
    limits.set_item("max_octree_nodes", MAX_OCTREE_NODES)?;
    limits.set_item("max_scatter", MAX_SCATTER)?;
    limits.set_item("max_picks", MAX_ARRIVALS)?;
    limits.set_item("max_events", MAX_EVENTS)?;
    Ok(limits)
}

fn control_fields(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    for (kw, fields) in seis_nonlinloc::control::SCHEMAS {
        d.set_item(*kw, fields.iter().map(|(n, _)| *n).collect::<Vec<_>>())?;
    }
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; vel2grid, model_grid, grid2time, locate, check_params, parse_scatter,
        format_scatter, parse_obs, obs_inputs, format_obs, parse_hyp, parse_control,
        format_control, control_inputs);
    m.add("DEFAULTS", defaults(m.py())?)?;
    m.add("LIMITS", limits(m.py())?)?;
    m.add("CONTROL_FIELDS", control_fields(m.py())?)?;
    let py = m.py();
    let names = |pairs: Vec<(i64, &'static str)>| -> PyResult<Bound<'_, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in pairs {
            d.set_item(k, v)?;
        }
        Ok(d)
    };
    use seis_nonlinloc::{DropReason, IgnoreReason, Reason, Status};
    m.add(
        "STATUS",
        names(Status::NAMES.iter().map(|&(c, n)| (c as i64, n)).collect())?,
    )?;
    m.add(
        "REASONS",
        names(Reason::NAMES.iter().map(|&(c, n)| (c as i64, n)).collect())?,
    )?;
    m.add(
        "DROP_REASONS",
        names(
            DropReason::NAMES
                .iter()
                .map(|&(c, n)| (c as i64, n))
                .collect(),
        )?,
    )?;
    m.add(
        "IGNORE_REASONS",
        names(
            IgnoreReason::NAMES
                .iter()
                .map(|&(c, n)| (c as i64, n))
                .collect(),
        )?,
    )?;
    Ok(())
}
