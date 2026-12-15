//! Bindings of the NonLinLoc rewrite (``aseis._aseis.nonlinloc``).
//!
//! Array inputs are borrowed numpy arrays (any strides, but aligned and
//! with strides that are whole items); travel-time and other grids may be
//! float32 or float64 (e.g. memory-mapped ``.buf`` files). Outputs are Rust
//! vectors and arrays moved into numpy. Coordinates are NonLinLoc's
//! rectangular km: x east, y north, z depth positive down (negative above
//! sea level). Take-off angles are degrees: ``takeoff_angle`` from the
//! downward vertical (QuakeML), ``ray_azimuth`` clockwise from north.
//! Parameters default to ``None``, which means the Rust default (see
//! ``DEFAULTS``). Invalid input raises ``ValueError``.

use aseis_nonlinloc::angles::{self, AngleValues, TakeOff};
use aseis_nonlinloc::control::{Control, Statement, Value};
use aseis_nonlinloc::grid::{GridValues, check_alloc};
use aseis_nonlinloc::hyp::{PHASE_VALUES, parse_hyp as rs_parse_hyp};
use aseis_nonlinloc::interp::interp_value;
use aseis_nonlinloc::io::{FloatType, GridHeader, MappedFile, MappedValue};
use aseis_nonlinloc::locate::{
    MAX_ARRIVALS, MAX_EVENTS, MAX_OCTREE_NODES, MAX_SCATTER, MAX_SEARCH_NODES,
};
use aseis_nonlinloc::{
    DuplicatePolicy, Events, Exclude, Gaussian, Gaussian2, GridGeometry, Layer, LocateConfig,
    Locations, MAX_GRID_NODES, MapProjection, Method, ModelGridType, NllError, ObsOptions,
    OctTreeParams, PhaseIds, Picks, Search, Station, StationDelay, TimeGridMode, TimeGridOptions,
    TravelTimeGrid, WaveType,
};
use numpy::ndarray::{Array1, Array2, ArrayView, ArrayView1, ArrayView3};
use numpy::{Element, IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyBytes, PyDict, PyList};
use rayon::prelude::*;

use crate::common::{Addresses, Columns, MAX_ROWS, count, detach, rows_checked, value_error, view};

fn err<T>(msg: impl std::fmt::Display) -> PyResult<T> {
    Err(value_error(msg))
}

fn arr3<T: Copy>(name: &str, v: Vec<T>) -> PyResult<[T; 3]> {
    <[T; 3]>::try_from(v).or_else(|_| err(format!("{name} needs 3 values")))
}

fn geometry(shape: Vec<i64>, origin: Vec<f64>, spacing: Vec<f64>) -> PyResult<GridGeometry> {
    let s = arr3("shape", shape)?;
    let shape = [
        count("shape", s[0])?,
        count("shape", s[1])?,
        count("shape", s[2])?,
    ];
    GridGeometry::new(shape, arr3("origin", origin)?, arr3("spacing", spacing)?)
        .map_err(value_error)
}

/// A float32 or float64 three-dimensional array borrowed from numpy.
enum Grid3<'py> {
    F32(PyReadonlyArray3<'py, f32>),
    F64(PyReadonlyArray3<'py, f64>),
}

impl<'py> Grid3<'py> {
    fn extract(name: &str, obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(a) = obj.extract::<PyReadonlyArray3<'py, f64>>() {
            return Ok(Self::F64(a));
        }
        if let Ok(a) = obj.extract::<PyReadonlyArray3<'py, f32>>() {
            return Ok(Self::F32(a));
        }
        err(format!(
            "{name} must be a 3-dimensional float32 or float64 array"
        ))
    }

    fn values(&self, name: &str) -> PyResult<GridValues<'_>> {
        Ok(match self {
            Self::F32(a) => GridValues::F32(view(a, name)?),
            Self::F64(a) => GridValues::F64(view(a, name)?),
        })
    }
}

fn shape_of(v: &GridValues) -> [usize; 3] {
    v.shape()
}

/// The points `x`, `y` and `z` of an element-wise function
/// ([`rows_checked`]: at most [`MAX_ROWS`] when every input is broadcast).
fn points<'a>(
    x: &'a PyReadonlyArray1<'_, f64>,
    y: &'a PyReadonlyArray1<'_, f64>,
    z: &'a PyReadonlyArray1<'_, f64>,
) -> PyResult<[ArrayView1<'a, f64>; 3]> {
    let (x, y, z) = (view(x, "x")?, view(y, "y")?, view(z, "z")?);
    rows_checked(&[("x", &x), ("y", &y), ("z", &z)], MAX_ROWS)?;
    Ok([x, y, z])
}

// ---------------------------------------------------------------- grids

/// Model grid of a 1D layered model (Vel2Grid). ``layers`` is ``(n, 7)``:
/// top depth (km), vp, vp gradient, vs, vs gradient (km/s, 1/s), density,
/// density gradient; ``wave`` is ``"P"`` or ``"S"``; ``grid_type`` a
/// NonLinLoc model grid type (``SLOW_LEN`` for Grid2Time).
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
        return err("layers must have 7 columns");
    }
    let layers: Vec<Layer> = l
        .rows()
        .into_iter()
        .map(|r| Layer {
            depth: r[0],
            vp: r[1],
            vp_grad: r[2],
            vs: r[3],
            vs_grad: r[4],
            density: r[5],
            density_grad: r[6],
        })
        .collect();
    let g = geometry(shape, origin, spacing)?;
    let wave = WaveType::parse(wave).map_err(value_error)?;
    let t = ModelGridType::parse(grid_type.unwrap_or("SLOW_LEN")).map_err(value_error)?;
    let m = py
        .detach(|| aseis_nonlinloc::vel2grid(&layers, &g, wave, t))
        .map_err(value_error)?;
    Ok(m.into_pyarray(py))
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
/// (float64, borrowed) for stations ``station`` at ``station_xyz``
/// ``(n, 3)`` (km), computed in parallel with at most about ``max_memory``
/// bytes of working memory. ``model`` and ``phase`` may also be equal-length
/// lists (one model per phase, same geometry): the grids of all phases
/// then run in one parallel loop. Returns one dict per phase and station
/// (phase-major): ``times`` (s, float32) and with angles ``angles``
/// (packed float32 NonLinLoc words), or ``error`` (a message) for a station
/// that failed. With ``directory`` each grid is written as it finishes, to
/// ``<directory>/<prefix>.<phase>.<station>.time`` (and ``.angle``) with the
/// header line ``transform``, and the dict holds that ``root`` instead of
/// arrays. ``solver`` is ``"plfd"`` (Podvin-Lecomte finite differences,
/// the original's method; the default) or ``"fmm"`` (fast marching).
#[pyfunction]
#[pyo3(signature = (
    model, origin, spacing, station, station_xyz, *, phase, mode=None, angles=None,
    max_memory=None, directory=None, prefix=None, transform=None, solver=None,
    _debug_input_addresses=false
))]
#[allow(clippy::too_many_arguments)]
fn grid2time<'py>(
    py: Python<'py>,
    model: OneOrMany<PyReadonlyArray3<'py, f64>>,
    origin: Vec<f64>,
    spacing: Vec<f64>,
    station: Vec<String>,
    station_xyz: PyReadonlyArray2<'py, f64>,
    phase: OneOrMany<String>,
    mode: Option<&str>,
    angles: Option<bool>,
    max_memory: Option<u64>,
    directory: Option<std::path::PathBuf>,
    prefix: Option<String>,
    transform: Option<String>,
    solver: Option<&str>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyList>> {
    let (arrays, phases) = (model.into_vec(), phase.into_vec());
    if arrays.len() != phases.len() {
        return err(format!(
            "{} models for {} phases",
            arrays.len(),
            phases.len()
        ));
    }
    let mut addresses = Addresses::new(_debug_input_addresses);
    let views = arrays
        .iter()
        .enumerate()
        .map(|(i, a)| addresses.view(a, &format!("model[{i}]")))
        .collect::<PyResult<Vec<_>>>()?;
    let Some(first) = views.first() else {
        return err("no models");
    };
    let (nx, ny, nz) = first.dim();
    let g = geometry(vec![nx as i64, ny as i64, nz as i64], origin, spacing)?;
    let models: Vec<(&str, ArrayView3<f64>)> = phases
        .iter()
        .map(String::as_str)
        .zip(views.iter().cloned())
        .collect();
    let xyz = addresses.view(&station_xyz, "station_xyz")?;
    if xyz.dim() != (station.len(), 3) {
        return err("station_xyz must be (len(station), 3)");
    }
    let stations: Vec<Station> = station
        .iter()
        .zip(xyz.rows())
        .map(|(l, r)| Station {
            label: l.clone(),
            x: r[0],
            y: r[1],
            z: r[2],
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
        opts.solver = aseis_nonlinloc::Solver::parse(s).map_err(value_error)?;
    }
    enum Out {
        Grid(Box<aseis_nonlinloc::TimeGrid>),
        Root(String),
    }
    let each = |sink: &(
                     dyn Fn(usize, usize, NllResult<aseis_nonlinloc::TimeGrid>) -> NllResult<Out>
                         + Sync
                 )| {
        detach(py, || {
            aseis_nonlinloc::grid2time::grid2time_phases_each(&models, &g, &stations, &opts, sink)
        })?
        .map_err(value_error)
    };
    let out: Vec<NllResult<Out>> = match &directory {
        None => each(&|_, _, r| r.map(|g| Out::Grid(Box::new(g))))?,
        Some(dir) => {
            let prefix = prefix.unwrap_or_else(|| "aseis".into());
            let transform = transform.unwrap_or_else(|| "TRANSFORM  NONE".into());
            if !transform.starts_with("TRANSFORM") || transform.contains('\n') {
                return err("transform must be one TRANSFORM line");
            }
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
                    return err(format!("{name:?} cannot be part of a file name"));
                }
            }
            if !dir.is_dir() {
                return err(format!("directory {} does not exist", dir.display()));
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
                return err(format!(
                    "two grids would be written to {} (phase or station names repeated, \
                     also ignoring case)",
                    dir.join(dup).display()
                ));
            }
            let roots: Vec<std::path::PathBuf> = names.iter().map(|n| dir.join(n)).collect();
            each(&|p, i, r| {
                let root = &roots[p * station.len() + i];
                let tg = r?;
                aseis_nonlinloc::io::write_time_grid(root, &tg, &transform)?;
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

fn parse_mode(m: &str) -> PyResult<TimeGridMode> {
    match m {
        "2D" | "GRID2D" => Ok(TimeGridMode::Grid2D),
        "3D" | "GRID3D" => Ok(TimeGridMode::Grid3D),
        _ => err(format!("mode {m:?} is not \"2D\" or \"3D\"")),
    }
}

/// Trilinear interpolation of a float32 or float64 grid ``data`` at the
/// points ``(x, y, z)`` (km); NaN outside the grid or next to NaN nodes.
#[pyfunction]
fn interpolate<'py>(
    py: Python<'py>,
    data: Bound<'py, PyAny>,
    origin: Vec<f64>,
    spacing: Vec<f64>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    z: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let data = Grid3::extract("data", &data)?;
    let v = data.values("data")?;
    let s = shape_of(&v);
    let g = geometry(s.iter().map(|&n| n as i64).collect(), origin, spacing)?;
    let [x, y, z] = points(&x, &y, &z)?;
    let out: Vec<f64> = detach(py, || {
        (0..x.len())
            .into_par_iter()
            .map(|i| interp_value(&g, |n| v.get(n), [x[i], y[i], z[i]]))
            .collect()
    })?;
    Ok(out.into_pyarray(py))
}

/// Travel times (s) from a float32 or float64 time grid with source
/// ``source`` (x, y, z km) to the points ``(x, y, z)``, as NLLoc reads them
/// (2D grids by epicentral distance). NaN outside the grid or where a
/// neighbouring node has no time. With a packed ``angles`` grid (float32,
/// same shape) also returns the take-off ``ray_azimuth``,
/// ``takeoff_angle`` (deg; NaN outside the grid and at its edge nodes,
/// whose angles are null) and ``ray_quality``.
#[pyfunction]
#[pyo3(signature = (times, origin, spacing, source, x, y, z, *, mode, angles=None))]
#[allow(clippy::too_many_arguments)]
fn travel_times<'py>(
    py: Python<'py>,
    times: Bound<'py, PyAny>,
    origin: Vec<f64>,
    spacing: Vec<f64>,
    source: Vec<f64>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    z: PyReadonlyArray1<'py, f64>,
    mode: &str,
    angles: Option<PyReadonlyArray3<'py, f32>>,
) -> PyResult<Bound<'py, PyDict>> {
    let times = Grid3::extract("times", &times)?;
    let tv = times.values("times")?;
    let s = shape_of(&tv);
    let g = geometry(s.iter().map(|&n| n as i64).collect(), origin, spacing)?;
    let src = arr3("source", source)?;
    let av = match &angles {
        Some(a) => Some(AngleValues::Packed(view(a, "angles")?)),
        None => None,
    };
    let grid = TravelTimeGrid::new(
        Station {
            label: String::new(),
            x: src[0],
            y: src[1],
            z: src[2],
        },
        "",
        parse_mode(mode)?,
        g,
        tv,
        av,
    )
    .map_err(value_error)?;
    let [x, y, z] = points(&x, &y, &z)?;
    let n = x.len();
    let two_d = grid.mode == TimeGridMode::Grid2D;
    let res: Vec<(f64, TakeOff)> = detach(py, || {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let t = grid.travel_time(x[i], y[i], z[i]).unwrap_or(f64::NAN);
                let mut a = grid
                    .take_off(x[i], y[i], z[i])
                    .unwrap_or(angles::NULL_ANGLES)
                    .or_nan();
                if two_d && a.azimuth.is_finite() {
                    // the 2D grid stores a toward/away flag (as NLLoc)
                    let toward = grid.station.azimuth_from(x[i], y[i]);
                    a.azimuth = angles::resolve_2d_azimuth(a.azimuth, toward);
                }
                (t, a)
            })
            .collect()
    })?;
    let d = Columns::new(py);
    d.put("time", res.iter().map(|r| r.0).collect())?;
    if grid.angles.is_some() {
        d.put("ray_azimuth", res.iter().map(|r| r.1.azimuth).collect())?
            .put("takeoff_angle", res.iter().map(|r| r.1.dip).collect())?
            .put("ray_quality", res.iter().map(|r| r.1.quality).collect())?;
    }
    Ok(d.into_dict())
}

/// Unpack a NonLinLoc angle grid (float32 words) into ``ray_azimuth``,
/// ``takeoff_angle`` (deg; azimuth -1 for reversed 2D rays, NaN for the
/// null angles of edge nodes) and ``ray_quality`` arrays of the same shape.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn unpack_angles<'py>(
    py: Python<'py>,
    packed: PyReadonlyArray3<'py, f32>,
) -> PyResult<(
    Bound<'py, numpy::PyArray3<f64>>,
    Bound<'py, numpy::PyArray3<f64>>,
    Bound<'py, numpy::PyArray3<i64>>,
)> {
    let p = view(&packed, "packed")?;
    let (nx, ny, nz) = p.dim();
    check_alloc([nx, ny, nz], "angle").map_err(value_error)?;
    let (a, d, q) = py.detach(|| angles::unpack_split(p));
    Ok((a.into_pyarray(py), d.into_pyarray(py), q.into_pyarray(py)))
}

/// Pack ``ray_azimuth``, ``takeoff_angle`` (deg) and ``ray_quality`` (0-15)
/// into NonLinLoc angle words (float32); 0.1 deg resolution.
#[pyfunction]
fn pack_angles<'py>(
    py: Python<'py>,
    ray_azimuth: PyReadonlyArray3<'py, f64>,
    takeoff_angle: PyReadonlyArray3<'py, f64>,
    ray_quality: PyReadonlyArray3<'py, i64>,
) -> PyResult<Bound<'py, numpy::PyArray3<f32>>> {
    let (a, d, q) = (
        view(&ray_azimuth, "ray_azimuth")?,
        view(&takeoff_angle, "takeoff_angle")?,
        view(&ray_quality, "ray_quality")?,
    );
    let (nx, ny, nz) = a.dim();
    check_alloc([nx, ny, nz], "angle").map_err(value_error)?;
    let out = py.detach(|| angles::pack_split(a, d, q));
    match out {
        Some(o) => Ok(o.into_pyarray(py)),
        None => err("ray_azimuth, takeoff_angle and ray_quality must have the same shape"),
    }
}

// ---------------------------------------------------------------- locate

/// Locate events (NLLoc).
///
/// Picks are columns: ``station`` labels, ``phase``, ``time`` (s since
/// 1970-01-01), ``error`` (s), optional ``weight`` and ``instrument``;
/// ``offsets`` (int64, length events + 1) delimit the events and
/// ``stream`` (int64) optionally names each event's random stream.
/// Travel-time grids are parallel lists: ``grid_times`` (float32 or
/// float64 3D arrays, borrowed), ``grid_station``, ``grid_phase``,
/// ``grid_mode`` ("2D"/"3D"), ``grid_origin`` / ``grid_spacing`` /
/// ``grid_source`` (``(k, 3)`` km) and optional packed ``grid_angles``
/// (float32 3D or None). The search grid is ``search_shape``,
/// ``search_origin``, ``search_spacing``. Returns a dict of columns (see
/// ``aseis.nonlinloc.locate_arrays``).
#[pyfunction]
#[pyo3(signature = (
    station, phase, time, error, offsets, grid_times, grid_station, grid_phase, grid_mode,
    grid_origin, grid_spacing, grid_source, search_shape, search_origin, search_spacing, *,
    weight=None, instrument=None, stream=None, grid_angles=None, search=None,
    octree=None, num_scatter=None, method=None, sigma_time=None, correlation_length=None,
    gau2=None, min_phases=None, max_phases=None, min_s_phases=None,
    max_station_distance=None, min_station_distance=None, duplicates=None,
    use_prior_weights=None, angles=None, phase_ids=None, projection=None, delays=None,
    exclude=None, seed=None, keep_scatter=None, keep_pdf=None, legacy_nonlinloc=None,
    _debug_input_addresses=false
))]
#[allow(clippy::too_many_arguments)]
fn locate<'py>(
    py: Python<'py>,
    station: Vec<String>,
    phase: Vec<String>,
    time: PyReadonlyArray1<'py, f64>,
    error: PyReadonlyArray1<'py, f64>,
    offsets: PyReadonlyArray1<'py, i64>,
    grid_times: Vec<Bound<'py, PyAny>>,
    grid_station: Vec<String>,
    grid_phase: Vec<String>,
    grid_mode: Vec<String>,
    grid_origin: PyReadonlyArray2<'py, f64>,
    grid_spacing: PyReadonlyArray2<'py, f64>,
    grid_source: PyReadonlyArray2<'py, f64>,
    search_shape: Vec<i64>,
    search_origin: Vec<f64>,
    search_spacing: Vec<f64>,
    weight: Option<PyReadonlyArray1<'py, f64>>,
    instrument: Option<Vec<String>>,
    stream: Option<PyReadonlyArray1<'py, i64>>,
    grid_angles: Option<Vec<Option<PyReadonlyArray3<'py, f32>>>>,
    search: Option<&str>,
    octree: Option<(i64, i64, i64, f64, i64, bool)>,
    num_scatter: Option<i64>,
    method: Option<&str>,
    sigma_time: Option<f64>,
    correlation_length: Option<f64>,
    gau2: Option<Bound<'py, PyAny>>,
    min_phases: Option<i64>,
    max_phases: Option<i64>,
    min_s_phases: Option<i64>,
    max_station_distance: Option<f64>,
    min_station_distance: Option<f64>,
    duplicates: Option<&str>,
    use_prior_weights: Option<bool>,
    angles: Option<bool>,
    phase_ids: Option<Vec<(String, Vec<String>)>>,
    projection: Option<&str>,
    delays: Option<Vec<(String, String, f64)>>,
    exclude: Option<Vec<(String, String)>>,
    seed: Option<i64>,
    keep_scatter: Option<bool>,
    keep_pdf: Option<bool>,
    legacy_nonlinloc: Option<bool>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let grid = geometry(search_shape, search_origin, search_spacing)?;
    let mut c = LocateConfig::with_defaults(grid);
    let defaults = OctTreeParams::default();
    let scatter = match num_scatter {
        Some(n) => count("num_scatter", n)?,
        None => defaults.num_scatter,
    };
    c.search = match search.unwrap_or("octree") {
        "octree" => {
            let mut p = defaults;
            if let Some((nx, ny, nz, size, max, stop)) = octree {
                p.init_num_cells = [
                    count("octree", nx)?,
                    count("octree", ny)?,
                    count("octree", nz)?,
                ];
                p.min_node_size = size;
                p.max_num_nodes = count("octree", max)?;
                p.stop_on_min_node_size = stop;
            }
            p.num_scatter = scatter;
            Search::OctTree(p)
        }
        "grid" if octree.is_some() => return err("octree applies only to search=\"octree\""),
        "grid" => Search::Grid {
            num_scatter: scatter,
        },
        s => return err(format!("search {s:?} is not \"octree\" or \"grid\"")),
    };
    if let Some(m) = method {
        c.method = Method::parse(m).map_err(value_error)?;
    }
    c.gaussian = Gaussian {
        sigma_t: sigma_time.unwrap_or(c.gaussian.sigma_t),
        corr_len: correlation_length.unwrap_or(c.gaussian.corr_len),
    };
    if let Some(g2) = gau2 {
        // False disables LOCGAU2; None keeps the default
        c.gaussian2 = if g2.extract::<bool>().is_ok_and(|b| !b) {
            None
        } else {
            let (fraction, min, max): (f64, f64, f64) = g2
                .extract()
                .map_err(|_| PyValueError::new_err("gau2 must be (fraction, min, max) or False"))?;
            Some(Gaussian2 { fraction, min, max })
        };
    }
    if let Some(n) = min_phases {
        c.min_num_arrivals = count("min_phases", n)?;
    }
    if let Some(n) = max_phases {
        c.max_num_arrivals = count("max_phases", n)?;
    }
    if let Some(n) = min_s_phases {
        c.min_num_s_arrivals = count("min_s_phases", n)?;
    }
    if let Some(d) = max_station_distance {
        c.max_dist_sta_grid = d;
    }
    if let Some(d) = min_station_distance {
        c.min_dist_sta_grid = d;
    }
    if let Some(d) = duplicates {
        c.duplicates = match d {
            "reject" => DuplicatePolicy::RejectAll,
            "same_time" => DuplicatePolicy::RejectSameTime,
            "keep" => DuplicatePolicy::Keep,
            _ => {
                return err(format!(
                    "duplicates {d:?} is not \"reject\", \"same_time\" or \"keep\""
                ));
            }
        };
    }
    if let Some(v) = use_prior_weights {
        c.use_prior_weights = v;
    }
    if let Some(v) = angles {
        c.angles = v;
    }
    if let Some(ids) = phase_ids {
        let mut p = PhaseIds::new();
        for (ph, codes) in &ids {
            let codes: Vec<&str> = codes.iter().map(String::as_str).collect();
            p.add(ph, &codes);
        }
        c.phase_ids = p;
    }
    if let Some(t) = projection {
        c.projection = MapProjection::parse(t).map_err(value_error)?;
    }
    if let Some(d) = delays {
        c.delays = d
            .into_iter()
            .map(|(station, phase, delay)| StationDelay {
                station,
                phase,
                delay,
            })
            .collect();
    }
    if let Some(x) = exclude {
        c.exclude = x
            .into_iter()
            .map(|(station, phase)| Exclude { station, phase })
            .collect();
    }
    if let Some(s) = seed {
        c.seed = count("seed", s)? as u64;
    }
    c.keep_scatter = keep_scatter.unwrap_or(c.keep_scatter);
    c.keep_pdf = keep_pdf.unwrap_or(c.keep_pdf);
    c.legacy_nonlinloc = legacy_nonlinloc.unwrap_or(c.legacy_nonlinloc);
    c.validate().map_err(value_error)?;

    // Picks and events.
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
        stream: addresses.view_opt(&stream, "stream")?,
    };

    // Grids.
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
        return err(
            "grid_* inputs must describe the same number of grids ((k, 3) for coordinates)",
        );
    }
    let arrays: Vec<Grid3> = grid_times
        .iter()
        .enumerate()
        .map(|(i, a)| Grid3::extract(&format!("grid_times[{i}]"), a))
        .collect::<PyResult<_>>()?;
    let mut grids = Vec::with_capacity(k);
    for i in 0..k {
        let name = format!("grid_times[{i}]");
        let times = arrays[i].values(&name)?;
        let s = shape_of(&times);
        let geo = GridGeometry::new(
            s,
            [go[[i, 0]], go[[i, 1]], go[[i, 2]]],
            [gs[[i, 0]], gs[[i, 1]], gs[[i, 2]]],
        )
        .map_err(|e| PyValueError::new_err(format!("{name}: {e}")))?;
        let ang = match angles_in.get(i) {
            Some(Some(a)) => Some(AngleValues::Packed(view(a, &format!("grid_angles[{i}]"))?)),
            _ => None,
        };
        let g = TravelTimeGrid::new(
            Station {
                label: grid_station[i].clone(),
                x: gx[[i, 0]],
                y: gx[[i, 1]],
                z: gx[[i, 2]],
            },
            &grid_phase[i],
            parse_mode(&grid_mode[i])?,
            geo,
            times,
            ang,
        )
        .map_err(|e| PyValueError::new_err(format!("{name}: {e}")))?;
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
    let result = detach(py, || {
        aseis_nonlinloc::locate_events(&picks, &events, &grids, &c)
    })?
    .map_err(value_error)?;
    let out = py.detach(|| Locations::from_events(&result, legacy));
    let d = columns(py, out)?;
    addresses.attach(&d)?;
    Ok(d)
}

fn columns(py: Python<'_>, o: Locations) -> PyResult<Bound<'_, PyDict>> {
    let d = Columns::new(py);
    macro_rules! put {
        ($($name:literal => $v:expr),* $(,)?) => {
            $( d.put_array($name, $v)?; )*
        };
    }
    put!(
        "status" => Array1::from(o.status),
        "reason" => Array1::from(o.reason),
        "failure_index" => Array1::from(o.failure_index),
        "hypocenter" => o.hypocenter,
        "origin_time" => Array1::from(o.origin_time),
        "latitude" => Array1::from(o.latitude),
        "longitude" => Array1::from(o.longitude),
        "prob_max" => Array1::from(o.prob_max),
        "misfit" => Array1::from(o.misfit),
        "misfit_max" => Array1::from(o.misfit_max),
        "rms" => Array1::from(o.rms),
        "used_phase_count" => Array1::from(o.n_phases),
        "azimuthal_gap" => Array1::from(o.gap),
        "secondary_azimuthal_gap" => Array1::from(o.gap_secondary),
        "associated_phase_count" => Array1::from(o.associated_phase_count),
        "used_station_count" => Array1::from(o.used_station_count),
        "minimum_distance" => Array1::from(o.min_distance),
        "maximum_distance" => Array1::from(o.max_distance),
        "median_distance" => Array1::from(o.median_distance),
        "vp_vs" => Array1::from(o.vp_vs),
        "vp_vs_pairs" => Array1::from(o.vp_vs_pairs),
        "expectation" => o.expectation,
        "expectation_latlon" => o.expectation_latlon,
        "covariance" => o.covariance,
        "ellipsoid" => o.ellipsoid,
        "ellipse" => o.ellipse,
        "confidence_ellipsoid" => o.confidence_ellipsoid,
        "arrival_event" => Array1::from(o.arrival_event),
        "arrival_pick" => Array1::from(o.arrival_pick),
        "arrival_ignored" => Array1::from(o.arrival_ignored),
        "arrival_travel_time" => Array1::from(o.arrival_travel_time),
        "arrival_residual" => Array1::from(o.arrival_residual),
        "arrival_weight" => Array1::from(o.arrival_weight),
        "arrival_station_xyz" => o.arrival_station,
        "arrival_distance" => Array1::from(o.arrival_distance),
        "arrival_azimuth" => Array1::from(o.arrival_azimuth),
        "arrival_ray_azimuth" => Array1::from(o.arrival_ray_azimuth),
        "arrival_takeoff_angle" => Array1::from(o.arrival_ray_dip),
        "arrival_ray_quality" => Array1::from(o.arrival_ray_quality),
        "arrival_travel_time_error" => Array1::from(o.arrival_tt_error),
        "arrival_delay" => Array1::from(o.arrival_delay),
        "dropped_event" => Array1::from(o.dropped_event),
        "dropped_pick" => Array1::from(o.dropped_pick),
        "dropped_reason" => Array1::from(o.dropped_reason),
        "scatter_event" => Array1::from(o.scatter_event),
        "scatter" => o.scatter,
        "pdf_event" => Array1::from(o.pdf_event),
        "pdf" => o.pdf,
    );
    d.put_str("search_info", &o.search_info)?;
    Ok(d.into_dict())
}

// ---------------------------------------------------------------- files

fn header_dict<'py>(py: Python<'py>, h: &GridHeader) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let g = &h.geometry;
    d.set_item("shape", (g.shape[0], g.shape[1], g.shape[2]))?;
    d.set_item("origin", (g.origin[0], g.origin[1], g.origin[2]))?;
    d.set_item("spacing", (g.spacing[0], g.spacing[1], g.spacing[2]))?;
    d.set_item("grid_type", &h.grid_type)?;
    d.set_item("float_type", h.float_type.as_str())?;
    d.set_item(
        "source",
        h.source.as_ref().map(|s| (s.label.clone(), s.x, s.y, s.z)),
    )?;
    // ``TRANSFORM  NONE`` (written for grids without a projection) and a
    // missing line both mean no projection
    let proj = match &h.transform {
        Some(t) => Some(
            MapProjection::from_transform(t)
                .map_err(value_error)?
                .trans_args(),
        ),
        None => None,
    }
    .filter(|p| p != "NONE");
    d.set_item("projection", proj)?;
    Ok(d)
}

/// Owner of a memory map behind the arrays of ``map_grid`` (their
/// ``base``).
#[pyclass(frozen, module = "aseis._aseis.nonlinloc")]
struct MappedBuffer {
    map: MappedFile,
}

fn mapped<'py, T: MappedValue + Element>(
    owner: Bound<'py, MappedBuffer>,
    shape: [usize; 3],
) -> PyResult<Bound<'py, PyAny>> {
    let py = owner.py();
    let n = shape.iter().product();
    let a = {
        let vals = owner.get().map.values::<T>(n).map_err(value_error)?;
        let v = ArrayView::from_shape(shape, vals)
            .map_err(|e| PyValueError::new_err(format!("shape {shape:?}: {e}")))?;
        // SAFETY: the map lives as long as `owner`, the array's base, and
        // is never remapped; the array is made read-only below because the
        // pages are.
        unsafe { numpy::PyArray3::<T>::borrow_from_array(&v, owner.clone().into_any()) }
    };
    a.call_method("setflags", (), Some(&[("write", false)].into_py_dict(py)?))?;
    Ok(a.into_any())
}

/// Read-only array of shape ``shape`` memory-mapped from the start of the
/// file ``path``: little-endian ``FLOAT`` (float32) or ``DOUBLE``
/// (float64) values. The file is closed once mapped, so on Linux and macOS
/// maps hold no file descriptors (on Windows each holds a file handle, of
/// which there is no small limit); the map is released with the last
/// array using it.
#[pyfunction]
fn map_grid<'py>(
    py: Python<'py>,
    path: std::path::PathBuf,
    shape: Vec<i64>,
    float_type: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let s = arr3("shape", shape)?;
    let shape = [
        count("shape", s[0])?,
        count("shape", s[1])?,
        count("shape", s[2])?,
    ];
    check_alloc(shape, "mapped").map_err(value_error)?;
    let ft = match float_type {
        "FLOAT" => FloatType::Float,
        "DOUBLE" => FloatType::Double,
        _ => return err(format!("float_type {float_type:?} is not FLOAT or DOUBLE")),
    };
    let map = py.detach(|| MappedFile::open(&path)).map_err(|e| match e {
        NllError::Io(io) => PyErr::from(io),
        e => value_error(e),
    })?;
    let owner = Bound::new(py, MappedBuffer { map })?;
    match ft {
        FloatType::Float => mapped::<f32>(owner, shape),
        FloatType::Double => mapped::<f64>(owner, shape),
    }
}

/// Put written temporary files in place as a group: ``files`` holds
/// ``(path, temporary)`` pairs; the old files are moved aside, the
/// temporaries renamed over the paths and the old files deleted, and on a
/// failure the old files are put back and the temporaries removed
/// (``aseis_nonlinloc::io::replace_files``). Renames and deletes are
/// Rust's: on Windows, where ``os.replace`` cannot replace a file that is
/// open or memory-mapped, they fall back to POSIX semantics (NTFS,
/// Windows 10 1607 or later); maps of the old files stay valid, as on
/// Linux and macOS.
#[pyfunction]
fn replace_files(
    py: Python<'_>,
    files: Vec<(std::path::PathBuf, std::path::PathBuf)>,
) -> PyResult<()> {
    Ok(py.detach(|| aseis_nonlinloc::io::replace_files(&files))?)
}

/// Parse a grid header (``.hdr`` text) into a dict: ``shape``, ``origin``,
/// ``spacing`` (km), ``grid_type``, ``float_type`` (``FLOAT`` or
/// ``DOUBLE``), ``source`` (label, x, y, z) or None, ``projection`` (TRANS
/// arguments) or None (also for ``TRANSFORM  NONE``).
#[pyfunction]
fn parse_grid_header<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let h = GridHeader::parse(text).map_err(value_error)?;
    header_dict(py, &h)
}

/// Grid header text (the inverse of ``parse_grid_header``).
#[pyfunction]
#[pyo3(signature = (shape, origin, spacing, grid_type, *, float_type=None, source=None, projection=None))]
fn format_grid_header(
    shape: Vec<i64>,
    origin: Vec<f64>,
    spacing: Vec<f64>,
    grid_type: &str,
    float_type: Option<&str>,
    source: Option<(String, f64, f64, f64)>,
    projection: Option<&str>,
) -> PyResult<String> {
    let geometry = geometry(shape, origin, spacing)?;
    let float_type = match float_type.unwrap_or("FLOAT") {
        "FLOAT" => FloatType::Float,
        "DOUBLE" => FloatType::Double,
        f => return err(format!("float_type {f:?} is not FLOAT or DOUBLE")),
    };
    if !aseis_nonlinloc::io::GRID_TYPES.contains(&grid_type) {
        return err(format!("unknown grid type {grid_type:?}"));
    }
    if GridHeader::needs_source(grid_type) != source.is_some() {
        return err(format!(
            "grid type {grid_type} {} a source",
            if source.is_some() {
                "takes no"
            } else {
                "needs"
            }
        ));
    }
    let transform = match projection {
        Some(t) => Some(
            MapProjection::parse(t)
                .map_err(value_error)?
                .transform_string(),
        ),
        None => None,
    };
    let h = GridHeader {
        geometry,
        grid_type: grid_type.to_string(),
        float_type,
        source: source.map(|(label, x, y, z)| Station { label, x, y, z }),
        transform,
    };
    Ok(h.format())
}

/// Parse a NonLinLoc scatter file's bytes: ``(prob_max, samples)`` with
/// samples ``(n, 4)``: x, y, z (km), pdf value.
#[pyfunction]
fn parse_scatter<'py>(
    py: Python<'py>,
    data: &[u8],
) -> PyResult<(f64, Bound<'py, numpy::PyArray2<f64>>)> {
    let (p, s) = py
        .detach(|| aseis_nonlinloc::io::parse_scatter(data))
        .map_err(value_error)?;
    Ok((p, s.into_pyarray(py)))
}

/// Scatter file bytes of ``samples`` ``(n, 4)`` (the inverse of
/// ``parse_scatter``; float32 on disk).
#[pyfunction]
fn format_scatter<'py>(
    py: Python<'py>,
    prob_max: f64,
    samples: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyBytes>> {
    let s = view(&samples, "samples")?;
    let b = py
        .detach(|| aseis_nonlinloc::io::format_scatter(prob_max, s))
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
        let mut p = PhaseIds::new();
        for (ph, codes) in &ids {
            let codes: Vec<&str> = codes.iter().map(String::as_str).collect();
            p.add(ph, &codes);
        }
        o.phase_ids = p;
    }
    o
}

fn arrival_columns<'py>(
    py: Python<'py>,
    d: &Bound<'py, PyDict>,
    a: &[&aseis_nonlinloc::Arrival],
) -> PyResult<()> {
    macro_rules! text {
        ($($name:literal => $f:ident),*) => {
            $( d.set_item($name, a.iter().map(|x| x.$f.clone()).collect::<Vec<_>>())?; )*
        };
    }
    macro_rules! num {
        ($($name:literal => $f:ident),*) => {
            $( d.set_item($name, a.iter().map(|x| x.$f).collect::<Vec<_>>().into_pyarray(py))?; )*
        };
    }
    text!("station" => station, "instrument" => instrument, "component" => component,
          "onset" => onset, "phase" => phase, "first_motion" => first_motion,
          "error_type" => error_type);
    d.set_item(
        "time",
        a.iter()
            .map(|x| x.epoch())
            .collect::<Vec<_>>()
            .into_pyarray(py),
    )?;
    num!("error" => error, "coda_duration" => coda_duration, "amplitude" => amplitude,
         "period" => period, "weight" => prior_weight);
    Ok(())
}

/// Parse NLLOC_OBS text into pick columns (``station``, ``instrument``,
/// ``component``, ``onset``, ``phase``, ``first_motion``, ``time`` (s
/// since 1970), ``error_type``, ``error`` (s), ``coda_duration``,
/// ``amplitude``, ``period``, ``weight``), ``offsets`` (int64, per event)
/// and ``public_id`` (per event, None if absent). ``qual2err`` and
/// ``phase_ids`` as for ``LOCQUAL2ERR`` and ``LOCPHASEID``.
#[pyfunction]
#[pyo3(signature = (text, *, qual2err=None, phase_ids=None))]
fn parse_obs<'py>(
    py: Python<'py>,
    text: &str,
    qual2err: Option<Vec<f64>>,
    phase_ids: Option<Vec<(String, Vec<String>)>>,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = obs_options(qual2err, phase_ids);
    let obs = py
        .detach(|| aseis_nonlinloc::parse_nlloc_obs(text, &opts))
        .map_err(value_error)?;
    let d = PyDict::new(py);
    let all: Vec<&aseis_nonlinloc::Arrival> = obs.arrivals.iter().collect();
    arrival_columns(py, &d, &all)?;
    d.set_item("offsets", obs.offsets().into_pyarray(py))?;
    d.set_item("public_id", obs.public_ids.clone())?;
    Ok(d)
}

/// Pick columns of NLLOC_OBS text as ``locate_arrays`` reads them:
/// ``station``, ``phase``, ``instrument`` (lists of str), ``time`` (s since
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
    let (obs, p) = py
        .detach(|| {
            aseis_nonlinloc::parse_nlloc_obs(text, &opts).map(|obs| {
                let p = obs.picks();
                (obs, p)
            })
        })
        .map_err(value_error)?;
    let d = PyDict::new(py);
    d.set_item("station", p.station)?;
    d.set_item("phase", p.phase)?;
    d.set_item("instrument", p.instrument)?;
    d.set_item("time", p.time.into_pyarray(py))?;
    d.set_item("error", p.error.into_pyarray(py))?;
    d.set_item("weight", p.weight.into_pyarray(py))?;
    d.set_item("offsets", obs.offsets().into_pyarray(py))?;
    Ok(d)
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
    station: Vec<String>,
    phase: Vec<String>,
    time: PyReadonlyArray1<'_, f64>,
    error: PyReadonlyArray1<'_, f64>,
    offsets: PyReadonlyArray1<'_, i64>,
    instrument: Option<Vec<String>>,
    component: Option<Vec<String>>,
    onset: Option<Vec<String>>,
    first_motion: Option<Vec<String>>,
    error_type: Option<Vec<String>>,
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
    let texts = [
        ("instrument", &instrument),
        ("component", &component),
        ("onset", &onset),
        ("first_motion", &first_motion),
        ("error_type", &error_type),
    ];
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
    let n = crate::common::same_len(&lens, MAX_ARRIVALS)?;
    let n_events = crate::common::offsets(offsets, n, MAX_EVENTS)?;
    let public_ids = public_id.unwrap_or_else(|| vec![None; n_events]);
    if public_ids.len() != n_events {
        return Err(PyValueError::new_err(format!(
            "public_id has {} elements for {n_events} events",
            public_ids.len()
        )));
    }
    // the arrivals are built and formatted without the GIL
    py.detach(|| {
        let text = |v: &Option<Vec<String>>, i: usize, null: &str| {
            v.as_ref()
                .map_or_else(|| null.to_string(), |v| v[i].clone())
        };
        let number = |k: usize, i: usize, null: f64| num[k].1.as_ref().map_or(null, |v| v[i]);
        let arrivals = (0..n)
            .map(|i| {
                let day = (time[i] / 86400.0).floor();
                aseis_nonlinloc::Arrival {
                    station: station[i].clone(),
                    instrument: text(&instrument, i, "?"),
                    component: text(&component, i, "?"),
                    onset: text(&onset, i, "?"),
                    phase: phase[i].clone(),
                    first_motion: text(&first_motion, i, "?"),
                    day: day as i64,
                    second: time[i] - day * 86400.0,
                    error_type: text(&error_type, i, "GAU"),
                    error: error[i],
                    coda_duration: number(0, i, -1.0),
                    amplitude: number(1, i, -1.0),
                    period: number(2, i, -1.0),
                    prior_weight: number(3, i, 1.0),
                }
            })
            .collect();
        let obs = aseis_nonlinloc::Observations {
            arrivals,
            event_offsets: offsets.iter().map(|&o| o as usize).collect(),
            public_ids,
        };
        aseis_nonlinloc::obs::format_nlloc_obs(&obs)
    })
    .map_err(value_error)
}

/// Parse hyp text (one or more ``NLLOC ... END_NLLOC`` blocks). Returns
/// one dict per event: ``file_root``, ``status``, ``status_comment``,
/// ``text`` (tag -> text of ``PUBLIC_ID``, ``SIGNATURE``, ``COMMENT``,
/// ``GRID``, ``SEARCH``, ``TRANSFORM``...), ``values`` ("TAG.key" -> number,
/// e.g. ``"HYPOCENTER.x"``, ``"QUALITY.RMS"``), ``origin_time`` (s since
/// 1970, NaN if absent) and ``phases`` (pick columns as ``parse_obs`` plus
/// ``travel_time``, ``residual``, ``weight`` (posterior), ``station_x``,
/// ``station_y``, ``station_z``, ``distance``, ``azimuth``,
/// ``ray_azimuth``, ``takeoff_angle``, ``ray_quality``, ``delay``,
/// ``travel_time_error``).
#[pyfunction]
fn parse_hyp<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyList>> {
    let events = py.detach(|| rs_parse_hyp(text)).map_err(value_error)?;
    let out = PyList::empty(py);
    for e in events {
        let d = PyDict::new(py);
        d.set_item("file_root", &e.file_root)?;
        d.set_item("status", &e.status)?;
        d.set_item("status_comment", &e.status_comment)?;
        let t = PyDict::new(py);
        for (k, v) in &e.text {
            t.set_item(k, v)?;
        }
        d.set_item("text", t)?;
        let v = PyDict::new(py);
        for (k, x) in &e.values {
            if !v.contains(k)? {
                v.set_item(k, x)?;
            }
        }
        d.set_item("values", v)?;
        d.set_item("origin_time", e.origin_time)?;
        let p = PyDict::new(py);
        let arr: Vec<&aseis_nonlinloc::Arrival> = e.phases.iter().map(|x| &x.0).collect();
        arrival_columns(py, &p, &arr)?;
        p.set_item("prior_weight", p.get_item("weight")?)?;
        for (j, name) in PHASE_VALUES.iter().enumerate() {
            let col: Vec<f64> = e.phases.iter().map(|x| x.1[j]).collect();
            let key = match *name {
                "ray_dip" => "takeoff_angle",
                "tt_error" => "travel_time_error",
                n => n,
            };
            if key == "ray_quality" {
                if col
                    .iter()
                    .any(|q| q.fract() != 0.0 || !(0.0..=10.0).contains(q))
                {
                    return err("hyp phase ray quality must be an integer from 0 to 10");
                }
                let q: Vec<i64> = col.iter().map(|&q| q as i64).collect();
                p.set_item(key, q.into_pyarray(py))?;
            } else {
                p.set_item(key, col.into_pyarray(py))?;
            }
        }
        d.set_item("phases", p)?;
        out.append(d)?;
    }
    Ok(out)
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

/// Parse control-file text: a list of ``(keyword, fields)`` in file order
/// (comments dropped). Known statements have named fields (see
/// ``CONTROL_FIELDS``); others a single ``text`` field.
#[pyfunction]
fn parse_control<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyList>> {
    let c = Control::parse(text).map_err(value_error)?;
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
        let schema = aseis_nonlinloc::control::SCHEMAS
            .iter()
            .find(|(k, _)| *k == kw);
        let names: Vec<String> = match schema {
            Some((_, f)) => f.iter().map(|(n, _)| n.to_string()).collect(),
            None => vec!["text".into()],
        };
        for k in fields.keys() {
            let k: String = k.extract()?;
            if !names.contains(&k) {
                return err(format!("{kw}: unknown field {k:?}"));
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
                return err(format!("{kw}.{n}: unsupported value"));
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

/// Inputs derived from a control file: ``layers`` ``(n, 7)``,
/// ``model_grid`` (shape, origin, spacing, grid type) or None, ``mode``
/// and ``angles`` (GTMODE) or None, ``stations`` (labels, ``(n, 3)`` km),
/// ``projection`` (TRANS arguments), ``qual2err``, ``phase_ids`` and
/// ``locate`` (keyword arguments of ``locate``, or None without the LOC
/// statements it needs).
#[pyfunction]
fn control_inputs<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let c = Control::parse(text).map_err(value_error)?;
    let d = PyDict::new(py);
    let layers = c.layers().map_err(value_error)?;
    let rows: Vec<[f64; 7]> = layers
        .iter()
        .map(|l| {
            [
                l.depth,
                l.vp,
                l.vp_grad,
                l.vs,
                l.vs_grad,
                l.density,
                l.density_grad,
            ]
        })
        .collect();
    let n = rows.len();
    d.set_item(
        "layers",
        Array2::from_shape_vec((n, 7), rows.into_iter().flatten().collect())
            .expect("7 per row")
            .into_pyarray(py),
    )?;
    match c.model_grid() {
        Ok((g, t)) => d.set_item(
            "model_grid",
            (g.shape.to_vec(), g.origin.to_vec(), g.spacing.to_vec(), t),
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
    let xyz: Vec<f64> = st.iter().flat_map(|s| [s.x, s.y, s.z]).collect();
    d.set_item(
        "station_xyz",
        Array2::from_shape_vec((st.len(), 3), xyz)
            .expect("3 per row")
            .into_pyarray(py),
    )?;
    d.set_item(
        "projection",
        c.projection().map_err(value_error)?.trans_args(),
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

fn config_kwargs<'py>(py: Python<'py>, c: &LocateConfig) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let g = &c.grid;
    d.set_item("search_shape", g.shape.to_vec())?;
    d.set_item("search_origin", g.origin.to_vec())?;
    d.set_item("search_spacing", g.spacing.to_vec())?;
    match c.search {
        Search::OctTree(p) => {
            d.set_item("search", "octree")?;
            let [a, b, e] = p.init_num_cells;
            d.set_item(
                "octree",
                (
                    a,
                    b,
                    e,
                    p.min_node_size,
                    p.max_num_nodes,
                    p.stop_on_min_node_size,
                ),
            )?;
            d.set_item("num_scatter", p.num_scatter)?;
        }
        Search::Grid { num_scatter } => {
            d.set_item("search", "grid")?;
            d.set_item("num_scatter", num_scatter)?;
        }
    }
    d.set_item("method", c.method.as_str())?;
    d.set_item("sigma_time", c.gaussian.sigma_t)?;
    d.set_item("correlation_length", c.gaussian.corr_len)?;
    match c.gaussian2 {
        Some(g) => d.set_item("gau2", (g.fraction, g.min, g.max))?,
        None => d.set_item("gau2", false)?,
    }
    d.set_item("min_phases", c.min_num_arrivals)?;
    d.set_item("max_phases", c.max_num_arrivals)?;
    d.set_item("min_s_phases", c.min_num_s_arrivals)?;
    d.set_item("max_station_distance", c.max_dist_sta_grid)?;
    d.set_item("min_station_distance", c.min_dist_sta_grid)?;
    d.set_item(
        "duplicates",
        match c.duplicates {
            DuplicatePolicy::RejectAll => "reject",
            DuplicatePolicy::RejectSameTime => "same_time",
            DuplicatePolicy::Keep => "keep",
        },
    )?;
    d.set_item("use_prior_weights", c.use_prior_weights)?;
    d.set_item("angles", c.angles)?;
    d.set_item("phase_ids", c.phase_ids.entries().to_vec())?;
    d.set_item("projection", c.projection.trans_args())?;
    d.set_item(
        "delays",
        c.delays
            .iter()
            .map(|x| (x.station.clone(), x.phase.clone(), x.delay))
            .collect::<Vec<_>>(),
    )?;
    d.set_item(
        "exclude",
        c.exclude
            .iter()
            .map(|x| (x.station.clone(), x.phase.clone()))
            .collect::<Vec<_>>(),
    )?;
    d.set_item("seed", c.seed as i64)?;
    d.set_item("keep_scatter", c.keep_scatter)?;
    d.set_item("keep_pdf", c.keep_pdf)?;
    d.set_item("legacy_nonlinloc", c.legacy_nonlinloc)?;
    Ok(d)
}

// ---------------------------------------------------------------- projections

/// Rectangular coordinates (km) of ``lat``, ``lon`` (deg) in the
/// projection given by ``TRANS`` arguments (``SIMPLE``, ``SDC``,
/// ``AZIMUTHAL_EQUIDIST``, ``NONE``).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn project<'py>(
    py: Python<'py>,
    projection: &str,
    latitude: PyReadonlyArray1<'py, f64>,
    longitude: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let p = MapProjection::parse(projection).map_err(value_error)?;
    let (la, lo) = (view(&latitude, "latitude")?, view(&longitude, "longitude")?);
    rows_checked(&[("latitude", &la), ("longitude", &lo)], MAX_ROWS)?;
    let xy: Vec<(f64, f64)> = detach(py, || {
        (0..la.len())
            .into_par_iter()
            .map(|i| p.to_xy(la[i], lo[i]))
            .collect()
    })?;
    let (x, y): (Vec<f64>, Vec<f64>) = xy.into_iter().unzip();
    Ok((x.into_pyarray(py), y.into_pyarray(py)))
}

/// Latitude and longitude (deg) of rectangular ``x``, ``y`` (km); the
/// inverse of ``project``.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn unproject<'py>(
    py: Python<'py>,
    projection: &str,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let p = MapProjection::parse(projection).map_err(value_error)?;
    let (x, y) = (view(&x, "x")?, view(&y, "y")?);
    rows_checked(&[("x", &x), ("y", &y)], MAX_ROWS)?;
    let ll: Vec<(f64, f64)> = detach(py, || {
        (0..x.len())
            .into_par_iter()
            .map(|i| p.to_latlon(x[i], y[i]))
            .collect()
    })?;
    let (la, lo): (Vec<f64>, Vec<f64>) = ll.into_iter().unzip();
    Ok((la.into_pyarray(py), lo.into_pyarray(py)))
}

/// Description of a projection given by ``TRANS`` arguments or a
/// ``TRANSFORM`` line: ``name``, ``origin`` (lat, lon), ``rotation`` (deg
/// clockwise), ``ellipsoid`` (or None), ``trans`` (normalized TRANS
/// arguments) and ``transform`` (the header line).
#[pyfunction]
fn projection_info<'py>(py: Python<'py>, projection: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = if projection.trim_start().starts_with("TRANSFORM") {
        MapProjection::from_transform(projection)
    } else {
        MapProjection::parse(projection)
    }
    .map_err(value_error)?;
    let d = PyDict::new(py);
    d.set_item("name", p.name())?;
    d.set_item("origin", p.origin())?;
    d.set_item("rotation", p.rotation())?;
    d.set_item("ellipsoid", p.ellipsoid())?;
    d.set_item("trans", p.trans_args())?;
    d.set_item("transform", p.transform_string())?;
    Ok(d)
}

/// Address of the first element of a borrowed float64, float32 or int64
/// array of 1-3 dimensions, for tests that check inputs are not copied.
#[pyfunction]
fn _data_address(array: &Bound<'_, PyAny>) -> PyResult<usize> {
    macro_rules! try_dims {
        ($t:ty) => {
            if let Ok(a) = array.extract::<PyReadonlyArray1<'_, $t>>() {
                return Ok(view(&a, "array")?.as_ptr() as usize);
            }
            if let Ok(a) = array.extract::<PyReadonlyArray2<'_, $t>>() {
                return Ok(view(&a, "array")?.as_ptr() as usize);
            }
            if let Ok(a) = array.extract::<PyReadonlyArray3<'_, $t>>() {
                return Ok(view(&a, "array")?.as_ptr() as usize);
            }
        };
    }
    try_dims!(f64);
    try_dims!(f32);
    try_dims!(i64);
    err("expected a 1-3 dimensional float64, float32 or int64 array")
}

fn defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let g = GridGeometry::new([2, 2, 2], [0.0; 3], [1.0; 3]).expect("valid");
    let d = config_kwargs(py, &LocateConfig::with_defaults(g))?;
    for k in ["search_shape", "search_origin", "search_spacing"] {
        d.del_item(k)?;
    }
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
    let limits = PyDict::new(py);
    limits.set_item("max_grid_nodes", MAX_GRID_NODES)?;
    limits.set_item("max_search_nodes", MAX_SEARCH_NODES)?;
    limits.set_item("max_octree_nodes", MAX_OCTREE_NODES)?;
    limits.set_item("max_scatter", MAX_SCATTER)?;
    limits.set_item("max_phases", MAX_ARRIVALS)?;
    limits.set_item("max_events", MAX_EVENTS)?;
    d.set_item("limits", limits)?;
    Ok(d)
}

fn control_fields(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    for (kw, fields) in aseis_nonlinloc::control::SCHEMAS {
        d.set_item(*kw, fields.iter().map(|(n, _)| *n).collect::<Vec<_>>())?;
    }
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vel2grid, m)?)?;
    m.add_function(wrap_pyfunction!(grid2time, m)?)?;
    m.add_function(wrap_pyfunction!(interpolate, m)?)?;
    m.add_function(wrap_pyfunction!(travel_times, m)?)?;
    m.add_function(wrap_pyfunction!(unpack_angles, m)?)?;
    m.add_function(wrap_pyfunction!(pack_angles, m)?)?;
    m.add_function(wrap_pyfunction!(locate, m)?)?;
    m.add_function(wrap_pyfunction!(parse_grid_header, m)?)?;
    m.add_function(wrap_pyfunction!(map_grid, m)?)?;
    m.add_function(wrap_pyfunction!(replace_files, m)?)?;
    m.add_class::<MappedBuffer>()?;
    m.add_function(wrap_pyfunction!(format_grid_header, m)?)?;
    m.add_function(wrap_pyfunction!(parse_scatter, m)?)?;
    m.add_function(wrap_pyfunction!(format_scatter, m)?)?;
    m.add_function(wrap_pyfunction!(parse_obs, m)?)?;
    m.add_function(wrap_pyfunction!(obs_inputs, m)?)?;
    m.add_function(wrap_pyfunction!(format_obs, m)?)?;
    m.add_function(wrap_pyfunction!(parse_hyp, m)?)?;
    m.add_function(wrap_pyfunction!(parse_control, m)?)?;
    m.add_function(wrap_pyfunction!(format_control, m)?)?;
    m.add_function(wrap_pyfunction!(control_inputs, m)?)?;
    m.add_function(wrap_pyfunction!(project, m)?)?;
    m.add_function(wrap_pyfunction!(unproject, m)?)?;
    m.add_function(wrap_pyfunction!(projection_info, m)?)?;
    m.add_function(wrap_pyfunction!(_data_address, m)?)?;
    m.add("DEFAULTS", defaults(m.py())?)?;
    m.add("CONTROL_FIELDS", control_fields(m.py())?)?;
    m.add("GRID_TYPES", aseis_nonlinloc::io::GRID_TYPES.to_vec())?;
    let py = m.py();
    let names = |pairs: Vec<(i64, &'static str)>| -> PyResult<Bound<'_, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in pairs {
            d.set_item(k, v)?;
        }
        Ok(d)
    };
    use aseis_nonlinloc::{DropReason, IgnoreReason, Reason, Status};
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
