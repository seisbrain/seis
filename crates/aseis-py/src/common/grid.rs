//! Grid functions of ``aseis._aseis.common`` (``aseis_core::grid``):
//! interpolation and travel times on borrowed float32 or float64 grids,
//! NonLinLoc grid headers and files, memory maps and packed take-off
//! angles. Coordinates are metres (converted to the crates' km here, with
//! [`super::units`]): x east, y north, z depth positive down.

use std::path::PathBuf;

use aseis_core::grid::angles::{self, AngleValues};
use aseis_core::grid::interp::{interp_value, interp3, locate_cell};
use aseis_core::grid::{
    FloatType, GRID_TYPES, GridError, GridGeometry, GridHeader, GridValues, MAX_GRID_NODES,
    MappedFile, MappedValue, Source, check_alloc,
};
use numpy::ndarray::{ArrayView, ArrayView1};
use numpy::{Element, IntoPyArray, PyArray3, PyReadonlyArray1, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyDict};
use rayon::prelude::*;

use super::proj::PyProjection;
use super::units::{km, m};
use super::{Addresses, Columns, MAX_ROWS, array_arg, count, detach, rows_checked, value_error};

fn err<T>(msg: impl std::fmt::Display) -> PyResult<T> {
    Err(value_error(msg))
}

/// `v` as three values; ``ValueError`` naming `name` otherwise.
pub(crate) fn arr3<T: Copy>(name: &str, v: Vec<T>) -> PyResult<[T; 3]> {
    <[T; 3]>::try_from(v).or_else(|_| err(format!("{name} needs 3 values")))
}

/// A grid shape of three non-negative counts.
pub(crate) fn shape3(shape: Vec<i64>) -> PyResult<[usize; 3]> {
    let s = arr3("shape", shape)?;
    Ok([
        count("shape", s[0])?,
        count("shape", s[1])?,
        count("shape", s[2])?,
    ])
}

/// The checked geometry (km) of a grid of `shape` with node ``(0, 0, 0)``
/// at `origin` and node `spacing` (m).
pub(crate) fn geometry(
    shape: [usize; 3],
    origin: Vec<f64>,
    spacing: Vec<f64>,
) -> PyResult<GridGeometry> {
    let (origin, spacing) = (arr3("origin", origin)?, arr3("spacing", spacing)?);
    GridGeometry::new(shape, origin.map(km), spacing.map(km)).map_err(value_error)
}

fn float_type(name: Option<&str>, default: FloatType) -> PyResult<FloatType> {
    match name {
        None => Ok(default),
        Some(f) => FloatType::parse(f).map_or_else(
            || err(format!("float_type {f:?} is not FLOAT or DOUBLE")),
            Ok,
        ),
    }
}

/// A float32 or float64 three-dimensional array borrowed from numpy.
pub(crate) enum Grid3<'py> {
    F32(PyReadonlyArray3<'py, f32>),
    F64(PyReadonlyArray3<'py, f64>),
}

impl<'py> Grid3<'py> {
    /// `obj` if it is a float64 or float32 three-dimensional array (tried
    /// in that order), else `None`.
    pub(crate) fn from_any(obj: &Bound<'py, PyAny>) -> Option<Self> {
        if let Ok(a) = obj.extract::<PyReadonlyArray3<'py, f64>>() {
            return Some(Self::F64(a));
        }
        obj.extract::<PyReadonlyArray3<'py, f32>>()
            .ok()
            .map(Self::F32)
    }

    /// [`Grid3::from_any`], with ``ValueError`` naming `name` otherwise.
    pub(crate) fn extract(name: &str, obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        Self::from_any(obj).ok_or_else(|| {
            value_error(format!(
                "{name} must be a 3-dimensional float32 or float64 array"
            ))
        })
    }

    /// The checked borrowed values, their address recorded under `name`.
    pub(crate) fn values(&self, name: &str, addresses: &mut Addresses) -> PyResult<GridValues<'_>> {
        Ok(match self {
            Self::F32(a) => GridValues::F32(addresses.view(a, name)?),
            Self::F64(a) => GridValues::F64(addresses.view(a, name)?),
        })
    }
}

/// The points ``x``, ``y`` and ``z`` (1-D float64, borrowed) of an
/// element-wise function.
fn points<'py>(
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
) -> PyResult<[PyReadonlyArray1<'py, f64>; 3]> {
    Ok([array_arg(x, "x")?, array_arg(y, "y")?, array_arg(z, "z")?])
}

fn views<'a>(
    p: &'a [PyReadonlyArray1<'_, f64>; 3],
    addresses: &mut Addresses,
) -> PyResult<[ArrayView1<'a, f64>; 3]> {
    let v = [
        addresses.view(&p[0], "x")?,
        addresses.view(&p[1], "y")?,
        addresses.view(&p[2], "z")?,
    ];
    rows_checked(&[("x", &v[0]), ("y", &v[1]), ("z", &v[2])], MAX_ROWS)?;
    Ok(v)
}

/// Trilinear interpolation of a float32 or float64 grid ``data`` (shape
/// ``(nx, ny, nz)``, any strides, borrowed) with node ``(0, 0, 0)`` at
/// ``origin`` and node ``spacing`` (m) at the points ``(x, y, z)`` (m, 1-D
/// float64 arrays of one length; broadcast ones are read in place). NaN
/// outside the grid or next to NaN nodes (NonLinLoc's rules: a point on
/// the last node plane, within roundoff, is inside). With
/// ``_debug_input_addresses`` returns ``(values, addresses)``.
#[pyfunction]
#[pyo3(signature = (data, origin, spacing, x, y, z, *, _debug_input_addresses=false))]
#[allow(clippy::too_many_arguments)]
fn grid_interpolate<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    origin: Vec<f64>,
    spacing: Vec<f64>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let mut addresses = Addresses::new(_debug_input_addresses);
    let data = Grid3::extract("data", data)?;
    let v = data.values("data", &mut addresses)?;
    let g = geometry(v.shape(), origin, spacing)?;
    let p = points(x, y, z)?;
    let [x, y, z] = views(&p, &mut addresses)?;
    let out: Vec<f64> = detach(py, || {
        (0..x.len())
            .into_par_iter()
            .map(|i| interp_value(&g, |n| v.get(n), [km(x[i]), km(y[i]), km(z[i])]))
            .collect()
    })?;
    let out = out.into_pyarray(py).into_any();
    if _debug_input_addresses {
        let d = PyDict::new(py);
        addresses.attach(&d)?;
        return Ok((out, d.get_item("_input_addresses")?)
            .into_pyobject(py)?
            .into_any());
    }
    Ok(out)
}

/// Travel times (s) from a float32 or float64 time grid ``times`` (shape
/// ``(nx, ny, nz)``; ``nx == 1`` for ``mode="2D"``, whose y axis is the
/// epicentral distance from the source and whose x origin is ignored) with
/// source ``source`` (x, y, z m) to the points ``(x, y, z)`` (m), as NLLoc reads
/// them: NaN outside the grid or where a neighbouring node has no time
/// (negative or NaN). With a packed ``angles`` grid (float32 NonLinLoc
/// words, same shape) also returns the take-off ``ray_azimuth``,
/// ``takeoff_angle`` (deg; NaN where there are none) and ``ray_quality``
/// (0-10). Returns a dict of columns.
#[pyfunction]
#[pyo3(signature = (
    times, origin, spacing, source, x, y, z, *, mode, angles=None, _debug_input_addresses=false
))]
#[allow(clippy::too_many_arguments)]
fn grid_travel_times<'py>(
    py: Python<'py>,
    times: &Bound<'py, PyAny>,
    origin: Vec<f64>,
    spacing: Vec<f64>,
    source: Vec<f64>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    mode: &str,
    angles: Option<&Bound<'py, PyAny>>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mut addresses = Addresses::new(_debug_input_addresses);
    let times = Grid3::extract("times", times)?;
    let tv = times.values("times", &mut addresses)?;
    let g = geometry(tv.shape(), origin, spacing)?;
    let two_d = match mode {
        "2D" => true,
        "3D" => false,
        _ => return err(format!("mode {mode:?} is not \"2D\" or \"3D\"")),
    };
    if two_d && g.shape[0] != 1 {
        return err("a 2D time grid must have nx = 1");
    }
    let src = arr3("source", source)?;
    if !src.iter().all(|v| v.is_finite()) {
        return err("source coordinates must be finite");
    }
    let src = Source {
        label: String::new(),
        x: km(src[0]),
        y: km(src[1]),
        z: km(src[2]),
    };
    let packed = angles
        .map(|a| array_arg::<f32, numpy::Ix3>(a, "angles"))
        .transpose()?;
    let av = match &packed {
        Some(a) => {
            let v = addresses.view(a, "angles")?;
            let s = tv.shape();
            if v.dim() != (s[0], s[1], s[2]) {
                return err("the angle grid must have the shape of the time grid");
            }
            Some(AngleValues::Packed(v))
        }
        None => None,
    };
    let p = points(x, y, z)?;
    let [x, y, z] = views(&p, &mut addresses)?;
    let point = |i: usize| -> [f64; 3] {
        let (xi, yi, zi) = (km(x[i]), km(y[i]), km(z[i]));
        if two_d {
            [g.origin[0], src.distance(xi, yi), zi]
        } else {
            [xi, yi, zi]
        }
    };
    let n = x.len();
    let time = |q: [f64; 3]| {
        interp3(&g, |k| tv.get(k), q)
            .filter(|&v| v >= 0.0)
            .unwrap_or(f64::NAN)
    };
    let d = Columns::new(py);
    if let Some(av) = &av {
        type Rows = (Vec<f64>, (Vec<f64>, (Vec<f64>, Vec<i64>)));
        let (t, (azimuth, (dip, quality))): Rows = detach(py, || {
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let q = point(i);
                    let mut a = angles::interp_angles(&g, av, q, two_d)
                        .unwrap_or(angles::NULL_ANGLES)
                        .or_nan();
                    if two_d && a.azimuth.is_finite() {
                        // the 2D grid stores a toward/away flag (as NLLoc)
                        let toward = src.azimuth_from(km(x[i]), km(y[i]));
                        a.azimuth = angles::resolve_2d_azimuth(a.azimuth, toward);
                    }
                    (time(q), (a.azimuth, (a.dip, a.quality)))
                })
                .unzip()
        })?;
        d.put("time", t)?
            .put("ray_azimuth", azimuth)?
            .put("takeoff_angle", dip)?
            .put("ray_quality", quality)?;
    } else {
        let t = detach(py, || {
            (0..n).into_par_iter().map(|i| time(point(i))).collect()
        })?;
        d.put("time", t)?;
    }
    let d = d.into_dict();
    addresses.attach(&d)?;
    Ok(d)
}

/// Whether each point ``(x, y, z)`` lies inside the grid of ``shape``
/// (NonLinLoc's rule, as :func:`grid_interpolate`).
#[pyfunction]
fn grid_contains<'py>(
    py: Python<'py>,
    shape: Vec<i64>,
    origin: Vec<f64>,
    spacing: Vec<f64>,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let g = geometry(shape3(shape)?, origin, spacing)?;
    let p = points(x, y, z)?;
    let [x, y, z] = views(&p, &mut Addresses::new(false))?;
    let out: Vec<bool> = detach(py, || {
        (0..x.len())
            .into_par_iter()
            .map(|i| locate_cell(&g, [km(x[i]), km(y[i]), km(z[i])]).is_some())
            .collect()
    })?;
    Ok(out.into_pyarray(py).into_any())
}

fn header_dict<'py>(py: Python<'py>, h: &GridHeader) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let g = &h.geometry;
    d.set_item("shape", (g.shape[0], g.shape[1], g.shape[2]))?;
    let [o, s] = [g.origin.map(m), g.spacing.map(m)];
    d.set_item("origin", (o[0], o[1], o[2]))?;
    d.set_item("spacing", (s[0], s[1], s[2]))?;
    d.set_item("grid_type", &h.grid_type)?;
    d.set_item("float_type", h.float_type.as_str())?;
    d.set_item(
        "source",
        h.source
            .as_ref()
            .map(|s| (s.label.clone(), m(s.x), m(s.y), m(s.z))),
    )?;
    let projection = h.projection().map_err(value_error)?;
    d.set_item("projection", projection.map(|inner| PyProjection { inner }))?;
    d.set_item("transform", h.transform.as_deref())?;
    Ok(d)
}

/// Parse a NonLinLoc grid header (``.hdr`` text) into a dict: ``shape``,
/// ``origin``, ``spacing`` (m; the file's km converted), ``grid_type``,
/// ``float_type`` (``FLOAT`` or ``DOUBLE``), ``source`` (label, x, y, z in
/// m) or None, ``projection`` (a
/// :class:`Projection`, or None for no transform or ``NONE``) and
/// ``transform`` (the transform line as written, or None).
#[pyfunction]
fn parse_grid_header<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let h = GridHeader::parse(text).map_err(value_error)?;
    header_dict(py, &h)
}

#[allow(clippy::too_many_arguments)]
fn header(
    shape: [usize; 3],
    origin: Vec<f64>,
    spacing: Vec<f64>,
    grid_type: &str,
    float_type: FloatType,
    source: Option<(String, f64, f64, f64)>,
    projection: Option<PyRef<'_, PyProjection>>,
) -> PyResult<GridHeader> {
    let geometry = geometry(shape, origin, spacing)?;
    if !GRID_TYPES.contains(&grid_type) {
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
    if let Some((label, x, y, z)) = &source {
        if label.is_empty() || label.contains(char::is_whitespace) {
            return err(format!("source label {label:?} must be one word"));
        }
        if ![x, y, z].iter().all(|v| v.is_finite()) {
            return err("source coordinates must be finite");
        }
    }
    let transform = match projection {
        Some(p) => Some(p.inner.nll_transform_line().ok_or_else(|| {
            PyValueError::new_err(format!(
                "projection {} has no NonLinLoc TRANSFORM form (PROJ or custom ellipsoid, \
                 aeqd or merc, or an origin outside NonLinLoc's ranges)",
                p.inner
            ))
        })?),
        None => None,
    };
    Ok(GridHeader {
        geometry,
        grid_type: grid_type.to_string(),
        float_type,
        source: source.map(|(label, x, y, z)| Source {
            label,
            x: km(x),
            y: km(y),
            z: km(z),
        }),
        transform,
    })
}

/// Grid header text (the inverse of :func:`parse_grid_header`; origin,
/// spacing and source in m, written in the file's km); a projection must
/// have a NonLinLoc ``TRANSFORM`` form.
#[pyfunction]
#[pyo3(signature = (shape, origin, spacing, grid_type, *, float_type=None, source=None, projection=None))]
fn format_grid_header(
    shape: Vec<i64>,
    origin: Vec<f64>,
    spacing: Vec<f64>,
    grid_type: &str,
    float_type: Option<&str>,
    source: Option<(String, f64, f64, f64)>,
    projection: Option<PyRef<'_, PyProjection>>,
) -> PyResult<String> {
    let ft = self::float_type(float_type, FloatType::Float)?;
    let h = header(
        shape3(shape)?,
        origin,
        spacing,
        grid_type,
        ft,
        source,
        projection,
    )?;
    Ok(h.format())
}

fn io_error(e: GridError) -> PyErr {
    match e {
        GridError::Io(io) => PyErr::from(io),
        e => value_error(e),
    }
}

/// Write ``<root>.hdr`` and ``<root>.buf`` of a float32 or float64 grid
/// ``data`` (origin, spacing and source in m) of any strides (streamed, without a copy of the grid; float32
/// values written as ``FLOAT`` keep their bits). ``float_type`` defaults to
/// the data's. Each file is written to a temporary file and renamed over
/// the old one, so maps of the old file stay valid (on Windows with POSIX
/// rename semantics: NTFS, Windows 10 1607 or later).
#[pyfunction]
#[pyo3(signature = (
    root, data, origin, spacing, grid_type, *, float_type=None, source=None, projection=None
))]
#[allow(clippy::too_many_arguments)]
fn write_grid_files(
    py: Python<'_>,
    root: PathBuf,
    data: &Bound<'_, PyAny>,
    origin: Vec<f64>,
    spacing: Vec<f64>,
    grid_type: &str,
    float_type: Option<&str>,
    source: Option<(String, f64, f64, f64)>,
    projection: Option<PyRef<'_, PyProjection>>,
) -> PyResult<()> {
    let data = Grid3::extract("data", data)?;
    let v = data.values("data", &mut Addresses::new(false))?;
    let default = match v {
        GridValues::F32(_) => FloatType::Float,
        GridValues::F64(_) => FloatType::Double,
    };
    let ft = self::float_type(float_type, default)?;
    let h = header(
        v.shape(),
        origin,
        spacing,
        grid_type,
        ft,
        source,
        projection,
    )?;
    py.detach(|| aseis_core::grid::write_grid(&root, &h, &v))
        .map_err(io_error)
}

/// Owner of a memory map behind the arrays of ``map_grid`` (their
/// ``base``).
#[pyclass(frozen, module = "aseis._aseis.common")]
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
        unsafe { PyArray3::<T>::borrow_from_array(&v, owner.clone().into_any()) }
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
    path: PathBuf,
    shape: Vec<i64>,
    float_type: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let shape = shape3(shape)?;
    check_alloc(shape, usize::MAX, "mapped").map_err(value_error)?;
    let ft = self::float_type(Some(float_type), FloatType::Float)?;
    let map = py.detach(|| MappedFile::open(&path)).map_err(io_error)?;
    let owner = Bound::new(py, MappedBuffer { map })?;
    match ft {
        FloatType::Float => mapped::<f32>(owner, shape),
        FloatType::Double => mapped::<f64>(owner, shape),
    }
}

/// Unpack a NonLinLoc angle grid (float32 words, 3-D) into azimuth, dip
/// (deg; azimuth -1 for reversed 2D rays, NaN for null angles) and quality
/// arrays of the same shape (allocated: 20 bytes a node).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn unpack_angles<'py>(
    py: Python<'py>,
    packed: &Bound<'py, PyAny>,
) -> PyResult<(
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray3<f64>>,
    Bound<'py, PyArray3<i64>>,
)> {
    let packed = array_arg::<f32, numpy::Ix3>(packed, "packed")?;
    let p = super::view(&packed, "packed")?;
    let (nx, ny, nz) = p.dim();
    check_alloc([nx, ny, nz], MAX_GRID_NODES, "angle").map_err(value_error)?;
    let (a, d, q) = py.detach(|| angles::unpack_split(p));
    Ok((a.into_pyarray(py), d.into_pyarray(py), q.into_pyarray(py)))
}

/// Pack azimuth, dip (deg) and quality (0-15) arrays of one 3-D shape into
/// NonLinLoc angle words (float32); 0.1 deg resolution; NaN angles pack as
/// NonLinLoc's null angles.
#[pyfunction]
fn pack_angles<'py>(
    py: Python<'py>,
    azimuth: &Bound<'py, PyAny>,
    dip: &Bound<'py, PyAny>,
    quality: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let (a, d, q) = (
        array_arg::<f64, numpy::Ix3>(azimuth, "azimuth")?,
        array_arg::<f64, numpy::Ix3>(dip, "dip")?,
        array_arg::<i64, numpy::Ix3>(quality, "quality")?,
    );
    let (a, d, q) = (
        super::view(&a, "azimuth")?,
        super::view(&d, "dip")?,
        super::view(&q, "quality")?,
    );
    let (nx, ny, nz) = a.dim();
    check_alloc([nx, ny, nz], MAX_GRID_NODES, "angle").map_err(value_error)?;
    match py.detach(|| angles::pack_split(a, d, q)) {
        Some(o) => Ok(o.into_pyarray(py)),
        None => err("azimuth, dip and quality must have the same shape"),
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(grid_interpolate, m)?)?;
    m.add_function(wrap_pyfunction!(grid_travel_times, m)?)?;
    m.add_function(wrap_pyfunction!(grid_contains, m)?)?;
    m.add_function(wrap_pyfunction!(parse_grid_header, m)?)?;
    m.add_function(wrap_pyfunction!(format_grid_header, m)?)?;
    m.add_function(wrap_pyfunction!(write_grid_files, m)?)?;
    m.add_function(wrap_pyfunction!(map_grid, m)?)?;
    m.add_function(wrap_pyfunction!(unpack_angles, m)?)?;
    m.add_function(wrap_pyfunction!(pack_angles, m)?)?;
    m.add("GRID_TYPES", GRID_TYPES.to_vec())?;
    m.add("MAX_GRID_NODES", MAX_GRID_NODES)?;
    m.add_class::<MappedBuffer>()?;
    Ok(())
}
