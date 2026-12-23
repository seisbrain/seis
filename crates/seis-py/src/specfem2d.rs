//! Bindings of the simulation of waves in a vertical section
//! (``seis._seis.specfem2d``, crate ``seis-specfem2d``).
//!
//! A mesh is given as the ``x`` and ``z`` (up) of its corners (float64,
//! ``(nz + 1, nx + 1)``, from the bottom up), the index of each element's
//! material (int64, ``(nz, nx)``, -1 for a cavity) and the columns of the
//! materials (a ``vs`` of 0 is a fluid, a quality factor of inf no
//! attenuation); ``check_mesh`` checks it and measures it, ``inside`` tells
//! which points are in it. ``simulate`` runs.
//! Sources are rows of x, z, the three parts of a force (x, y, z) and the
//! five of a moment tensor (xx, zz, xz, xy, yz), with a row of ``series``
//! each. A trace adds the motion at the rows
//! ``offsets[k]:offsets[k + 1]`` of ``terms``: x, z and a direction
//! (x, y, z), whose first number weighs a pressure. ``band`` is the lowest
//! and highest frequency of the quality factors and the one of the
//! velocities (Hz). The mesh is copied (it is checked and turned), ``series`` is
//! read in place, and the output is a Rust array moved into numpy.

use numpy::ndarray::{Array, ArrayView2};
use numpy::{Ix1, Ix2, PyArray1, PyReadonlyArray};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use seis_specfem2d::{Band, Material, Mesh, Probe, Quantity, Settings, Source, Waves};
use seis_specfem2d::{check_quality as quality, memory, simulate};

use crate::common::{
    Addresses, Columns, array_arg, count, detach, functions, offsets, slice, value_error, view,
};

/// Most rows of ``terms`` and of ``sources``.
const MAX_TERMS: usize = 100_000_000;

/// The mesh from its arrays.
fn mesh(
    x: &Bound<'_, PyAny>,
    z: &Bound<'_, PyAny>,
    material: &Bound<'_, PyAny>,
    materials: [&Bound<'_, PyAny>; 5],
) -> PyResult<Mesh> {
    let (x, z): (PyReadonlyArray<f64, Ix2>, PyReadonlyArray<f64, Ix2>) =
        (array_arg(x, "x")?, array_arg(z, "z")?);
    let cell: PyReadonlyArray<i64, Ix2> = array_arg(material, "material")?;
    let (x, z, cell) = (view(&x, "x")?, view(&z, "z")?, view(&cell, "material")?);
    let (nz, nx) = cell.dim();
    let elements = nz.saturating_mul(nx);
    if elements > seis_specfem2d::mesh::MAX_ELEMENTS {
        return Err(value_error(format!(
            "material: must be at most {} elements, got {elements}",
            seis_specfem2d::mesh::MAX_ELEMENTS
        )));
    }
    for (a, name) in [(&x, "x"), (&z, "z")] {
        if a.dim() != (nz + 1, nx + 1) {
            return Err(value_error(format!(
                "{name}: must have shape {:?}, a corner more than material each way, got {:?}",
                (nz + 1, nx + 1),
                a.dim()
            )));
        }
    }
    let column = |obj: &Bound<'_, PyAny>, name: &str| -> PyResult<Vec<f64>> {
        let a: PyReadonlyArray<f64, Ix1> = array_arg(obj, name)?;
        Ok(slice(view(&a, name)?, name)?.into_owned())
    };
    const NAMES: [&str; 5] = ["vp", "vs", "density", "qp", "qs"];
    let mut columns = [const { Vec::new() }; 5];
    for (k, obj) in materials.into_iter().enumerate() {
        columns[k] = column(obj, NAMES[k])?;
        if columns[k].len() != columns[0].len() {
            return Err(value_error(format!(
                "{}: must have the same length",
                NAMES.join(", ")
            )));
        }
    }
    let materials = (0..columns[0].len())
        .map(|k| {
            let [vp, vs, density, qp, qs] = std::array::from_fn(|c| columns[c][k]);
            Material {
                vp,
                vs,
                density,
                qp,
                qs,
            }
        })
        .collect();
    let corners = x.iter().zip(&z).map(|(&x, &z)| [x, z]).collect();
    Mesh::new(nx, nz, corners, cell.iter().copied().collect(), materials).map_err(value_error)
}

/// The columns of a table of `N` numbers a row.
fn rows<const N: usize>(
    a: ArrayView2<'_, f64>,
    name: &str,
    most: usize,
) -> PyResult<Vec<[f64; N]>> {
    if a.ncols() != N || a.nrows() > most {
        return Err(value_error(format!(
            "{name}: must have {N} columns and at most {most} rows, got shape {:?}",
            a.dim()
        )));
    }
    Ok(a.rows()
        .into_iter()
        .map(|r| std::array::from_fn(|k| r[k]))
        .collect())
}

fn waves(sh: bool) -> Waves {
    if sh { Waves::Sh } else { Waves::Psv }
}

fn frequencies([low, high, reference]: [f64; 3]) -> Band {
    Band {
        low,
        high,
        reference,
    }
}

/// Check that the quality factors can be had for a kind of waves.
#[pyfunction]
#[pyo3(signature = (x, z, material, vp, vs, density, qp, qs, /, *, sh, band))]
#[allow(clippy::too_many_arguments)] // the arguments of the Python function
fn check_quality(
    x: &Bound<'_, PyAny>,
    z: &Bound<'_, PyAny>,
    material: &Bound<'_, PyAny>,
    vp: &Bound<'_, PyAny>,
    vs: &Bound<'_, PyAny>,
    density: &Bound<'_, PyAny>,
    qp: &Bound<'_, PyAny>,
    qs: &Bound<'_, PyAny>,
    sh: bool,
    band: [f64; 3],
) -> PyResult<()> {
    let mesh = mesh(x, z, material, [vp, vs, density, qp, qs])?;
    quality(&mesh, waves(sh), &frequencies(band)).map_err(value_error)
}

/// Check a mesh and measure it. Returns a dict of ``elements``, ``points``,
/// ``crossing_time`` (s, the shortest a P wave takes from one point of an
/// element to the next), ``resolved_frequency`` (Hz, at which the longest
/// side of an element is one wavelength of its S waves) and ``memory``
/// (bytes in motion, without time functions and output).
#[pyfunction]
#[pyo3(signature = (x, z, material, vp, vs, density, qp, qs, *, sh=false))]
#[allow(clippy::too_many_arguments)]
fn check_mesh<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    material: &Bound<'py, PyAny>,
    vp: &Bound<'py, PyAny>,
    vs: &Bound<'py, PyAny>,
    density: &Bound<'py, PyAny>,
    qp: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    sh: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mesh = mesh(x, z, material, [vp, vs, density, qp, qs])?;
    let cols = Columns::new(py);
    cols.put_value("elements", mesh.elements().count())?
        .put_value("points", mesh.n_points())?
        .put_value("crossing_time", mesh.crossing_time())?
        .put_value("resolved_frequency", mesh.resolved_frequency(1.0))?
        .put_value("memory", memory(&mesh, waves(sh)))?;
    Ok(cols.into_dict())
}

/// Whether each point (``px``, ``pz``) is in an element of a mesh, or in a fluid or
/// a solid one (``fluid`` true or false), which of two that share it is taken.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn inside<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    material: &Bound<'py, PyAny>,
    vp: &Bound<'py, PyAny>,
    vs: &Bound<'py, PyAny>,
    density: &Bound<'py, PyAny>,
    qp: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    px: &Bound<'py, PyAny>,
    pz: &Bound<'py, PyAny>,
    fluid: Option<bool>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let mesh = mesh(x, z, material, [vp, vs, density, qp, qs])?;
    let (px, pz): (PyReadonlyArray<f64, Ix1>, PyReadonlyArray<f64, Ix1>) =
        (array_arg(px, "px")?, array_arg(pz, "pz")?);
    let (px, pz) = (
        slice(view(&px, "px")?, "px")?,
        slice(view(&pz, "pz")?, "pz")?,
    );
    if px.len() != pz.len() {
        return Err(value_error("px and pz: must have the same length"));
    }
    let found = detach(py, || {
        px.par_iter()
            .zip(&pz[..])
            .map(|(&x, &z)| {
                let ground = |m: &Material| fluid.is_none_or(|f| f == m.fluid());
                mesh.locate(x, z, ground)
                    .and_then(|p| mesh.material(p.element))
                    .is_some_and(ground)
            })
            .collect::<Vec<_>>()
    })?;
    Ok(PyArray1::from_vec(py, found))
}

/// Run a simulation. Returns a dict of ``data``, ``(traces, samples)``.
#[pyfunction(name = "simulate")]
#[pyo3(signature = (
    x, z, material, vp, vs, density, qp, qs, sources, series, terms, offsets, *, quantity, sh,
    dt, every, absorbing, band, _debug_input_addresses=false
))]
#[allow(clippy::too_many_arguments)]
fn simulate_py<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    material: &Bound<'py, PyAny>,
    vp: &Bound<'py, PyAny>,
    vs: &Bound<'py, PyAny>,
    density: &Bound<'py, PyAny>,
    qp: &Bound<'py, PyAny>,
    qs: &Bound<'py, PyAny>,
    sources: &Bound<'py, PyAny>,
    series: &Bound<'py, PyAny>,
    terms: &Bound<'py, PyAny>,
    offsets: &Bound<'py, PyAny>,
    quantity: &str,
    sh: bool,
    dt: f64,
    every: i64,
    absorbing: [bool; 4],
    band: [f64; 3],
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mesh = mesh(x, z, material, [vp, vs, density, qp, qs])?;
    let quantity = match quantity {
        "displacement" => Quantity::Displacement,
        "velocity" => Quantity::Velocity,
        "acceleration" => Quantity::Acceleration,
        "pressure" => Quantity::Pressure,
        other => return Err(value_error(format!("quantity: unknown {other:?}"))),
    };
    let sources: PyReadonlyArray<f64, Ix2> = array_arg(sources, "sources")?;
    let sources: Vec<Source> = rows::<10>(view(&sources, "sources")?, "sources", MAX_TERMS)?
        .into_iter()
        .map(|[x, z, fx, fy, fz, xx, zz, xz, xy, yz]| Source {
            x,
            z,
            force: [fx, fy, fz],
            moment: [xx, zz, xz, xy, yz],
        })
        .collect();
    let mut a = Addresses::new(_debug_input_addresses);
    let series: PyReadonlyArray<f64, Ix2> = array_arg(series, "series")?;
    let series = a.view(&series, "series")?;
    let (n, steps) = series.dim();
    let Some(series) = series.to_slice().filter(|_| n == sources.len()) else {
        return Err(value_error(format!(
            "series: must be contiguous with a row for each of {} sources, got {n} rows",
            sources.len()
        )));
    };
    let terms: PyReadonlyArray<f64, Ix2> = array_arg(terms, "terms")?;
    let terms = rows::<5>(view(&terms, "terms")?, "terms", MAX_TERMS)?;
    let ends: PyReadonlyArray<i64, Ix1> = array_arg(offsets, "offsets")?;
    let ends = view(&ends, "offsets")?;
    self::offsets("offsets", ends, terms.len(), MAX_TERMS)?;
    let ends = slice(ends, "offsets")?;
    let probes: Vec<Probe> = ends
        .windows(2)
        .map(|w| Probe {
            terms: terms[w[0] as usize..w[1] as usize]
                .iter()
                .map(|&[x, z, a, b, c]| ([x, z], [a, b, c]))
                .collect(),
        })
        .collect();
    let settings = Settings {
        waves: waves(sh),
        dt,
        steps,
        every: count("every", every)?,
        absorbing,
        band: frequencies(band),
    };
    let data = detach(py, || {
        simulate(&mesh, &sources, series, &probes, quantity, &settings)
    })?
    .map_err(value_error)?;
    let samples = data.len().checked_div(probes.len()).unwrap_or(0);
    let data = Array::from_shape_vec((probes.len(), samples), data).map_err(value_error)?;
    let cols = Columns::new(py);
    cols.put_array("data", data)?;
    let dict = cols.into_dict();
    a.attach(&dict)?;
    Ok(dict)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; check_mesh, check_quality, inside, simulate_py);
    m.add("MAX_ELEMENTS", seis_specfem2d::mesh::MAX_ELEMENTS)?;
    m.add("MAX_COURANT", seis_specfem2d::MAX_COURANT)?;
    Ok(())
}
