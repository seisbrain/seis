//! Bindings of the HASH rewrite (``aseis._aseis.hash``).
//!
//! Inputs are borrowed numpy arrays (any strides, but aligned and with
//! strides that are whole items); outputs are Rust vectors moved into numpy.
//! Parameters default to ``None``, which means the Rust default
//! (``HashParams::default()``, ``TableGrid::default()``; see ``DEFAULTS``).
//! Takeoff angles are degrees from the downward vertical (QuakeML) on the
//! Python side; HASH's angle from the upward vertical stays inside Rust.
//! Invalid input raises ``ValueError``.

use std::sync::Arc;

use aseis_hash::{
    Events, FocalMechanisms, HashParams, Lookup, Observations, RaySource, TableGrid, TakeoffTable,
};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

use crate::common::{Addresses, Columns, MAX_ROWS, count, detach, rows_checked, value_error, view};

/// HASH's takeoff angle (from the upward vertical) as QuakeML's (from the
/// downward vertical), and back: the conversion is its own inverse.
fn flip(angle: f64) -> f64 {
    180.0 - angle
}

/// Takeoff angle table of a 1D P velocity model (HASH MK_TABLE).
///
/// ``depth`` (km below sea level, non-decreasing; the first is the surface
/// where the rays arrive; equal depths mark interfaces) and ``velocity``
/// (km/s) are points of a profile whose velocity varies exponentially
/// between them. The table covers source depths ``min_depth`` to
/// ``max_depth`` (km below sea level; ``min_depth`` must not be above the
/// model's first depth) in ``depth_step`` steps and epicentral distances
/// ``min_distance`` to ``max_distance`` (km) in ``distance_step`` steps;
/// ``n_rays`` rays are traced. ``None`` uses the defaults of ``DEFAULTS``.
#[pyclass(frozen, name = "TakeoffTable", module = "aseis._aseis.hash")]
struct PyTakeoffTable(Arc<TakeoffTable>);

/// Lend ``array`` (owned by ``owner``'s table) to numpy, read-only.
fn lend<'py>(array: &[f64], owner: &Bound<'py, PyTakeoffTable>) -> Bound<'py, PyArray1<f64>> {
    let array = numpy::ndarray::aview1(array);
    // SAFETY: the table lives in an Arc held by ``owner``, which becomes
    // the array's base, and is never modified or reallocated.
    let out = unsafe { PyArray1::borrow_from_array(&array, owner.clone().into_any()) };
    out.readwrite().make_nonwriteable();
    out
}

#[pymethods]
impl PyTakeoffTable {
    #[new]
    #[pyo3(signature = (
        depth, velocity, *, min_depth=None, max_depth=None, depth_step=None,
        min_distance=None, max_distance=None, distance_step=None, n_rays=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        depth: PyReadonlyArray1<'_, f64>,
        velocity: PyReadonlyArray1<'_, f64>,
        min_depth: Option<f64>,
        max_depth: Option<f64>,
        depth_step: Option<f64>,
        min_distance: Option<f64>,
        max_distance: Option<f64>,
        distance_step: Option<f64>,
        n_rays: Option<i64>,
    ) -> PyResult<Self> {
        let d = TableGrid::default();
        let grid = TableGrid {
            depth_min: min_depth.unwrap_or(d.depth_min),
            depth_max: max_depth.unwrap_or(d.depth_max),
            depth_step: depth_step.unwrap_or(d.depth_step),
            distance_min: min_distance.unwrap_or(d.distance_min),
            distance_max: max_distance.unwrap_or(d.distance_max),
            distance_step: distance_step.unwrap_or(d.distance_step),
            n_rays: n_rays.map_or(Ok(d.n_rays), |n| count("n_rays", n))?,
        };
        let (depth, velocity) = (view(&depth, "depth")?, view(&velocity, "velocity")?);
        let table =
            detach(py, || TakeoffTable::new(depth, velocity, &grid))?.map_err(value_error)?;
        Ok(Self(Arc::new(table)))
    }

    /// Source depths (km below sea level) of the table columns. Read-only
    /// and not copied.
    #[getter]
    fn depths<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        lend(slf.get().0.depths(), slf)
    }

    /// Epicentral distances (km) of the table rows. Read-only and not
    /// copied.
    #[getter]
    fn distances<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        lend(slf.get().0.distances(), slf)
    }

    /// Takeoff angles (degrees from the downward vertical), shape
    /// ``(n_distances, n_depths)``; NaN where no ray arrives. A new array
    /// on each access (the table holds HASH's angles from the upward
    /// vertical).
    #[getter]
    fn angles<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let angles: Array2<f64> = self.0.angles().mapv(flip);
        angles.into_pyarray(py)
    }

    /// Takeoff angles (degrees from the downward vertical) at epicentral
    /// ``distance`` (km) for sources at ``depth`` (km below sea level), as
    /// HASH's GET_TTS: returns the angles (NaN where there is none) and how
    /// each was obtained (0 none, 1 interpolated, 2 extrapolated). When
    /// both inputs are broadcast (``np.broadcast_to``), at most
    /// ``common.MAX_ROWS`` lookups; otherwise any number.
    #[allow(clippy::type_complexity)]
    fn takeoff<'py>(
        &self,
        py: Python<'py>,
        distance: PyReadonlyArray1<'py, f64>,
        depth: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>)> {
        let (x, z) = (view(&distance, "distance")?, view(&depth, "depth")?);
        let n = rows_checked(&[("distance", &x), ("depth", &z)], MAX_ROWS)?;
        let table = &self.0;
        let (angle, kind): (Vec<f64>, Vec<i64>) = detach(py, || {
            (0..n)
                .into_par_iter()
                .map(|i| match table.takeoff(x[i], z[i]) {
                    None => (f64::NAN, 0),
                    Some((a, Lookup::Interpolated)) => (flip(a), 1),
                    Some((a, Lookup::Extrapolated)) => (flip(a), 2),
                })
                .unzip()
        })?;
        Ok((angle.into_pyarray(py), kind.into_pyarray(py)))
    }
}

/// The result columns, moved into numpy without a copy.
fn columns(py: Python<'_>, r: FocalMechanisms) -> PyResult<Bound<'_, PyDict>> {
    let out = Columns::new(py);
    macro_rules! put {
        ($($name:ident),*) => {
            $(out.put(stringify!($name), r.$name)?;)*
        };
    }
    put!(
        failure,
        quality,
        n_polarities,
        n_sp_ratios,
        azimuthal_gap,
        takeoff_gap,
        n_acceptable,
        n_depth_above_table,
        n_depth_below_table,
        invalid_observation,
        solution_event,
        strike,
        dip,
        rake,
        fault_plane_uncertainty,
        aux_plane_uncertainty,
        probability,
        misfit_fraction,
        sp_misfit,
        station_distribution_ratio,
        solution_quality,
        acceptable_event,
        acceptable_strike,
        acceptable_dip,
        acceptable_rake,
        used_event,
        used_observation,
        used_azimuth,
        used_takeoff
    );
    Ok(out.into_dict())
}

/// Fill ``HashParams`` from optional arguments (``None``: the default).
#[allow(clippy::too_many_arguments)]
fn params(
    min_observations: Option<i64>,
    max_azimuthal_gap: Option<f64>,
    max_takeoff_gap: Option<f64>,
    grid_spacing: Option<f64>,
    n_trials: Option<i64>,
    max_mechanisms: Option<i64>,
    max_output: Option<i64>,
    bad_fraction: Option<f64>,
    max_distance: Option<f64>,
    cutoff_angle: Option<f64>,
    min_multiple_probability: Option<f64>,
    use_sp_ratios: Option<bool>,
    sp_noise: Option<f64>,
    seed: Option<i64>,
    legacy_hash_v12: Option<bool>,
) -> PyResult<HashParams> {
    let d = HashParams::default();
    let n = |name, v: Option<i64>, default| v.map_or(Ok(default), |v| count(name, v));
    Ok(HashParams {
        min_observations: n("min_observations", min_observations, d.min_observations)?,
        max_azimuthal_gap: max_azimuthal_gap.unwrap_or(d.max_azimuthal_gap),
        max_takeoff_gap: max_takeoff_gap.unwrap_or(d.max_takeoff_gap),
        grid_spacing: grid_spacing.unwrap_or(d.grid_spacing),
        n_trials: n("n_trials", n_trials, d.n_trials)?,
        max_mechanisms: n("max_mechanisms", max_mechanisms, d.max_mechanisms)?,
        max_output: n("max_output", max_output, d.max_output)?,
        bad_fraction: bad_fraction.unwrap_or(d.bad_fraction),
        max_distance: max_distance.unwrap_or(d.max_distance),
        cutoff_angle: cutoff_angle.unwrap_or(d.cutoff_angle),
        min_multiple_probability: min_multiple_probability.unwrap_or(d.min_multiple_probability),
        use_sp_ratios: use_sp_ratios.unwrap_or(d.use_sp_ratios),
        sp_noise: sp_noise.unwrap_or(d.sp_noise),
        seed: match seed {
            None => d.seed,
            Some(s) => u64::try_from(s).map_err(|_| {
                PyValueError::new_err(format!("seed must not be negative, got {s}"))
            })?,
        },
        legacy_hash_v12: legacy_hash_v12.unwrap_or(d.legacy_hash_v12),
    })
}

/// Focal mechanisms of many events (HASH's drivers 1 to 3).
///
/// Observations of event ``i`` are ``offsets[i]:offsets[i + 1]``. Rays come
/// either from ``takeoff`` (degrees from the downward vertical) with
/// ``azimuth_sigma`` and ``takeoff_sigma``, or from ``tables`` (a sequence
/// of ``TakeoffTable``) with each event's ``depth`` (km below sea level)
/// and ``depth_sigma`` (km). Parameters left ``None`` take the defaults of
/// ``DEFAULTS``. Returns a dict of column arrays (see ``FocalMechanisms``
/// in the Rust crate): per event, per solution (``solution_event``), per
/// acceptable mechanism (``acceptable_event``) and per used observation
/// (``used_event``). With ``_debug_input_addresses`` it also holds
/// ``_input_addresses``, the data address of each input array as Rust
/// read it, for tests that check inputs are not copied.
#[pyfunction]
#[pyo3(signature = (
    azimuth, distance, polarity, impulsive, offsets, *, sp_ratio=None, stream=None,
    takeoff=None, azimuth_sigma=None, takeoff_sigma=None,
    tables=None, depth=None, depth_sigma=None,
    min_observations=None, max_azimuthal_gap=None, max_takeoff_gap=None, grid_spacing=None,
    n_trials=None, max_mechanisms=None, max_output=None, bad_fraction=None,
    max_distance=None, cutoff_angle=None, min_multiple_probability=None,
    use_sp_ratios=None, sp_noise=None, seed=None, legacy_hash_v12=None,
    _debug_input_addresses=false
))]
#[allow(clippy::too_many_arguments)]
fn focal_mechanisms<'py>(
    py: Python<'py>,
    azimuth: PyReadonlyArray1<'py, f64>,
    distance: PyReadonlyArray1<'py, f64>,
    polarity: PyReadonlyArray1<'py, i64>,
    impulsive: PyReadonlyArray1<'py, bool>,
    offsets: PyReadonlyArray1<'py, i64>,
    sp_ratio: Option<PyReadonlyArray1<'py, f64>>,
    stream: Option<PyReadonlyArray1<'py, i64>>,
    takeoff: Option<PyReadonlyArray1<'py, f64>>,
    azimuth_sigma: Option<PyReadonlyArray1<'py, f64>>,
    takeoff_sigma: Option<PyReadonlyArray1<'py, f64>>,
    tables: Option<Vec<Bound<'py, PyTakeoffTable>>>,
    depth: Option<PyReadonlyArray1<'py, f64>>,
    depth_sigma: Option<PyReadonlyArray1<'py, f64>>,
    min_observations: Option<i64>,
    max_azimuthal_gap: Option<f64>,
    max_takeoff_gap: Option<f64>,
    grid_spacing: Option<f64>,
    n_trials: Option<i64>,
    max_mechanisms: Option<i64>,
    max_output: Option<i64>,
    bad_fraction: Option<f64>,
    max_distance: Option<f64>,
    cutoff_angle: Option<f64>,
    min_multiple_probability: Option<f64>,
    use_sp_ratios: Option<bool>,
    sp_noise: Option<f64>,
    seed: Option<i64>,
    legacy_hash_v12: Option<bool>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let params = params(
        min_observations,
        max_azimuthal_gap,
        max_takeoff_gap,
        grid_spacing,
        n_trials,
        max_mechanisms,
        max_output,
        bad_fraction,
        max_distance,
        cutoff_angle,
        min_multiple_probability,
        use_sp_ratios,
        sp_noise,
        seed,
        legacy_hash_v12,
    )?;
    let mut a = Addresses::new(_debug_input_addresses);
    let obs = Observations {
        azimuth: a.view(&azimuth, "azimuth")?,
        distance: a.view(&distance, "distance")?,
        polarity: a.view(&polarity, "polarity")?,
        impulsive: a.view(&impulsive, "impulsive")?,
        sp_ratio: a.view_opt(&sp_ratio, "sp_ratio")?,
    };
    let events = Events {
        offsets: a.view(&offsets, "offsets")?,
        stream: a.view_opt(&stream, "stream")?,
    };
    let given = (
        a.view_opt(&takeoff, "takeoff")?,
        a.view_opt(&azimuth_sigma, "azimuth_sigma")?,
        a.view_opt(&takeoff_sigma, "takeoff_sigma")?,
    );
    let at_depth = (
        a.view_opt(&depth, "depth")?,
        a.view_opt(&depth_sigma, "depth_sigma")?,
    );
    let result = match (given, &tables, at_depth) {
        ((Some(takeoff), Some(azimuth_sigma), Some(takeoff_sigma)), None, (None, None)) => {
            let rays = RaySource::Given {
                takeoff,
                azimuth_sigma,
                takeoff_sigma,
            };
            detach(py, || {
                aseis_hash::focal_mechanisms(&obs, &events, &rays, &params)
            })?
        }
        ((None, None, None), Some(tables), (Some(depth), Some(depth_sigma))) => {
            let owned: Vec<Arc<TakeoffTable>> =
                tables.iter().map(|t| Arc::clone(&t.get().0)).collect();
            detach(py, || {
                let refs: Vec<&TakeoffTable> = owned.iter().map(|t| t.as_ref()).collect();
                let rays = RaySource::Tables {
                    tables: &refs,
                    depth,
                    depth_sigma,
                };
                aseis_hash::focal_mechanisms(&obs, &events, &rays, &params)
            })?
        }
        _ => {
            return Err(PyValueError::new_err(
                "give either takeoff, azimuth_sigma and takeoff_sigma, or tables, depth and \
                 depth_sigma",
            ));
        }
    };
    let out = columns(py, result.map_err(value_error)?)?;
    a.attach(&out)?;
    Ok(out)
}

/// Name of the fit kernel build in use, ``"avx2"`` or ``"baseline"``
/// (``aseis_hash::fit_kernel``). Raises ``ValueError`` if
/// ``ASEIS_HASH_KERNEL`` is invalid.
#[pyfunction]
fn kernel() -> PyResult<&'static str> {
    aseis_hash::fit_kernel().map_err(value_error)
}

/// The Rust defaults of the parameters, by their Python names.
fn defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let (p, g) = (HashParams::default(), TableGrid::default());
    let d = PyDict::new(py);
    d.set_item("min_observations", p.min_observations)?;
    d.set_item("max_azimuthal_gap", p.max_azimuthal_gap)?;
    d.set_item("max_takeoff_gap", p.max_takeoff_gap)?;
    d.set_item("grid_spacing", p.grid_spacing)?;
    d.set_item("n_trials", p.n_trials)?;
    d.set_item("max_mechanisms", p.max_mechanisms)?;
    d.set_item("max_output", p.max_output)?;
    d.set_item("bad_fraction", p.bad_fraction)?;
    d.set_item("max_distance", p.max_distance)?;
    d.set_item("cutoff_angle", p.cutoff_angle)?;
    d.set_item("min_multiple_probability", p.min_multiple_probability)?;
    d.set_item("use_sp_ratios", p.use_sp_ratios)?;
    d.set_item("sp_noise", p.sp_noise)?;
    d.set_item("seed", p.seed)?;
    d.set_item("legacy_hash_v12", p.legacy_hash_v12)?;
    // Ray uncertainties (degrees) of the catalog API without velocity
    // models, which fills the per-observation arrays from them, and its
    // source depth uncertainty (km) with velocity models, which fills
    // depth_sigma.
    d.set_item("azimuth_uncertainty", 5.0)?;
    d.set_item("takeoff_uncertainty", 10.0)?;
    d.set_item("depth_uncertainty", aseis_hash::DEFAULT_DEPTH_SIGMA)?;
    d.set_item("table_min_depth", g.depth_min)?;
    d.set_item("table_max_depth", g.depth_max)?;
    d.set_item("table_depth_step", g.depth_step)?;
    d.set_item("table_min_distance", g.distance_min)?;
    d.set_item("table_max_distance", g.distance_max)?;
    d.set_item("table_distance_step", g.distance_step)?;
    d.set_item("table_n_rays", g.n_rays)?;
    d.set_item("max_events", aseis_hash::MAX_EVENTS)?;
    d.set_item("max_output_rows", aseis_hash::MAX_OUTPUT_ROWS)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTakeoffTable>()?;
    m.add_function(wrap_pyfunction!(focal_mechanisms, m)?)?;
    m.add_function(wrap_pyfunction!(kernel, m)?)?;
    m.add("DEFAULTS", defaults(m.py())?)?;
    Ok(())
}
