//! Bindings of TauP's travel times (``seis._seis.taup``, crate
//! ``seis-taup``).
//!
//! ``Model`` is a model ready for travel times: a bundled one
//! (``Model.builtin``) or one built from a velocity profile
//! (``Model.from_profile``), with its cache of depth-corrected models.
//! ``Model.travel_times`` takes SI units (depths m, distances m along the
//! model's surface) and gives ray parameters in s/m and purist distances
//! in m; ``Model.travel_times_taup`` keeps TauP's km, degrees, s/rad and
//! radians for ``seis.taup.compat``. ``parse_nd`` and ``parse_tvel`` read
//! model files into SI arrays. Arrays are read as views without a copy;
//! outputs are Rust vectors moved into numpy. Work that scales runs
//! without the GIL on seis's pool, and results do not depend on the number
//! of threads.

use std::f64::consts::PI;
use std::sync::Arc;

use ndarray::{ArrayView1, Ix1};
use numpy::IntoPyArray;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use seis_taup::{Model, Profile, Query, TaupError, TravelTimes};

use crate::common::units::{km, m};
use crate::common::{Addresses, Columns, array_arg, detach, functions, value_error};

/// Largest number of queries of one call.
const MAX_QUERIES: usize = 1 << 26;

/// Degrees of an arc of `metres` on a sphere of `radius_m` (as
/// ``numpy.degrees``).
fn degrees(metres: f64, radius_m: f64) -> f64 {
    metres / radius_m * (180.0 / PI)
}

fn error(e: TaupError) -> PyErr {
    value_error(e)
}

/// A model ready for travel times (``seis_taup::Model``).
#[pyclass(frozen, name = "Model", module = "seis._seis.taup")]
struct PyModel(Arc<Model>);

fn opt_m(v: Option<f64>) -> Option<f64> {
    v.map(km)
}

#[pymethods]
impl PyModel {
    /// A bundled model by name (``ak135``, ``iasp91``, ``prem``; any case),
    /// built on first use and shared.
    #[staticmethod]
    fn builtin(py: Python<'_>, name: &str) -> PyResult<Self> {
        let m = detach(py, || seis_taup::builtin(name))?.map_err(error)?;
        Ok(Self(m))
    }

    /// The model of a profile: points at ``depth`` (m, not decreasing,
    /// from 0 to the centre; a repeated depth is a discontinuity) with
    /// velocities ``vp`` and ``vs`` (m/s, linear between points), and the
    /// depths (m) of its Moho, core-mantle and inner-core boundaries when
    /// known (else TauP's defaults, moved to the closest discontinuities).
    #[staticmethod]
    #[pyo3(signature = (name, depth, vp, vs, moho=None, cmb=None, iocb=None))]
    #[allow(clippy::too_many_arguments)]
    fn from_profile(
        py: Python<'_>,
        name: &str,
        depth: &Bound<'_, PyAny>,
        vp: &Bound<'_, PyAny>,
        vs: &Bound<'_, PyAny>,
        moho: Option<f64>,
        cmb: Option<f64>,
        iocb: Option<f64>,
    ) -> PyResult<Self> {
        let (depth, vp, vs) = (
            array_arg::<f64, Ix1>(depth, "depth")?,
            array_arg::<f64, Ix1>(vp, "vp")?,
            array_arg::<f64, Ix1>(vs, "vs")?,
        );
        let mut a = Addresses::new(false);
        let (d, p, s) = (
            a.view(&depth, "depth")?,
            a.view(&vp, "vp")?,
            a.view(&vs, "vs")?,
        );
        let model = detach(py, || {
            let to_km = |v: &ArrayView1<f64>| v.iter().map(|&x| km(x)).collect();
            let profile = Profile {
                depth: to_km(&d),
                vp: to_km(&p),
                vs: to_km(&s),
                moho: opt_m(moho),
                cmb: opt_m(cmb),
                iocb: opt_m(iocb),
                ..Profile::default()
            };
            Model::from_profile(name, &profile)
        })?
        .map_err(error)?;
        Ok(Self(Arc::new(model)))
    }

    /// The model's name.
    #[getter]
    fn name(&self) -> String {
        self.0.name.clone()
    }

    /// Radius of the planet (m).
    #[getter]
    fn radius(&self) -> f64 {
        m(self.0.radius())
    }

    /// Depths (m) of the Moho, the core-mantle and the inner-core
    /// boundaries as TauP uses them (a boundary the model lacks is at its
    /// centre).
    #[getter]
    fn discontinuities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = &self.0.tau;
        let d = PyDict::new(py);
        d.set_item("moho", m(t.moho_depth))?;
        d.set_item("cmb", m(t.cmb_depth))?;
        d.set_item("iocb", m(t.iocb_depth))?;
        Ok(d)
    }

    /// The arrivals of ``phases`` for each query ``k``: a source at
    /// ``source_depth[k]`` and a receiver at ``receiver_depth[k]`` (m),
    /// ``distance[k]`` apart (m along the model's surface). A dict of
    /// ``index`` (the query, int64), ``phase``, ``time`` (s),
    /// ``ray_parameter`` (s/m at the surface), ``takeoff_angle``,
    /// ``incidence_angle`` (degrees), ``purist_distance`` (m) and
    /// ``purist_name``, by query and then by time, and ``skipped``: a list
    /// of (phase, reason) for phases the model cannot have.
    #[pyo3(signature = (source_depth, distance, receiver_depth, phases, _debug_input_addresses=false))]
    fn travel_times<'py>(
        &self,
        py: Python<'py>,
        source_depth: &Bound<'py, PyAny>,
        distance: &Bound<'py, PyAny>,
        receiver_depth: &Bound<'py, PyAny>,
        phases: Vec<String>,
        _debug_input_addresses: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (source_depth, distance, receiver_depth) = (
            array_arg::<f64, Ix1>(source_depth, "source_depth")?,
            array_arg::<f64, Ix1>(distance, "distance")?,
            array_arg::<f64, Ix1>(receiver_depth, "receiver_depth")?,
        );
        let mut a = Addresses::new(_debug_input_addresses);
        let sd = a.view(&source_depth, "source_depth")?;
        let d = a.view(&distance, "distance")?;
        let rd = a.view(&receiver_depth, "receiver_depth")?;
        let n = sd.len();
        if d.len() != n || rd.len() != n {
            return Err(value_error(format!(
                "source_depth, distance and receiver_depth must have the same length, not \
                 {n}, {} and {}",
                d.len(),
                rd.len()
            )));
        }
        crate::common::limit("queries", n, MAX_QUERIES)?;
        let model = Arc::clone(&self.0);
        let radius = m(model.radius());
        for k in 0..n {
            check_distance(d[k], "distance", k)?;
            check_depth(sd[k], radius, "source_depth", k)?;
            check_depth(rd[k], radius, "receiver_depth", k)?;
        }
        let (tt, numbers) = detach(py, || {
            let query = |k: usize| Query {
                source_depth: km(sd[k]),
                receiver_depth: km(rd[k]),
                distance: degrees(d[k], radius),
            };
            seis_taup::travel_times_by(&model, n, query, &phases).map(|tt| {
                let numbers = numbers(&tt, |p| p / radius, |d| d * radius);
                (tt, numbers)
            })
        })?
        .map_err(error)?;
        let out = columns(py, &tt, numbers)?;
        a.attach(&out)?;
        Ok(out)
    }

    /// ``travel_times`` in TauP's units, for one query: source and
    /// receiver depths in km, distance in degrees; ray parameters in s/rad
    /// and purist distances in radians.
    fn travel_times_taup<'py>(
        &self,
        py: Python<'py>,
        source_depth: f64,
        distance: f64,
        receiver_depth: f64,
        phases: Vec<String>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let model = Arc::clone(&self.0);
        let (tt, numbers) = detach(py, || {
            seis_taup::travel_times(
                &model,
                &[source_depth],
                &[receiver_depth],
                &[distance],
                &phases,
            )
            .map(|tt| {
                let numbers = numbers(&tt, |p| p, |d| d);
                (tt, numbers)
            })
        })?
        .map_err(error)?;
        let out = columns(py, &tt, numbers)?;
        let index: Vec<i64> = tt.rows.iter().map(|r| r.ray_param_index as i64).collect();
        out.set_item("ray_param_index", index.into_pyarray(py))?;
        Ok(out)
    }

    /// The first arrival among ``phases`` at each ``distance`` (m along the
    /// model's surface) from sources at each ``source_depth`` (m), with the
    /// receiver at ``receiver_depth`` (m): a dict of ``time`` (s),
    /// ``ray_parameter`` (s/m at the surface), ``takeoff_angle`` and
    /// ``incidence_angle`` (degrees), arrays of shape
    /// ``(len(distance), len(source_depth))``, NaN where none arrives.
    #[pyo3(signature = (distance, source_depth, receiver_depth, phases, _debug_input_addresses=false))]
    fn first_arrivals<'py>(
        &self,
        py: Python<'py>,
        distance: &Bound<'py, PyAny>,
        source_depth: &Bound<'py, PyAny>,
        receiver_depth: f64,
        phases: Vec<String>,
        _debug_input_addresses: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (distance, source_depth) = (
            array_arg::<f64, Ix1>(distance, "distance")?,
            array_arg::<f64, Ix1>(source_depth, "source_depth")?,
        );
        let mut a = Addresses::new(_debug_input_addresses);
        let d = a.view(&distance, "distance")?;
        let sd = a.view(&source_depth, "source_depth")?;
        let size = d.len().saturating_mul(sd.len());
        crate::common::limit("nodes", size, MAX_QUERIES)?;
        let model = Arc::clone(&self.0);
        let radius = m(model.radius());
        for (k, &x) in d.iter().enumerate() {
            check_distance(x, "distance", k)?;
        }
        for (k, &z) in sd.iter().enumerate() {
            check_depth(z, radius, "source_depth", k)?;
        }
        if !(receiver_depth.is_finite() && (0.0..radius).contains(&receiver_depth)) {
            return Err(value_error(format!(
                "receiver_depth must be at least 0 and less than the model's radius \
                 ({radius} m), not {receiver_depth}"
            )));
        }
        let (nx, nz) = (d.len(), sd.len());
        let first = detach(py, || {
            seis_taup::first_arrivals_by(
                &model,
                (nx, |i| degrees(d[i], radius)),
                (nz, |j| km(sd[j])),
                km(receiver_depth),
                &phases,
            )
            .map(|mut f| {
                f.ray_param.iter_mut().for_each(|p| *p /= radius);
                f
            })
        })?
        .map_err(error)?;
        let table = |v: Vec<f64>| ndarray::Array2::from_shape_vec((nx, nz), v).map_err(value_error);
        let c = Columns::new(py);
        c.put_array("time", table(first.time)?)?;
        c.put_array("ray_parameter", table(first.ray_param)?)?;
        c.put_array("takeoff_angle", table(first.takeoff_angle)?)?;
        c.put_array("incidence_angle", table(first.incident_angle)?)?;
        let out = c.into_dict();
        out.set_item("skipped", skipped(py, &first.skipped)?)?;
        a.attach(&out)?;
        Ok(out)
    }
}

/// ``ValueError`` for a distance (m) that is not finite.
fn check_distance(x: f64, name: &str, k: usize) -> PyResult<()> {
    if !x.is_finite() {
        return Err(value_error(format!("{name}[{k}] must be finite, not {x}")));
    }
    Ok(())
}

/// ``ValueError`` for a depth (m) that is not finite or not in
/// [0, radius).
fn check_depth(z: f64, radius: f64, name: &str, k: usize) -> PyResult<()> {
    if !(z.is_finite() && (0.0..radius).contains(&z)) {
        return Err(value_error(format!(
            "{name}[{k}] must be at least 0 and less than the model's radius ({radius} m), \
             not {z}"
        )));
    }
    Ok(())
}

/// The numeric columns of arrivals, made without the GIL: ``index``,
/// then ``time``, ``ray_parameter``, ``takeoff_angle``,
/// ``incidence_angle`` and ``purist_distance`` with ray parameters and
/// distances converted by `ray_param` and `dist`.
struct Numbers {
    index: Vec<i64>,
    floats: [(&'static str, Vec<f64>); 5],
}

fn numbers(tt: &TravelTimes, ray_param: impl Fn(f64) -> f64, dist: impl Fn(f64) -> f64) -> Numbers {
    let rows = &tt.rows;
    let col = |f: &dyn Fn(&seis_taup::Row) -> f64| rows.iter().map(f).collect::<Vec<_>>();
    Numbers {
        index: rows.iter().map(|r| r.index as i64).collect(),
        floats: [
            ("time", col(&|r| r.time)),
            ("ray_parameter", col(&|r| ray_param(r.ray_param))),
            ("takeoff_angle", col(&|r| r.takeoff_angle)),
            ("incidence_angle", col(&|r| r.incident_angle)),
            ("purist_distance", col(&|r| dist(r.purist_dist))),
        ],
    }
}

fn skipped<'py>(py: Python<'py>, items: &[(String, String)]) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for (name, reason) in items {
        out.append((name, reason))?;
    }
    Ok(out)
}

fn columns<'py>(
    py: Python<'py>,
    tt: &TravelTimes,
    numbers: Numbers,
) -> PyResult<Bound<'py, PyDict>> {
    let rows = &tt.rows;
    let c = Columns::new(py);
    c.put("index", numbers.index)?;
    let phase: Vec<&str> = rows.iter().map(|r| tt.names[r.phase].as_str()).collect();
    c.put_str("phase", &phase)?;
    for (name, values) in numbers.floats {
        c.put(name, values)?;
    }
    let purist: Vec<&str> = rows
        .iter()
        .map(|r| tt.purist_names[r.purist_name].as_str())
        .collect();
    c.put_str("purist_name", &purist)?;
    let out = c.into_dict();
    out.set_item("skipped", skipped(py, &tt.skipped)?)?;
    Ok(out)
}

fn profile_dict<'py>(py: Python<'py>, p: Profile) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let to_m = |v: Vec<f64>| v.into_iter().map(m).collect::<Vec<_>>();
    d.set_item("depth", to_m(p.depth).into_pyarray(py))?;
    d.set_item("vp", to_m(p.vp).into_pyarray(py))?;
    d.set_item("vs", to_m(p.vs).into_pyarray(py))?;
    if let Some(rho) = p.density {
        // (g/cm³ to kg/m³, the same factor as km to m)
        d.set_item("density", to_m(rho).into_pyarray(py))?;
    }
    if let Some(q) = p.qp {
        d.set_item("qp", q.into_pyarray(py))?;
    }
    if let Some(q) = p.qs {
        d.set_item("qs", q.into_pyarray(py))?;
    }
    d.set_item("moho", p.moho.map(m))?;
    d.set_item("cmb", p.cmb.map(m))?;
    d.set_item("iocb", p.iocb.map(m))?;
    Ok(d)
}

/// The points of a ``.nd`` file in SI units: a dict of ``depth`` (m),
/// ``vp``, ``vs`` (m/s), ``density`` (kg/m³), ``qp``, ``qs`` (the columns
/// the file has) and ``moho``, ``cmb``, ``iocb`` (m, None where the file
/// does not name them).
#[pyfunction]
fn parse_nd<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = py.detach(|| seis_taup::parse_nd(text)).map_err(error)?;
    profile_dict(py, p)
}

/// The points of a ``.tvel`` file in SI units, as ``parse_nd`` (no names).
#[pyfunction]
fn parse_tvel<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = py.detach(|| seis_taup::parse_tvel(text)).map_err(error)?;
    profile_dict(py, p)
}

/// TauP's phase list with its groups (``ttp``, ``tts``, ``ttp+``,
/// ``tts+``, ``ttbasic``, ``ttall``) expanded, without repeats, sorted.
#[pyfunction]
fn phase_names(names: Vec<String>) -> Vec<String> {
    seis_taup::phase_names(&names)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyModel>()?;
    functions!(m; parse_nd, parse_tvel, phase_names);
    let names: Vec<&str> = seis_taup::BUILTIN.iter().map(|b| b.0).collect();
    m.add("BUILTIN", names)?;
    let defaults = PyDict::new(m.py());
    defaults.set_item("phases", vec!["ttall"])?;
    defaults.set_item("velocity_model", "iasp91")?;
    let grid_phases = PyDict::new(m.py());
    grid_phases.set_item("P", vec!["ttp"])?;
    grid_phases.set_item("S", vec!["tts"])?;
    defaults.set_item("grid_phases", grid_phases)?;
    defaults.set_item("grid_spacing", 1000.0)?;
    defaults.set_item("max_distance", 300_000.0)?;
    defaults.set_item("max_depth", 100_000.0)?;
    defaults.set_item("receiver_depth", 0.0)?;
    m.add("DEFAULTS", defaults)?;
    // The largest inputs of a call (``seis.taup.LIMITS``).
    let limits = PyDict::new(m.py());
    limits.set_item("max_queries", MAX_QUERIES)?;
    limits.set_item("max_slowness_layers", seis_taup::slowness::MAX_LAYERS)?;
    m.add("LIMITS", limits)?;
    Ok(())
}
