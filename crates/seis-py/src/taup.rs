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
use seis_taup::{Model, Paths, Profile, Query, SplitDepths, TaupError, TravelTimes};

use crate::common::units::{km, m};
use crate::common::{
    Addresses, Columns, Text, Unlocked, array_arg, detach, detach_with, functions, value_error,
};

/// Largest number of queries of one call.
const MAX_QUERIES: usize = 1 << 26;
/// Largest number of path or pierce points of one call.
const MAX_POINTS: usize = 1 << 21;

/// Degrees of an arc of `metres` on a sphere of `radius_m` (as
/// ``numpy.degrees``).
fn degrees(metres: f64, radius_m: f64) -> f64 {
    metres / radius_m * (180.0 / PI)
}

fn error(e: TaupError) -> PyErr {
    match e {
        // (the limit of the whole result, whatever earlier calls made)
        TaupError::TooManyPoints(_) => value_error(TaupError::TooManyPoints(MAX_POINTS)),
        e => value_error(e),
    }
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
        let model = Arc::clone(&self.0);
        let radius = m(model.radius());
        let n = check_queries(&sd, &d, &rd, radius)?;
        let (tt, numbers) = detach_with(py, |u| {
            let query = |k: usize| Query {
                source_depth: km(sd[k]),
                receiver_depth: km(rd[k]),
                distance: degrees(d[k], radius),
            };
            seis_taup::travel_times_by(&model, n, query, &phases).map(|tt| {
                let numbers = numbers(u, &tt, |p| p / radius, |d| d * radius);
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
        let (tt, numbers) = detach_with(py, |u| {
            seis_taup::travel_times(
                &model,
                &[source_depth],
                &[receiver_depth],
                &[distance],
                &phases,
            )
            .map(|tt| {
                let numbers = numbers(u, &tt, |p| p, |d| d);
                (tt, numbers)
            })
        })?
        .map_err(error)?;
        let out = columns(py, &tt, numbers)?;
        let index: Vec<i64> = tt.rows.iter().map(|r| r.ray_param_index as i64).collect();
        out.set_item("ray_param_index", index.into_pyarray(py))?;
        Ok(out)
    }

    /// The ray paths of the arrivals of ``phases`` for each query ``k``
    /// (as ``travel_times``, ray parameters refined as ObsPy's
    /// ``get_ray_paths``): one row per point, from the source to the
    /// receiver. A dict of ``index`` (the query, int64), ``arrival`` (the
    /// arrival's number in the call, int64), ``phase``, ``purist_name``,
    /// ``ray_parameter`` (the arrival's, s/m), ``point_distance`` (m along
    /// the model's surface travelled from the source), ``point_depth`` (m)
    /// and ``point_time`` (s from the source), ``arrival_purist_distance`` (m, one
    /// per arrival) and ``skipped``.
    #[pyo3(signature = (source_depth, distance, receiver_depth, phases, _debug_input_addresses=false))]
    fn ray_paths<'py>(
        &self,
        py: Python<'py>,
        source_depth: &Bound<'py, PyAny>,
        distance: &Bound<'py, PyAny>,
        receiver_depth: &Bound<'py, PyAny>,
        phases: Vec<String>,
        _debug_input_addresses: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.points(
            py,
            (source_depth, distance, receiver_depth),
            phases,
            (None, 0),
            _debug_input_addresses,
        )
    }

    /// The pierce points of the arrivals of ``phases`` for each query
    /// ``k``: where each crosses a discontinuity of the model, the source
    /// or receiver depth, or one of ``extra_depths`` (m), turns, or ends a
    /// head or diffracted wave, as ObsPy's ``get_pierce_points``. The dict
    /// of ``ray_paths``; a point at one of the depths of its query
    /// (``source_depth``, ``receiver_depth``, ``extra_depths``) has that
    /// depth exactly (the first of them; depths within 1 mm of each other
    /// or of a discontinuity are one).
    /// ``points_before``: the points earlier calls made toward the limit
    /// ``LIMITS["max_points"]`` of one result.
    #[pyo3(signature = (source_depth, distance, receiver_depth, phases, extra_depths, points_before=0, _debug_input_addresses=false))]
    #[allow(clippy::too_many_arguments)]
    fn pierce_points<'py>(
        &self,
        py: Python<'py>,
        source_depth: &Bound<'py, PyAny>,
        distance: &Bound<'py, PyAny>,
        receiver_depth: &Bound<'py, PyAny>,
        phases: Vec<String>,
        extra_depths: &Bound<'py, PyAny>,
        points_before: usize,
        _debug_input_addresses: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.points(
            py,
            (source_depth, distance, receiver_depth),
            phases,
            (Some(extra_depths), points_before),
            _debug_input_addresses,
        )
    }

    /// ``ray_paths`` (``extra_depths`` None) or ``pierce_points`` in
    /// TauP's units for one query, for ``seis.taup.compat``: the columns
    /// of ``travel_times_taup`` per arrival, ``starts`` (int64: arrival
    /// ``i``'s points are rows ``starts[i]`` to ``starts[i + 1]``) and
    /// ``points``, a dict of ObsPy's ``p`` (s/rad), ``time`` (s),
    /// ``dist`` (rad) and ``depth`` (km).
    #[pyo3(signature = (source_depth, distance, receiver_depth, phases, extra_depths=None))]
    fn paths_taup<'py>(
        &self,
        py: Python<'py>,
        source_depth: f64,
        distance: f64,
        receiver_depth: f64,
        phases: Vec<String>,
        extra_depths: Option<Vec<f64>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let model = Arc::clone(&self.0);
        let paths = detach_with(py, |u| {
            let query = |_| Query {
                source_depth,
                receiver_depth,
                distance,
            };
            match &extra_depths {
                None => seis_taup::ray_paths_by(&model, 1, query, &phases, MAX_POINTS),
                Some(d) => seis_taup::pierce_points_by(&model, 1, query, &phases, d, MAX_POINTS),
            }
            .map(|p| {
                let numbers = numbers(u, &p.arrivals, |p| p, |d| d);
                (p, numbers)
            })
        })?
        .map_err(error)?;
        let (paths, numbers) = paths;
        let out = columns(py, &paths.arrivals, numbers)?;
        let rows = &paths.arrivals.rows;
        let index: Vec<i64> = rows.iter().map(|r| r.ray_param_index as i64).collect();
        out.set_item("ray_param_index", index.into_pyarray(py))?;
        let starts: Vec<i64> = paths.starts.iter().map(|&k| k as i64).collect();
        out.set_item("starts", starts.into_pyarray(py))?;
        let pts = &paths.points;
        let c = Columns::new(py);
        c.put("p", pts.iter().map(|x| x.ray_param).collect())?;
        c.put("time", pts.iter().map(|x| x.time).collect())?;
        c.put("dist", pts.iter().map(|x| x.dist).collect())?;
        c.put("depth", pts.iter().map(|x| x.depth).collect())?;
        out.set_item("points", c.into_dict())?;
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
                "receiver_depth: must be at least 0 and less than the model's radius \
                 ({radius} m), got {receiver_depth}"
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

impl PyModel {
    /// ``ray_paths`` (``extra_depths`` None) or ``pierce_points``, with
    /// the points made before.
    fn points<'py>(
        &self,
        py: Python<'py>,
        inputs: (&Bound<'py, PyAny>, &Bound<'py, PyAny>, &Bound<'py, PyAny>),
        phases: Vec<String>,
        (extra_depths, before): (Option<&Bound<'py, PyAny>>, usize),
        debug_addresses: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (source_depth, distance, receiver_depth) = (
            array_arg::<f64, Ix1>(inputs.0, "source_depth")?,
            array_arg::<f64, Ix1>(inputs.1, "distance")?,
            array_arg::<f64, Ix1>(inputs.2, "receiver_depth")?,
        );
        let extra = extra_depths
            .map(|e| array_arg::<f64, Ix1>(e, "extra_depths"))
            .transpose()?;
        let mut a = Addresses::new(debug_addresses);
        let sd = a.view(&source_depth, "source_depth")?;
        let d = a.view(&distance, "distance")?;
        let rd = a.view(&receiver_depth, "receiver_depth")?;
        let ed = match &extra {
            Some(e) => Some(a.view(e, "extra_depths")?),
            None => None,
        };
        let model = Arc::clone(&self.0);
        let radius = m(model.radius());
        let n = check_queries(&sd, &d, &rd, radius)?;
        if let Some(ed) = &ed {
            crate::common::limit("extra_depths", ed.len(), seis_taup::MAX_EXTRA_DEPTHS)?;
            for (k, &z) in ed.iter().enumerate() {
                check_depth(z, radius, "extra_depths", k)?;
            }
        }
        let (paths, rows, [phase, purist]) = detach_with(py, |u| {
            let query = |k: usize| Query {
                source_depth: km(sd[k]),
                receiver_depth: km(rd[k]),
                distance: degrees(d[k], radius),
            };
            // (at most MAX_EXTRA_DEPTHS, so searched in order below)
            let ed_km: Vec<f64> = ed.iter().flatten().map(|&z| km(z)).collect();
            let budget = MAX_POINTS.saturating_sub(before);
            let paths = if ed.is_some() {
                seis_taup::pierce_points_by(&model, n, query, &phases, &ed_km, budget)
            } else {
                seis_taup::ray_paths_by(&model, n, query, &phases, budget)
            }?;
            // (a point at a depth the query's model is split at has the
            // depth given for it: the source's, the receiver's or an extra
            // depth kept, as `split_depths` puts them; the points come by
            // query, so each query's depths are found once)
            let mut split: Option<(usize, SplitDepths)> = None;
            let rows = point_rows(&paths, radius, |k, depth| {
                if split.as_ref().is_none_or(|(at, _)| *at != k) {
                    let q = query(k);
                    let s = model.split_depths(q.source_depth, q.receiver_depth, &ed_km);
                    // (the query's model was split so: it cannot fail now)
                    split = Some((k, s.expect("the query was split before")));
                }
                let s = &split.as_ref().expect("set above").1;
                if depth == s.source {
                    sd[k]
                } else if depth == s.receiver {
                    rd[k]
                } else if let Some(i) = s.extra.iter().position(|&z| z == depth) {
                    ed.as_ref().map_or(depth, |e| e[s.kept[i]])
                } else {
                    m(depth)
                }
            });
            // (the points are in the rows now: free them before the text)
            let Paths {
                arrivals: tt,
                points,
                starts,
            } = paths;
            drop((points, starts));
            let row = |&r: &i64| &tt.rows[r as usize];
            let names = [
                u.text(rows.arrival.iter().map(|r| &tt.names[row(r).phase])),
                u.text(
                    rows.arrival
                        .iter()
                        .map(|r| &tt.purist_names[row(r).purist_name]),
                ),
            ];
            Ok::<_, TaupError>((tt, rows, names))
        })?
        .map_err(error)?;
        let tt = &paths;
        let c = Columns::new(py);
        c.put_text("phase", phase)?
            .put_text("purist_name", purist)?;
        c.put("index", rows.index)?;
        c.put("arrival", rows.arrival)?;
        c.put("ray_parameter", rows.ray_parameter)?;
        c.put("point_distance", rows.distance)?;
        c.put("point_depth", rows.depth)?;
        c.put("point_time", rows.time)?;
        let purist: Vec<f64> = tt.rows.iter().map(|r| r.purist_dist * radius).collect();
        c.put("arrival_purist_distance", purist)?;
        let out = c.into_dict();
        out.set_item("skipped", skipped(py, &tt.skipped)?)?;
        a.attach(&out)?;
        Ok(out)
    }
}

/// The columns of path or pierce points in SI units, one row per point,
/// made without the GIL; `arrival` is each point's row of the arrivals.
struct PointRows {
    index: Vec<i64>,
    arrival: Vec<i64>,
    ray_parameter: Vec<f64>,
    distance: Vec<f64>,
    depth: Vec<f64>,
    time: Vec<f64>,
}

/// The rows of `paths`, with distances in m on a sphere of `radius_m`
/// and depths in m by `depth_m(query, depth km)`.
fn point_rows(
    paths: &Paths,
    radius_m: f64,
    mut depth_m: impl FnMut(usize, f64) -> f64,
) -> PointRows {
    let n = paths.points.len();
    let mut out = PointRows {
        index: Vec::with_capacity(n),
        arrival: Vec::with_capacity(n),
        ray_parameter: Vec::with_capacity(n),
        distance: Vec::with_capacity(n),
        depth: Vec::with_capacity(n),
        time: Vec::with_capacity(n),
    };
    for (i, r) in paths.arrivals.rows.iter().enumerate() {
        for x in &paths.points[paths.starts[i]..paths.starts[i + 1]] {
            out.index.push(r.index as i64);
            out.arrival.push(i as i64);
            out.ray_parameter.push(r.ray_param / radius_m);
            out.distance.push(x.dist * radius_m);
            out.depth.push(depth_m(r.index, x.depth));
            out.time.push(x.time);
        }
    }
    out
}

/// The number of queries of the source depths `sd`, distances `d` and
/// receiver depths `rd` (m), checked: the same length, at most
/// `MAX_QUERIES`, finite distances and depths in the model of radius
/// `radius` (m).
fn check_queries(
    sd: &ArrayView1<'_, f64>,
    d: &ArrayView1<'_, f64>,
    rd: &ArrayView1<'_, f64>,
    radius: f64,
) -> PyResult<usize> {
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
    for k in 0..n {
        check_distance(d[k], "distance", k)?;
        check_depth(sd[k], radius, "source_depth", k)?;
        check_depth(rd[k], radius, "receiver_depth", k)?;
    }
    Ok(n)
}

/// ``ValueError`` for a distance (m) that is not finite.
fn check_distance(x: f64, name: &str, k: usize) -> PyResult<()> {
    if !x.is_finite() {
        return Err(value_error(format!("{name}[{k}]: must be finite, got {x}")));
    }
    Ok(())
}

/// ``ValueError`` for a depth (m) that is not finite or not in
/// [0, radius).
fn check_depth(z: f64, radius: f64, name: &str, k: usize) -> PyResult<()> {
    if !(z.is_finite() && (0.0..radius).contains(&z)) {
        return Err(value_error(format!(
            "{name}[{k}]: must be at least 0 and less than the model's radius ({radius} m), \
             got {z}"
        )));
    }
    Ok(())
}

/// The columns of arrivals, made without the GIL: ``index``, then
/// ``time``, ``ray_parameter``, ``takeoff_angle``, ``incidence_angle`` and
/// ``purist_distance`` with ray parameters and distances converted by
/// `ray_param` and `dist`, and the text of ``phase`` and ``purist_name``.
struct Numbers {
    index: Vec<i64>,
    floats: [(&'static str, Vec<f64>); 5],
    names: [Text; 2],
}

fn numbers(
    u: &Unlocked,
    tt: &TravelTimes,
    ray_param: impl Fn(f64) -> f64,
    dist: impl Fn(f64) -> f64,
) -> Numbers {
    let rows = &tt.rows;
    let col = |f: &dyn Fn(&seis_taup::Row) -> f64| rows.iter().map(f).collect::<Vec<_>>();
    Numbers {
        names: [
            u.text(rows.iter().map(|r| &tt.names[r.phase])),
            u.text(rows.iter().map(|r| &tt.purist_names[r.purist_name])),
        ],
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
    let [phase, purist] = numbers.names;
    let c = Columns::new(py);
    c.put("index", numbers.index)?;
    c.put_text("phase", phase)?;
    for (name, values) in numbers.floats {
        c.put(name, values)?;
    }
    c.put_text("purist_name", purist)?;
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
    limits.set_item("max_points", MAX_POINTS)?;
    limits.set_item("max_extra_depths", seis_taup::MAX_EXTRA_DEPTHS)?;
    limits.set_item("max_slowness_layers", seis_taup::slowness::MAX_LAYERS)?;
    m.add("LIMITS", limits)?;
    Ok(())
}
