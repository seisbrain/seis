//! Bindings of the Green's-function store's numerics
//! (``seis._seis.greens``, crate ``seis-greens``).
//!
//! ``wholespace`` computes the basis traces of a homogeneous whole space;
//! ``corners`` the interpolation nodes and weights of points on a layered
//! grid; ``stf_weights`` the convolution weights of a source time
//! function; ``synthesize`` the seismograms of source-receiver pairs from
//! the gathered node traces; ``interpolate`` the basis traces at one
//! point. Arrays are read as views without a copy; outputs are Rust
//! arrays moved into numpy. Work that scales runs without the GIL on
//! seis's pool, and results do not depend on the number of threads.

use ndarray::{Array2, Array3};
use numpy::{Ix1, Ix2, Ix3, PyReadonlyArray};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use seis_greens::basis::{COMPONENTS, N_SLOTS, from_rtp, slot};
use seis_greens::interp::{Method, check_axis, corners as node_corners};
use seis_greens::stf::Stf;
use seis_greens::synth::{self, Corner, Group, NodeSet, Pair, Quantity, Radiator, Source, Term};
use seis_greens::wholespace::{Grid, Medium, compute as wholespace_compute};

use crate::common::{
    Addresses, Columns, MAX_ROWS, array_arg, detach, functions, limit, slice, value_error, view,
};

type F64x1<'py> = PyReadonlyArray<'py, f64, Ix1>;
type F64x2<'py> = PyReadonlyArray<'py, f64, Ix2>;
type I64x1<'py> = PyReadonlyArray<'py, i64, Ix1>;
type I64x2<'py> = PyReadonlyArray<'py, i64, Ix2>;

fn slots_of(components: &[String]) -> PyResult<Vec<usize>> {
    components
        .iter()
        .map(|c| {
            slot(c).ok_or_else(|| {
                value_error(format!(
                    "unknown component {c:?}; the components are {}",
                    COMPONENTS.join(", ")
                ))
            })
        })
        .collect()
}

/// The basis traces of a whole space (see ``seis_greens::wholespace``):
/// a dict of ``data`` (source depth, receiver depth, distance, component,
/// time), ``t0`` (source depth, receiver depth, distance) and ``static``
/// (source depth, receiver depth, distance, component), float64.
#[pyfunction]
#[pyo3(signature = (vp, vs, density, source_depths, receiver_depths, distances, components, dt, n=None, lead=None, _debug_input_addresses=false))]
#[allow(clippy::too_many_arguments)]
fn wholespace<'py>(
    py: Python<'py>,
    vp: f64,
    vs: f64,
    density: f64,
    source_depths: F64x1<'py>,
    receiver_depths: F64x1<'py>,
    distances: F64x1<'py>,
    components: Vec<String>,
    dt: f64,
    n: Option<usize>,
    lead: Option<f64>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let slots = slots_of(&components)?;
    let mut a = Addresses::new(_debug_input_addresses);
    let sd = slice(a.view(&source_depths, "source_depths")?, "source_depths")?;
    let rd = slice(
        a.view(&receiver_depths, "receiver_depths")?,
        "receiver_depths",
    )?;
    let d = slice(a.view(&distances, "distances")?, "distances")?;
    let medium = Medium { vp, vs, density };
    let grid = Grid {
        source_depths: &sd,
        receiver_depths: &rd,
        distances: &d,
        slots: &slots,
        dt,
        n,
        lead,
    };
    let out = detach(py, || wholespace_compute(&medium, &grid))?.map_err(value_error)?;
    let c = Columns::new(py);
    c.put_array("data", out.data)?;
    c.put_array("t0", out.t0)?;
    c.put_array("static", out.statics)?;
    let out = c.into_dict();
    a.attach(&out)?;
    Ok(out)
}

/// The interpolation nodes of ``points`` (n, 3: source depth, receiver
/// depth, distance) on a grid: a dict of ``index`` (n, 8, 3, int64, an
/// index into each axis), ``weight`` (n, 8) and ``count`` (n, int64, the
/// corners used; the rest have weight 0).
#[pyfunction]
#[pyo3(signature = (source_depths, receiver_depths, distances, points, method))]
fn corners<'py>(
    py: Python<'py>,
    source_depths: F64x1<'py>,
    receiver_depths: F64x1<'py>,
    distances: F64x1<'py>,
    points: F64x2<'py>,
    method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let method = Method::from_name(method).map_err(value_error)?;
    let mut a = Addresses::new(false);
    let axes = [
        slice(a.view(&source_depths, "source_depths")?, "source_depths")?,
        slice(
            a.view(&receiver_depths, "receiver_depths")?,
            "receiver_depths",
        )?,
        slice(a.view(&distances, "distances")?, "distances")?,
    ];
    let p = a.view(&points, "points")?;
    if p.ncols() != 3 {
        return Err(value_error("points: must have 3 columns"));
    }
    for (x, name) in axes.iter().zip(seis_greens::interp::AXES) {
        check_axis(x, name).map_err(value_error)?;
    }
    let n = limit("the number of points", p.nrows(), MAX_ROWS)?;
    let found = py
        .detach(|| {
            (0..n)
                .map(|i| {
                    node_corners(
                        [&axes[0], &axes[1], &axes[2]],
                        [p[[i, 0]], p[[i, 1]], p[[i, 2]]],
                        method,
                    )
                })
                .collect::<seis_greens::Result<Vec<_>>>()
        })
        .map_err(value_error)?;
    let mut index = Array3::<i64>::zeros((n, 8, 3));
    let mut weight = Array2::<f64>::zeros((n, 8));
    let mut count = Vec::with_capacity(n);
    for (i, c) in found.iter().enumerate() {
        for k in 0..c.count {
            for j in 0..3 {
                index[[i, k, j]] = c.index[k][j] as i64;
            }
            weight[[i, k]] = c.weight[k];
        }
        count.push(c.count as i64);
    }
    let out = Columns::new(py);
    out.put_array("index", index)?;
    out.put_array("weight", weight)?;
    out.put("count", count)?;
    Ok(out.into_dict())
}

/// The convolution weights of a source time function on a grid of
/// interval ``dt``: ``kind`` is ``"step"``, ``"triangle"``, ``"boxcar"``
/// or ``"brune"`` (with ``duration``), ``"rate"`` (a moment rate of unit
/// area) or ``"history"`` (a force history), the last two with ``values``
/// sampled at ``sampling_rate``. ``quantity`` is what they give:
/// ``"displacement"``, or ``"velocity"`` or ``"acceleration"``, whose
/// weights start one lag earlier and end one later.
#[pyfunction]
#[pyo3(signature = (kind, dt, duration=None, values=None, sampling_rate=None, quantity="displacement"))]
fn stf_weights<'py>(
    py: Python<'py>,
    kind: &str,
    dt: f64,
    duration: Option<f64>,
    values: Option<F64x1<'py>>,
    sampling_rate: Option<f64>,
    quantity: &str,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    let order = Quantity::from_name(quantity)
        .map_err(value_error)?
        .derivative();
    let need_duration = || duration.ok_or_else(|| value_error(format!("{kind}: needs a duration")));
    let series = || -> PyResult<(Vec<f64>, f64)> {
        let v = values
            .as_ref()
            .ok_or_else(|| value_error(format!("{kind}: needs values")))?;
        let sr =
            sampling_rate.ok_or_else(|| value_error(format!("{kind}: needs a sampling rate")))?;
        Ok((slice(view(v, "values")?, "values")?.into_owned(), 1.0 / sr))
    };
    let stf = match kind {
        "step" => Stf::Step,
        "triangle" => Stf::Triangle(need_duration()?),
        "boxcar" => Stf::Boxcar(need_duration()?),
        "brune" => Stf::Brune(need_duration()?),
        "rate" => {
            let (values, dt) = series()?;
            Stf::Rate { values, dt }
        }
        "history" => {
            let (values, dt) = series()?;
            Stf::History { values, dt }
        }
        _ => {
            return Err(value_error(format!(
                "unknown source time function {kind:?}"
            )));
        }
    };
    let w = py.detach(|| stf.weights(dt, order)).map_err(value_error)?;
    Ok(numpy::IntoPyArray::into_pyarray(w, py))
}

/// The arrays of one node set, borrowed.
struct SetArrays<'py> {
    data: PyReadonlyArray<'py, f32, Ix3>,
    t0: F64x1<'py>,
    statics: PyReadonlyArray<'py, f32, Ix2>,
    slots: I64x1<'py>,
    dt: f64,
}

fn set_arrays<'py>(sets: &Bound<'py, PyList>) -> PyResult<Vec<SetArrays<'py>>> {
    sets.iter()
        .enumerate()
        .map(|(i, s)| {
            let t = s
                .cast::<PyTuple>()
                .map_err(|_| value_error(format!("sets[{i}]: must be a tuple")))?;
            if t.len() != 5 {
                return Err(value_error(format!(
                    "sets[{i}]: must be (data, t0, static, slots, dt)"
                )));
            }
            let name = |n: &str| format!("sets[{i}].{n}");
            Ok(SetArrays {
                data: array_arg(&t.get_item(0)?, &name("data"))?,
                t0: array_arg(&t.get_item(1)?, &name("t0"))?,
                statics: array_arg(&t.get_item(2)?, &name("static"))?,
                slots: array_arg(&t.get_item(3)?, &name("slots"))?,
                dt: t.get_item(4)?.extract()?,
            })
        })
        .collect()
}

fn node_sets<'a>(arrays: &'a [SetArrays<'_>], a: &mut Addresses) -> PyResult<Vec<NodeSet<'a>>> {
    arrays
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let slots = slice(view(&s.slots, "slots")?, "slots")?
                .iter()
                .map(|&v| {
                    usize::try_from(v)
                        .ok()
                        .filter(|&v| v < N_SLOTS)
                        .ok_or_else(|| value_error(format!("sets[{i}].slots: unknown slot {v}")))
                })
                .collect::<PyResult<Vec<_>>>()?;
            let data = a.view(&s.data, &format!("sets[{i}].data"))?;
            let t0 = a.view(&s.t0, &format!("sets[{i}].t0"))?;
            // Whole traces are copied, and all of them at another interval:
            // a broadcast array must not claim more than memory holds.
            let name = |what: &str| format!("the number of {what} of sets[{i}].data");
            limit(&name("nodes"), t0.len(), MAX_ROWS)?;
            limit(&name("samples per trace"), data.dim().2, MAX_ROWS)?;
            if !data.is_standard_layout() {
                limit(&name("samples"), data.len(), synth::MAX_SAMPLES)?;
            }
            Ok(NodeSet {
                data,
                t0,
                statics: a.view(&s.statics, &format!("sets[{i}].static"))?,
                slots,
                dt: s.dt,
            })
        })
        .collect()
}

/// Ranges from offsets (``offsets[i]..offsets[i + 1]``), checked against
/// `len`.
fn ranges(offsets: &[i64], len: usize, name: &str) -> PyResult<Vec<std::ops::Range<usize>>> {
    let bad = || value_error(format!("{name}: must increase from 0 to {len}"));
    if offsets.first() != Some(&0) || offsets.last().map(|&v| v as usize) != Some(len) {
        return Err(bad());
    }
    offsets
        .windows(2)
        .map(|w| {
            if w[1] < w[0] {
                Err(bad())
            } else {
                Ok(w[0] as usize..w[1] as usize)
            }
        })
        .collect()
}

fn corner_rows(
    set: ndarray::ArrayView2<'_, i64>,
    node: ndarray::ArrayView2<'_, i64>,
    weight: ndarray::ArrayView2<'_, f64>,
) -> PyResult<Vec<Vec<Corner>>> {
    if set.dim() != node.dim() || set.dim() != weight.dim() {
        return Err(value_error(
            "corner_set, corner_node and corner_weight must have one shape",
        ));
    }
    limit("the number of corners", set.len(), synth::MAX_SAMPLES)?;
    Ok((0..set.nrows())
        .map(|i| {
            (0..set.ncols())
                .filter(|&k| set[[i, k]] >= 0 && node[[i, k]] >= 0)
                .map(|k| Corner {
                    set: set[[i, k]] as usize,
                    node: node[[i, k]] as usize,
                    weight: weight[[i, k]],
                })
                .collect()
        })
        .collect())
}

/// The seismograms of groups of source-receiver pairs (see
/// ``seis_greens::synth``). ``sets`` is a list of ``(data float32 (node,
/// component, time), t0, static float32 (node, component), slots int64,
/// dt)``; source ``s`` has the terms ``source_offsets[s]`` to
/// ``source_offsets[s + 1]``; term ``i`` is a moment tensor (``term_kind``
/// 0; ``term_vector[i]`` in QuakeML's r, t, p order Mrr, Mtt, Mpp, Mrt,
/// Mrp, Mtp) or a force (1; east, north, up in the first three), with the
/// weights ``term_weights[term_offsets[i]:term_offsets[i + 1]]``; pair ``p`` has
/// the corners of row ``p`` (a negative set ends them); group ``g`` sums
/// the pairs ``group_offsets[g]`` to ``group_offsets[g + 1]``, rotated to
/// Z, R, T for ``group_rotate[g]`` (NaN: Z, N, E) from ``group_start[g]``
/// (NaN: the earliest pair). Returns a dict of ``data`` (group, 3, the
/// longest output; shorter ones extended with their last value),
/// ``start``, ``n`` (int64) and ``last`` (group, 3).
#[pyfunction]
#[pyo3(signature = (
    sets, source_offsets, term_kind, term_vector, term_offsets, term_weights,
    pair_source, pair_origin, pair_azimuth, pair_back_azimuth,
    corner_set, corner_node, corner_weight,
    group_offsets, group_rotate, group_start, dt, quantity, n=None,
    _debug_input_addresses=false,
))]
#[allow(clippy::too_many_arguments)]
fn synthesize<'py>(
    py: Python<'py>,
    sets: &Bound<'py, PyList>,
    source_offsets: I64x1<'py>,
    term_kind: I64x1<'py>,
    term_vector: F64x2<'py>,
    term_offsets: I64x1<'py>,
    term_weights: F64x1<'py>,
    pair_source: I64x1<'py>,
    pair_origin: F64x1<'py>,
    pair_azimuth: F64x1<'py>,
    pair_back_azimuth: F64x1<'py>,
    corner_set: I64x2<'py>,
    corner_node: I64x2<'py>,
    corner_weight: F64x2<'py>,
    group_offsets: I64x1<'py>,
    group_rotate: F64x1<'py>,
    group_start: F64x1<'py>,
    dt: f64,
    quantity: &str,
    n: Option<usize>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let quantity = Quantity::from_name(quantity).map_err(value_error)?;
    let mut a = Addresses::new(_debug_input_addresses);
    let arrays = set_arrays(sets)?;
    let node_sets = node_sets(&arrays, &mut a)?;
    let kinds = view(&term_kind, "term_kind")?;
    let vectors = view(&term_vector, "term_vector")?;
    let weights = view(&term_weights, "term_weights")?;
    let term_offsets = view(&term_offsets, "term_offsets")?;
    let source_offsets = view(&source_offsets, "source_offsets")?;
    let ps = view(&pair_source, "pair_source")?;
    let po = view(&pair_origin, "pair_origin")?;
    let pa = view(&pair_azimuth, "pair_azimuth")?;
    let pb = view(&pair_back_azimuth, "pair_back_azimuth")?;
    let corner_set = view(&corner_set, "corner_set")?;
    let corner_node = view(&corner_node, "corner_node")?;
    let corner_weight = view(&corner_weight, "corner_weight")?;
    let rotate = view(&group_rotate, "group_rotate")?;
    let start = view(&group_start, "group_start")?;
    let group_offsets = view(&group_offsets, "group_offsets")?;
    // Everything from here on is input-sized: without the GIL.
    let (outputs, data, last) = detach(py, || -> PyResult<_> {
        if vectors.dim() != (kinds.len(), 6) {
            return Err(value_error(
                "term_vector: must have one row of 6 per term (term_kind)",
            ));
        }
        limit("the number of terms", kinds.len(), MAX_ROWS)?;
        let weights = slice(weights, "term_weights")?;
        let term_offsets = slice(term_offsets, "term_offsets")?;
        let term_ranges = ranges(&term_offsets, weights.len(), "term_offsets")?;
        if term_ranges.len() != kinds.len() {
            return Err(value_error(
                "term_offsets: must have one more entry than terms",
            ));
        }
        let terms = (0..kinds.len())
            .map(|i| {
                let row = vectors.row(i);
                let radiator = match kinds[i] {
                    0 => Radiator::Moment(from_rtp(&std::array::from_fn(|k| row[k]))),
                    1 => Radiator::Force([row[0], row[1], row[2]]),
                    k => return Err(value_error(format!("unknown term kind {k}"))),
                };
                Ok(Term {
                    radiator,
                    weights: weights[term_ranges[i].clone()].to_vec(),
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let source_offsets = slice(source_offsets, "source_offsets")?;
        let sources: Vec<Source> = ranges(&source_offsets, terms.len(), "source_offsets")?
            .into_iter()
            .map(|r| Source {
                terms: terms[r].to_vec(),
            })
            .collect();
        let np = limit("the number of pairs", ps.len(), MAX_ROWS)?;
        if po.len() != np || pa.len() != np || pb.len() != np || corner_set.nrows() != np {
            return Err(value_error("the pair arrays must have one length"));
        }
        let rows = corner_rows(corner_set, corner_node, corner_weight)?;
        let pairs = rows
            .into_iter()
            .enumerate()
            .map(|(i, corners)| {
                Ok(Pair {
                    source: usize::try_from(ps[i]).map_err(|_| value_error("pair_source < 0"))?,
                    origin: po[i],
                    azimuth: pa[i],
                    back_azimuth: pb[i],
                    corners,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let group_offsets = slice(group_offsets, "group_offsets")?;
        let group_ranges = ranges(&group_offsets, np, "group_offsets")?;
        if rotate.len() != group_ranges.len() || start.len() != group_ranges.len() {
            return Err(value_error(
                "group_rotate and group_start need one value per group",
            ));
        }
        let groups: Vec<Group> = group_ranges
            .into_iter()
            .enumerate()
            .map(|(g, r)| Group {
                pairs: r.collect(),
                rotate: (!rotate[g].is_nan()).then_some(rotate[g]),
                start: (!start[g].is_nan()).then_some(start[g]),
            })
            .collect();
        let outputs = synth::synthesize(&node_sets, &sources, &pairs, &groups, dt, quantity, n)
            .map_err(value_error)?;
        // One array, every output as long as the longest (extended with
        // its final values).
        let longest = outputs.iter().map(|o| o.data[0].len()).max().unwrap_or(0);
        if (outputs.len() * 3)
            .checked_mul(longest)
            .is_none_or(|v| v > synth::MAX_SAMPLES)
        {
            return Err(value_error(format!(
                "the outputs would hold more than {} samples",
                synth::MAX_SAMPLES
            )));
        }
        let mut data = Array3::<f64>::zeros((outputs.len(), 3, longest));
        let mut last = Array2::<f64>::zeros((outputs.len(), 3));
        for (g, o) in outputs.iter().enumerate() {
            for c in 0..3 {
                let len = o.data[c].len();
                for k in 0..longest {
                    data[[g, c, k]] = if k < len { o.data[c][k] } else { o.last[c] };
                }
                last[[g, c]] = o.last[c];
            }
        }
        Ok((outputs, data, last))
    })??;
    let c = Columns::new(py);
    c.put_array("data", data)?;
    c.put("start", outputs.iter().map(|o| o.start).collect::<Vec<_>>())?;
    c.put(
        "n",
        outputs
            .iter()
            .map(|o| o.data[0].len() as i64)
            .collect::<Vec<_>>(),
    )?;
    c.put_array("last", last)?;
    let out = c.into_dict();
    a.attach(&out)?;
    Ok(out)
}

/// The basis traces at one point: the weighted sum of the corners' traces
/// (``corner_set``, ``corner_node``, ``corner_weight``, one per corner)
/// at interval ``dt``. Returns a dict of ``t0`` (float), ``slots`` (int64,
/// the slots every corner has), ``data`` (slot, time) and ``static``.
#[pyfunction]
#[pyo3(signature = (sets, corner_set, corner_node, corner_weight, dt))]
fn interpolate<'py>(
    py: Python<'py>,
    sets: &Bound<'py, PyList>,
    corner_set: I64x2<'py>,
    corner_node: I64x2<'py>,
    corner_weight: F64x2<'py>,
    dt: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let mut a = Addresses::new(false);
    let arrays = set_arrays(sets)?;
    let node_sets = node_sets(&arrays, &mut a)?;
    let rows = corner_rows(
        view(&corner_set, "corner_set")?,
        view(&corner_node, "corner_node")?,
        view(&corner_weight, "corner_weight")?,
    )?;
    let [corners] = rows.as_slice() else {
        return Err(value_error("interpolate takes one row of corners"));
    };
    let got = detach(py, || synth::interpolate(&node_sets, corners, dt))?.map_err(value_error)?;
    let present: Vec<usize> = (0..N_SLOTS).filter(|&s| got.traces[s].is_some()).collect();
    let len = present
        .first()
        .and_then(|&s| got.traces[s].as_ref())
        .map_or(0, Vec::len);
    let mut data = Array2::<f64>::zeros((present.len(), len));
    for (i, &s) in present.iter().enumerate() {
        if let Some(t) = &got.traces[s] {
            for (k, x) in t.iter().enumerate() {
                data[[i, k]] = *x;
            }
        }
    }
    let c = Columns::new(py);
    c.put_value("t0", got.t0)?;
    c.put(
        "slots",
        present.iter().map(|&s| s as i64).collect::<Vec<_>>(),
    )?;
    c.put_array("data", data)?;
    c.put(
        "static",
        present.iter().map(|&s| got.statics[s]).collect::<Vec<_>>(),
    )?;
    Ok(c.into_dict())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; wholespace, corners, stf_weights, synthesize, interpolate);
    m.add("COMPONENTS", COMPONENTS.to_vec())?;
    m.add("MAX_SAMPLES", synth::MAX_SAMPLES)?;
    Ok(())
}
