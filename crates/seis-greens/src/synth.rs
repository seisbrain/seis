//! Synthetic seismograms from the basis traces of a layered store.
//!
//! The caller gathers the store's traces at the grid nodes around each
//! source-receiver pair into [`NodeSet`]s (one per block, at the block's
//! sampling interval) and names, per pair, the nodes and weights
//! ([`Pair::corners`], from [`crate::interp::corners`]). For each pair
//! the basis traces of its nodes are resampled to the output interval,
//! aligned on their first samples and summed with the weights (the first
//! sample's time `t0` is interpolated with the same weights), combined
//! for each source term (a moment tensor or a force, [`Term`]) at the
//! pair's azimuth, convolved with the term's source time function
//! weights (which give the displacement, velocity or acceleration), and
//! turned from Z, R, T into Z, N, E. The pairs of a [`Group`] (one
//! station's sources) are summed on one time grid and given as Z, N, E or
//! as Z, R, T for the group's back azimuth.
//!
//! Groups run in parallel; each sums its pairs in order, so the results
//! do not depend on the number of threads.

use ndarray::{Array3, ArrayView1, ArrayView2, ArrayView3};
use rayon::prelude::*;

use crate::basis::{COMPONENTS, Force, N_SLOTS, Tensor, Weights, force_weights, moment_weights};
use crate::basis::{ne_to_rt, rt_to_ne};
use crate::error::{Result, finite, invalid};
use crate::resample::{Extended, WHOLE, add_shifted, lead_needed, resample};
use crate::stf::first_lag;

/// The most samples of one output trace (bounds memory).
pub const MAX_SAMPLES: usize = 1 << 28;

/// The traces of some grid nodes of one block.
#[derive(Debug, Clone)]
pub struct NodeSet<'a> {
    /// Displacement: (node, component, time).
    pub data: ArrayView3<'a, f32>,
    /// Time of each node's first sample after the origin time (s).
    pub t0: ArrayView1<'a, f64>,
    /// The static value of each node and component.
    pub statics: ArrayView2<'a, f32>,
    /// The basis slot of each component ([`crate::basis::COMPONENTS`]).
    pub slots: Vec<usize>,
    /// Sampling interval (s).
    pub dt: f64,
}

/// A node of a pair and its weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Corner {
    /// The node set.
    pub set: usize,
    /// The node in the set.
    pub node: usize,
    /// The weight.
    pub weight: f64,
}

/// What a source radiates.
#[derive(Debug, Clone, PartialEq)]
pub enum Radiator {
    /// A moment tensor (N·m, x north, y east, z down).
    Moment(Tensor),
    /// A force direction (east, north, up); its size is in the weights.
    Force(Force),
}

/// One term of a source: a radiator and the convolution weights of its
/// time function on the output grid, those of the quantity asked for
/// ([`crate::stf::Stf::weights`] with [`Quantity::derivative`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Term {
    /// The radiator.
    pub radiator: Radiator,
    /// The weights.
    pub weights: Vec<f64>,
}

/// A source: its terms, summed.
#[derive(Debug, Clone, PartialEq)]
pub struct Source {
    /// The terms.
    pub terms: Vec<Term>,
}

/// A source-receiver pair.
#[derive(Debug, Clone, PartialEq)]
pub struct Pair {
    /// The source.
    pub source: usize,
    /// The source's origin time (s, on the caller's clock).
    pub origin: f64,
    /// Azimuth from the source to the receiver (degrees clockwise from
    /// north, at the source).
    pub azimuth: f64,
    /// Back azimuth (degrees, at the receiver): R points to
    /// `back_azimuth + 180`.
    pub back_azimuth: f64,
    /// The nodes and weights.
    pub corners: Vec<Corner>,
}

/// The pairs summed into one output.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    /// Indices into the pairs.
    pub pairs: Vec<usize>,
    /// Give Z, R, T for this back azimuth (degrees) instead of Z, N, E.
    pub rotate: Option<f64>,
    /// The time of the first output sample (the caller's clock); the
    /// earliest first sample of the pairs if `None`.
    pub start: Option<f64>,
}

/// The output quantity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quantity {
    /// m.
    Displacement,
    /// m/s.
    Velocity,
    /// m/s².
    Acceleration,
}

impl Quantity {
    /// The quantity of a name.
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "displacement" => Ok(Self::Displacement),
            "velocity" => Ok(Self::Velocity),
            "acceleration" => Ok(Self::Acceleration),
            _ => Err(invalid(format!(
                "quantity must be 'displacement', 'velocity' or 'acceleration', not {name:?}"
            ))),
        }
    }

    /// The order of the derivative of the displacement it is.
    pub fn derivative(self) -> usize {
        match self {
            Self::Displacement => 0,
            Self::Velocity => 1,
            Self::Acceleration => 2,
        }
    }
}

/// One output: three components (Z, N, E or Z, R, T).
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// Time of the first sample (the caller's clock).
    pub start: f64,
    /// The samples, per component.
    pub data: [Vec<f64>; 3],
    /// The value after the last sample, per component.
    pub last: [f64; 3],
}

/// Basis traces interpolated at one point.
#[derive(Debug, Clone, PartialEq)]
pub struct Interpolated {
    /// Time of the first sample after the origin time (s).
    pub t0: f64,
    /// The trace of each slot the nodes all have.
    pub traces: [Option<Vec<f64>>; N_SLOTS],
    /// The static value of each slot.
    pub statics: [f64; N_SLOTS],
}

/// A node set at the output interval. Where any set used is resampled,
/// every set's traces have the same number of samples before their first
/// (zeros where not resampled; see [`lead_needed`]), so that they all
/// start alike, at `t0 - lead`.
struct Resampled<'s, 'a> {
    set: &'s NodeSet<'a>,
    /// (node, component, time) at the output interval, if resampled.
    data: Option<Array3<f64>>,
    /// Samples before `t0` (and after the last).
    pad: usize,
    /// Their duration (s).
    lead: f64,
    /// Slot to component.
    component: [Option<usize>; N_SLOTS],
}

impl Resampled<'_, '_> {
    fn len(&self) -> usize {
        match &self.data {
            Some(d) => d.shape()[2],
            None => self.set.data.shape()[2] + self.pad,
        }
    }

    fn sample(&self, node: usize, c: usize, k: usize) -> f64 {
        match &self.data {
            Some(d) => d[[node, c, k]],
            None if k < self.pad => 0.0,
            None => f64::from(self.set.data[[node, c, k - self.pad]]),
        }
    }
}

fn check_set(set: &NodeSet<'_>, i: usize) -> Result<()> {
    let (n, nc, _) = set.data.dim();
    if set.t0.len() != n || set.statics.dim() != (n, nc) || set.slots.len() != nc {
        return Err(invalid(format!(
            "node set {i}: t0, statics and slots must match the data's shape"
        )));
    }
    if !(set.dt.is_finite() && set.dt > 0.0) {
        return Err(invalid(format!(
            "node set {i}: dt must be positive and finite"
        )));
    }
    if set.slots.iter().any(|&s| s >= N_SLOTS) {
        return Err(invalid(format!("node set {i}: unknown basis slot")));
    }
    if set.t0.iter().any(|t| !t.is_finite()) || set.statics.iter().any(|v| !v.is_finite()) {
        return Err(invalid(format!(
            "node set {i}: t0 and statics must be finite"
        )));
    }
    Ok(())
}

fn same_rate(set: &NodeSet<'_>, dt: f64) -> bool {
    (set.dt / dt - 1.0).abs() < 1e-9
}

/// The sets at interval `dt` (those `used`; the others as they are).
fn resample_sets<'s, 'a>(
    sets: &'s [NodeSet<'a>],
    used: &[bool],
    dt: f64,
) -> Result<Vec<Resampled<'s, 'a>>> {
    let pad = sets
        .iter()
        .zip(used)
        .filter(|(s, u)| **u && !same_rate(s, dt))
        .map(|(s, _)| lead_needed(s.dt, dt))
        .max()
        .unwrap_or(0);
    sets.iter()
        .zip(used)
        .map(|(s, &u)| resampled(s, if u { dt } else { s.dt }, pad))
        .collect()
}

fn resampled<'s, 'a>(set: &'s NodeSet<'a>, dt: f64, pad: usize) -> Result<Resampled<'s, 'a>> {
    let mut component = [None; N_SLOTS];
    for (c, &s) in set.slots.iter().enumerate() {
        component[s].get_or_insert(c);
    }
    let lead = pad as f64 * dt;
    if same_rate(set, dt) {
        return Ok(Resampled {
            set,
            data: None,
            pad,
            lead,
            component,
        });
    }
    let (n, nc, nt) = set.data.dim();
    let traces: Vec<Vec<f64>> = (0..n * nc)
        .into_par_iter()
        .map(|i| {
            let (node, c) = (i / nc, i % nc);
            let x: Vec<f64> = (0..nt).map(|k| f64::from(set.data[[node, c, k]])).collect();
            resample(&x, f64::from(set.statics[[node, c]]), set.dt, dt, pad)
        })
        .collect::<Result<_>>()?;
    let len = traces.first().map_or(0, Vec::len);
    let mut data = Array3::zeros((n, nc, len));
    for (i, t) in traces.iter().enumerate() {
        for (k, v) in t.iter().enumerate() {
            data[[i / nc, i % nc, k]] = *v;
        }
    }
    Ok(Resampled {
        set,
        data: Some(data),
        pad,
        lead,
        component,
    })
}

fn check_corners(corners: &[Corner], sets: &[Resampled<'_, '_>]) -> Result<()> {
    if corners.is_empty() {
        return Err(invalid("every pair needs at least one node"));
    }
    for c in corners {
        let ok = c.set < sets.len() && c.node < sets[c.set].set.t0.len() && c.weight.is_finite();
        if !ok {
            return Err(invalid("a corner names a missing node or has a bad weight"));
        }
    }
    Ok(())
}

/// The basis traces at the weighted nodes, at the sets' interval.
fn interpolate_resampled(sets: &[Resampled<'_, '_>], corners: &[Corner]) -> Result<Interpolated> {
    check_corners(corners, sets)?;
    let t0 = corners
        .iter()
        .map(|c| c.weight * (sets[c.set].set.t0[c.node] - sets[c.set].lead))
        .sum();
    let len = corners.iter().map(|c| sets[c.set].len()).max().unwrap_or(0);
    let mut traces: [Option<Vec<f64>>; N_SLOTS] = Default::default();
    let mut statics = [0.0; N_SLOTS];
    for s in 0..N_SLOTS {
        if corners.iter().any(|c| sets[c.set].component[s].is_none()) {
            continue;
        }
        let mut trace = vec![0.0; len];
        for c in corners {
            let set = &sets[c.set];
            let comp = set.component[s].unwrap_or_default();
            let last = f64::from(set.set.statics[[c.node, comp]]);
            let n = set.len();
            for (k, v) in trace.iter_mut().enumerate() {
                let x = if k < n {
                    set.sample(c.node, comp, k)
                } else {
                    last
                };
                *v += c.weight * x;
            }
            statics[s] += c.weight * last;
        }
        traces[s] = Some(trace);
    }
    Ok(Interpolated {
        t0,
        traces,
        statics,
    })
}

/// The basis traces at one point: the weighted sum of the traces of
/// `corners`, resampled to `dt` (see the module docs).
pub fn interpolate(sets: &[NodeSet<'_>], corners: &[Corner], dt: f64) -> Result<Interpolated> {
    check_dt(dt)?;
    for (i, s) in sets.iter().enumerate() {
        check_set(s, i)?;
    }
    let used: Vec<bool> = (0..sets.len())
        .map(|i| corners.iter().any(|c| c.set == i))
        .collect();
    let resampled = resample_sets(sets, &used, dt)?;
    interpolate_resampled(&resampled, corners)
}

fn check_dt(dt: f64) -> Result<()> {
    if dt.is_finite() && dt > 0.0 {
        Ok(())
    } else {
        Err(invalid(
            "the output sampling interval must be positive and finite",
        ))
    }
}

/// `x` (extended by `last`) convolved with `w`: `len(x) + len(w) - 1`
/// samples, and the new last value.
fn convolve(x: &[f64], last: f64, w: &[f64]) -> (Vec<f64>, f64) {
    let n = x.len() + w.len() - 1;
    let src = Extended { data: x, last };
    let out = (0..n)
        .map(|k| {
            w.iter()
                .enumerate()
                .map(|(j, wj)| wj * src.at(k as i64 - j as i64))
                .sum()
        })
        .collect();
    (out, last * w.iter().sum::<f64>())
}

/// The step response of `weights` on the interpolated basis, per Z, R, T.
fn combine(basis: &Interpolated, weights: &Weights) -> Result<([Vec<f64>; 3], [f64; 3])> {
    let len = basis
        .traces
        .iter()
        .flatten()
        .map(Vec::len)
        .max()
        .unwrap_or(0);
    let mut out = [vec![0.0; len], vec![0.0; len], vec![0.0; len]];
    let mut last = [0.0; 3];
    for c in 0..3 {
        for s in 0..N_SLOTS {
            let w = weights[c][s];
            if w == 0.0 {
                continue;
            }
            let Some(trace) = &basis.traces[s] else {
                return Err(invalid(format!(
                    "the store has no {} traces at this point",
                    COMPONENTS[s]
                )));
            };
            for (o, v) in out[c].iter_mut().zip(trace) {
                *o += w * v;
            }
            last[c] += w * basis.statics[s];
        }
    }
    Ok((out, last))
}

/// One pair: Z, N, E on the pair's grid, whose sample at the weights' lag
/// 0 is at `origin + t0`, the time returned.
fn pair_output(
    sets: &[Resampled<'_, '_>],
    sources: &[Source],
    pair: &Pair,
    quantity: Quantity,
) -> Result<(f64, [Vec<f64>; 3], [f64; 3])> {
    let source = sources
        .get(pair.source)
        .ok_or_else(|| invalid("a pair names a missing source"))?;
    finite(
        &[pair.origin, pair.azimuth, pair.back_azimuth],
        "origin times and azimuths",
    )?;
    let basis = interpolate_resampled(sets, &pair.corners)?;
    let mut zrt: [Vec<f64>; 3] = Default::default();
    let mut last = [0.0; 3];
    for term in &source.terms {
        if term.weights.is_empty() {
            return Err(invalid("a source time function has no weights"));
        }
        let w = match &term.radiator {
            Radiator::Moment(m) => moment_weights(m, pair.azimuth),
            Radiator::Force(f) => force_weights(f, pair.azimuth),
        };
        let (step, step_last) = combine(&basis, &w)?;
        for c in 0..3 {
            let (y, y_last) = convolve(&step[c], step_last[c], &term.weights);
            // (The derivatives' weights sum to 0 but for rounding.)
            let y_last = if quantity == Quantity::Displacement {
                y_last
            } else {
                0.0
            };
            if zrt[c].len() < y.len() {
                let fill = if zrt[c].is_empty() { 0.0 } else { last[c] };
                zrt[c].resize(y.len(), fill);
            }
            let tail = Extended {
                data: &y,
                last: y_last,
            };
            for (k, v) in zrt[c].iter_mut().enumerate() {
                *v += tail.at(k as i64);
            }
            last[c] += y_last;
        }
    }
    let direction = pair.back_azimuth + 180.0;
    let n = zrt[0].len();
    let mut out = [zrt[0].clone(), vec![0.0; n], vec![0.0; n]];
    for k in 0..n {
        let (north, east) = rt_to_ne(zrt[1][k], zrt[2][k], direction);
        out[1][k] = north;
        out[2][k] = east;
    }
    let (north, east) = rt_to_ne(last[1], last[2], direction);
    Ok((pair.origin + basis.t0, out, [last[0], north, east]))
}

fn group_output(
    sets: &[Resampled<'_, '_>],
    sources: &[Source],
    pairs: &[Pair],
    group: &Group,
    dt: f64,
    quantity: Quantity,
    n_out: Option<usize>,
) -> Result<Output> {
    if group.pairs.is_empty() {
        return Err(invalid("every group needs at least one pair"));
    }
    let parts = group
        .pairs
        .iter()
        .map(|&p| {
            let pair = pairs
                .get(p)
                .ok_or_else(|| invalid("a group names a missing pair"))?;
            pair_output(sets, sources, pair, quantity)
        })
        .collect::<Result<Vec<_>>>()?;
    let earliest = parts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let start = match group.start {
        Some(s) if s.is_finite() => s,
        Some(_) => return Err(invalid("a group's start must be finite")),
        None => earliest,
    };
    // A derivative's weights have `margin` more lags at each end than the
    // displacement's; every quantity is given for the same samples.
    let margin = first_lag(quantity.derivative()).unsigned_abs() as f64;
    let offsets: Vec<f64> = parts.iter().map(|p| (p.0 - start) / dt - margin).collect();
    let n = match n_out {
        Some(n) => n,
        None => parts
            .iter()
            .zip(&offsets)
            .map(|(p, o)| (o + p.1[0].len() as f64 - margin - WHOLE).ceil().max(0.0))
            .fold(0.0, f64::max) as usize,
    };
    if n > MAX_SAMPLES {
        return Err(invalid(format!(
            "an output trace would have more than {MAX_SAMPLES} samples"
        )));
    }
    let mut data = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut last = [0.0; 3];
    for (part, offset) in parts.iter().zip(&offsets) {
        for c in 0..3 {
            let src = Extended {
                data: &part.1[c],
                last: part.2[c],
            };
            add_shifted(&mut data[c], src, *offset);
            last[c] += part.2[c];
        }
    }
    if let Some(back) = group.rotate {
        if !back.is_finite() {
            return Err(invalid("back azimuths must be finite"));
        }
        let direction = back + 180.0;
        for k in 0..n {
            let (r, t) = ne_to_rt(data[1][k], data[2][k], direction);
            data[1][k] = r;
            data[2][k] = t;
        }
        let (r, t) = ne_to_rt(last[1], last[2], direction);
        last = [last[0], r, t];
    }
    Ok(Output { start, data, last })
}

/// The outputs of `groups` (see the module docs), each `n` samples long
/// if `n` is given.
pub fn synthesize(
    sets: &[NodeSet<'_>],
    sources: &[Source],
    pairs: &[Pair],
    groups: &[Group],
    dt: f64,
    quantity: Quantity,
    n: Option<usize>,
) -> Result<Vec<Output>> {
    check_dt(dt)?;
    for (i, s) in sets.iter().enumerate() {
        check_set(s, i)?;
    }
    let used: Vec<bool> = (0..sets.len())
        .map(|i| pairs.iter().any(|p| p.corners.iter().any(|c| c.set == i)))
        .collect();
    let resampled = resample_sets(sets, &used, dt)?;
    groups
        .par_iter()
        .map(|g| group_output(&resampled, sources, pairs, g, dt, quantity, n))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::{Array1, Array2};

    use crate::stf::Stf;

    /// A set of two nodes with all 15 slots: slot s of node i is a ramp
    /// from 0 to `(s + 1) * (i + 1)` over the trace.
    fn arrays(dt_scale: usize) -> (Array3<f32>, Array1<f64>, Array2<f32>) {
        let nt = 10 * dt_scale;
        let mut data = Array3::zeros((2, N_SLOTS, nt));
        let mut statics = Array2::zeros((2, N_SLOTS));
        for i in 0..2 {
            for s in 0..N_SLOTS {
                let top = ((s + 1) * (i + 1)) as f32;
                for k in 0..nt {
                    data[[i, s, k]] = top * k as f32 / (nt - 1) as f32;
                }
                statics[[i, s]] = top;
            }
        }
        (data, Array1::from(vec![1.0, 2.0]), statics)
    }

    fn set<'a>(a: &'a (Array3<f32>, Array1<f64>, Array2<f32>), dt: f64) -> NodeSet<'a> {
        NodeSet {
            data: a.0.view(),
            t0: a.1.view(),
            statics: a.2.view(),
            slots: (0..N_SLOTS).collect(),
            dt,
        }
    }

    fn corner(node: usize, weight: f64) -> Corner {
        Corner {
            set: 0,
            node,
            weight,
        }
    }

    fn step(radiator: Radiator) -> Source {
        Source {
            terms: vec![Term {
                radiator,
                weights: vec![1.0],
            }],
        }
    }

    fn pair(source: usize, corners: Vec<Corner>, azimuth: f64) -> Pair {
        Pair {
            source,
            origin: 0.0,
            azimuth,
            back_azimuth: azimuth + 180.0,
            corners,
        }
    }

    fn group(pairs: Vec<usize>) -> Group {
        Group {
            pairs,
            rotate: None,
            start: None,
        }
    }

    #[test]
    fn interpolation_aligns_first_samples() {
        let a = arrays(1);
        let sets = [set(&a, 0.1)];
        let got = interpolate(&sets, &[corner(0, 0.25), corner(1, 0.75)], 0.1).unwrap();
        assert_relative_eq!(got.t0, 1.75);
        // Slot 0 ends at 0.25 * 1 + 0.75 * 2.
        let zss = got.traces[0].as_ref().unwrap();
        assert_relative_eq!(zss[9], 1.75, max_relative = 1e-6);
        assert_relative_eq!(got.statics[0], 1.75, max_relative = 1e-6);
    }

    #[test]
    fn missing_component() {
        let a = arrays(1);
        let mut s = set(&a, 0.1);
        s.slots = vec![0; N_SLOTS];
        s.slots[1] = 1;
        let sets = [s];
        let src = [step(Radiator::Moment([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]))];
        let e = synthesize(
            &sets,
            &src,
            &[pair(0, vec![corner(0, 1.0)], 0.0)],
            &[group(vec![0])],
            0.1,
            Quantity::Displacement,
            None,
        )
        .unwrap_err();
        assert!(e.to_string().contains("ZDS"));
    }

    #[test]
    fn explosion_and_up_force() {
        let a = arrays(1);
        let sets = [set(&a, 0.1)];
        let src = [
            step(Radiator::Moment([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])),
            step(Radiator::Force([0.0, 0.0, 2.0])),
        ];
        let pairs = [
            pair(0, vec![corner(0, 1.0)], 30.0),
            pair(1, vec![corner(0, 1.0)], 30.0),
        ];
        let out = synthesize(
            &sets,
            &src,
            &pairs,
            &[group(vec![0]), group(vec![1])],
            0.1,
            Quantity::Displacement,
            None,
        )
        .unwrap();
        // Z of the explosion is ZEX (slot 8, ending at 9); R is REX (10),
        // pointing at 30 + 180 + 180 = 30 degrees.
        assert_relative_eq!(out[0].last[0], 9.0, max_relative = 1e-6);
        let (n, e) = (out[0].last[1], out[0].last[2]);
        assert_relative_eq!(n, 10.0 * 30f64.to_radians().cos(), max_relative = 1e-6);
        assert_relative_eq!(e, 10.0 * 30f64.to_radians().sin(), max_relative = 1e-6);
        assert_eq!(out[0].start, 1.0);
        // ZVF (slot 10) times 2 N.
        assert_relative_eq!(out[1].last[0], 22.0, max_relative = 1e-6);
    }

    #[test]
    fn sources_sum_and_shift() {
        let a = arrays(1);
        let sets = [set(&a, 0.1)];
        let src = [step(Radiator::Moment([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]))];
        let mut late = pair(0, vec![corner(0, 1.0)], 0.0);
        late.origin = 0.25;
        let pairs = [pair(0, vec![corner(0, 1.0)], 0.0), late];
        let both = synthesize(
            &sets,
            &src,
            &pairs,
            &[group(vec![0, 1]), group(vec![0]), group(vec![1])],
            0.1,
            Quantity::Displacement,
            None,
        )
        .unwrap();
        assert_relative_eq!(both[0].start, 1.0);
        assert_relative_eq!(both[2].start, 1.25);
        assert_eq!(both[0].data[0].len(), 13);
        assert_relative_eq!(both[0].last[0], 18.0, max_relative = 1e-6);
        // The early pair alone, at whole samples.
        for (k, v) in both[1].data[0].iter().enumerate() {
            assert_relative_eq!(*v, k as f64, max_relative = 1e-6);
        }
    }

    #[test]
    fn convolution_keeps_the_static() {
        let (y, last) = convolve(&[0.0, 1.0, 2.0], 2.0, &[0.25, 0.5, 0.25]);
        assert_eq!(y, vec![0.0, 0.25, 1.0, 1.75, 2.0]);
        assert_eq!(last, 2.0);
    }

    #[test]
    fn rates_and_rotation() {
        let fine = arrays(4);
        let coarse = arrays(1);
        let sets = [set(&fine, 0.025), set(&coarse, 0.1)];
        let source = |dt: f64, quantity: Quantity| {
            [Source {
                terms: vec![Term {
                    radiator: Radiator::Moment([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
                    weights: Stf::Boxcar(0.2)
                        .weights(dt, quantity.derivative())
                        .unwrap(),
                }],
            }]
        };
        let p0 = pair(0, vec![corner(0, 1.0)], 90.0);
        let p1 = pair(
            0,
            vec![Corner {
                set: 1,
                node: 0,
                weight: 1.0,
            }],
            90.0,
        );
        let mut g = group(vec![0]);
        g.rotate = Some(270.0);
        let out = synthesize(
            &sets,
            &source(0.1, Quantity::Velocity),
            &[p0, p1],
            &[g, group(vec![1])],
            0.1,
            Quantity::Velocity,
            Some(15),
        )
        .unwrap();
        assert_eq!(out[0].data[0].len(), 15);
        assert_eq!(out[0].last, [0.0; 3]);
        // Mxz at azimuth 90 has no RDS term: R and T in ZRT are TDS (slot
        // 5) only in T.
        let r: f64 = out[0].data[1].iter().map(|v| v.abs()).sum();
        assert!(r < 1e-9);
        // Inside a trace velocity and acceleration are the central
        // differences of the displacement, here of a source whose corners
        // are on samples.
        let dt = 0.05;
        let trace = |quantity: Quantity| {
            synthesize(
                &sets,
                &source(dt, quantity),
                &[pair(0, vec![corner(0, 1.0)], 0.0)],
                &[group(vec![0])],
                dt,
                quantity,
                Some(20),
            )
            .unwrap()[0]
                .data[0]
                .clone()
        };
        let u = trace(Quantity::Displacement);
        let acc = trace(Quantity::Acceleration);
        let peak = acc.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        assert!(peak > 0.0);
        for k in 1..19 {
            let want = (u[k + 1] - 2.0 * u[k] + u[k - 1]) / (dt * dt);
            assert_relative_eq!(acc[k], want, epsilon = 1e-9 * peak);
        }
    }

    #[test]
    fn interpolate_skips_unused_sets() {
        let a = arrays(1);
        let b = arrays(1);
        let sets = [set(&a, 0.1), set(&b, 0.3)];
        let got = interpolate(&sets, &[corner(0, 1.0)], 0.1).unwrap();
        assert_eq!(got.traces[0].as_ref().unwrap().len(), 10);
    }

    #[test]
    fn bad_inputs() {
        let a = arrays(1);
        let sets = [set(&a, 0.1)];
        let src = [step(Radiator::Moment([1.0; 6]))];
        let run = |pairs: &[Pair], groups: &[Group], dt: f64, n: Option<usize>| {
            synthesize(&sets, &src, pairs, groups, dt, Quantity::Displacement, n)
        };
        let ok = pair(0, vec![corner(0, 1.0)], 0.0);
        assert!(run(std::slice::from_ref(&ok), &[group(vec![0])], 0.0, None).is_err());
        assert!(run(std::slice::from_ref(&ok), &[group(vec![])], 0.1, None).is_err());
        assert!(run(std::slice::from_ref(&ok), &[group(vec![3])], 0.1, None).is_err());
        assert!(
            run(
                &[pair(5, vec![corner(0, 1.0)], 0.0)],
                &[group(vec![0])],
                0.1,
                None
            )
            .is_err()
        );
        assert!(run(&[pair(0, vec![], 0.0)], &[group(vec![0])], 0.1, None).is_err());
        assert!(
            run(
                &[pair(0, vec![corner(7, 1.0)], 0.0)],
                &[group(vec![0])],
                0.1,
                None
            )
            .is_err()
        );
        assert!(
            run(
                &[pair(0, vec![corner(0, 1.0)], f64::NAN)],
                &[group(vec![0])],
                0.1,
                None
            )
            .is_err()
        );
        let mut g = group(vec![0]);
        g.start = Some(f64::NAN);
        assert!(run(std::slice::from_ref(&ok), &[g], 0.1, None).is_err());
        let mut g = group(vec![0]);
        g.rotate = Some(f64::INFINITY);
        assert!(run(std::slice::from_ref(&ok), &[g], 0.1, None).is_err());
        assert!(
            run(
                std::slice::from_ref(&ok),
                &[group(vec![0])],
                0.1,
                Some(MAX_SAMPLES + 1)
            )
            .is_err()
        );
        let mut g = group(vec![0]);
        g.start = Some(-0.5);
        let out = run(std::slice::from_ref(&ok), &[g], 0.1, None).unwrap();
        assert_eq!(out[0].data[0].len(), 25);
        let empty = [Source {
            terms: vec![Term {
                radiator: Radiator::Force([1.0, 0.0, 0.0]),
                weights: vec![],
            }],
        }];
        assert!(
            synthesize(
                &sets,
                &empty,
                &[ok],
                &[group(vec![0])],
                0.1,
                Quantity::Displacement,
                None
            )
            .is_err()
        );
        assert_eq!(Quantity::from_name("velocity").unwrap(), Quantity::Velocity);
        assert_eq!(
            Quantity::from_name("displacement").unwrap(),
            Quantity::Displacement
        );
        assert_eq!(
            Quantity::from_name("acceleration").unwrap(),
            Quantity::Acceleration
        );
        assert!(Quantity::from_name("strain").is_err());
    }

    #[test]
    fn bad_sets() {
        let a = arrays(1);
        let check = |s: NodeSet<'_>| interpolate(&[s], &[corner(0, 1.0)], 0.1).is_err();
        let mut s = set(&a, 0.1);
        s.slots = vec![0];
        assert!(check(s));
        let mut s = set(&a, 0.1);
        s.dt = f64::NAN;
        assert!(check(s));
        let mut s = set(&a, 0.1);
        s.slots[0] = 99;
        assert!(check(s));
        let t0 = Array1::from(vec![f64::NAN, 0.0]);
        let mut s = set(&a, 0.1);
        s.t0 = t0.view();
        assert!(check(s));
        assert!(interpolate(&[set(&a, 0.1)], &[corner(0, 1.0)], -1.0).is_err());
        assert!(interpolate(&[set(&a, 0.1)], &[corner(0, f64::NAN)], 0.1).is_err());
    }
}
