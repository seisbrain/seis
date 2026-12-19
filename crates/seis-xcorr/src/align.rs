//! Alignment of waveforms by similarity, following a correlation
//! dendrogram, after the method of Detex (Chambers, 2014-2019,
//! <https://github.com/d-chambers/Detex>, BSD-3-Clause; `construct.py`,
//! `createCluster`, `createSubSpace` and `_traceEventDendro`).
//!
//! 1. **Pairs.** Every pair of traces is correlated ([`pairs`]): the part
//!    of the shorter trace (the template) that stays inside the other
//!    trace for every lag up to `max_lag` either way is compared with each
//!    equally long piece of the other ([`correlate::normalized`],
//!    Pearson's coefficient, FFTs for long windows), in the traces' own
//!    times (their start times). The peak is refined between samples by
//!    the cosine fit of the differential times ([`crate::measure`]), and
//!    its lag has their sign: positive when the second trace of the pair
//!    arrives later. A peak at `max_lag`, no positive peak, constant data
//!    or too little overlap leaves the pair unmeasured ([`PairStatus`]).
//! 2. **Dendrogram.** The traces are clustered on the distance `1 - cc`
//!    ([`crate::linkage`], single linkage by default as in Detex; an
//!    unmeasured pair is at distance 2).
//! 3. **Walk.** The merges are taken from the leaves up. At each merge of
//!    clusters `a` and `b` at a distance up to `1 - min_cc`, the most
//!    correlated pair of traces across them (for single linkage the pair
//!    that made the merge, as Detex takes), `p` of `a` and `q` of `b`,
//!    gives the lag: every trace of `b` is shifted by the same amount so
//!    that `shift[q] - shift[p]` is minus the delay of `q` behind `p` (a
//!    later `q` moves earlier). Merges above `1 - min_cc` are not
//!    aligned: they separate clusters (Detex's `ccReq`).
//! 4. **Result.** The shifts of each cluster are made to average zero;
//!    each trace gets its cluster number and the correlation with the
//!    stack of the other traces of its cluster ([`Alignment::stack_cc`]).
//!
//! Steps 1 and 2 are [`cluster`], which also labels the clusters cut at
//! `min_cc`; steps 3 and 4 are [`align`], which walks a [`Clustering`]
//! without correlating again, so a clustering can be kept, inspected and
//! applied to the traces later (filtered or not).
//!
//! Pairs run in parallel on the current rayon pool; each depends only on
//! its own inputs, and the rest is sequential, so the result does not
//! depend on the number of threads.

use rayon::prelude::*;

use crate::correlate::{self, Method, Plans, Workspace};
use crate::error::{Result, XcorrError};
use crate::linkage::{self, Merge, condensed_index};
use crate::measure::{Function, Status, pick, samples};

/// Most traces of one call: the pair results take `n (n - 1) / 2`
/// entries each (1.2 GB at the limit).
pub const MAX_TRACES: usize = 10_000;

/// Largest distance of a start time from the first, in samples (2^52).
const MAX_SPAN: f64 = 4_503_599_627_370_496.0;

/// Parameters of [`cluster`] (and of [`align`], which takes those of the
/// clustering).
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    /// Largest lag searched either way for each pair (s), in whole samples
    /// from the traces' relative position.
    pub max_lag: f64,
    /// How the dendrogram merges clusters.
    pub linkage: linkage::Method,
    /// Clusters merge, and align, only at a distance up to `1 - min_cc`.
    pub min_cc: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            max_lag: 1.0,
            linkage: linkage::Method::Single,
            min_cc: 0.5,
        }
    }
}

impl Params {
    /// Checks the parameters on their own.
    pub fn validate(&self) -> Result<()> {
        if !(self.max_lag.is_finite() && self.max_lag >= 0.0) {
            return Err(XcorrError::invalid(format!(
                "max_lag must be finite and not negative, not {}",
                self.max_lag
            )));
        }
        if !(self.min_cc > -1.0 && self.min_cc <= 1.0) {
            return Err(XcorrError::invalid(format!(
                "min_cc must be above -1 and at most 1, not {}",
                self.min_cc
            )));
        }
        Ok(())
    }
}

/// The status of a pair ([`Pairs::status`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i64)]
pub enum PairStatus {
    /// Measured.
    Measured = 0,
    /// The traces do not overlap by two samples or more at every lag up
    /// to `max_lag`.
    NoOverlap = 1,
    /// A trace holds constant data where they overlap.
    Flat = 2,
    /// The correlation peak is at `max_lag`.
    AtLagLimit = 3,
    /// No positive correlation.
    NoPeak = 4,
}

/// Every pair status code with its meaning.
pub const PAIR_STATUS: [(PairStatus, &str); 5] = [
    (PairStatus::Measured, "measured"),
    (
        PairStatus::NoOverlap,
        "traces do not overlap at every lag up to max_lag",
    ),
    (PairStatus::Flat, "constant data where the traces overlap"),
    (PairStatus::AtLagLimit, "correlation peak at max_lag"),
    (PairStatus::NoPeak, "no positive correlation"),
];

/// The pairs of traces `(i, j)`, `i < j`, in SciPy's condensed order
/// ([`condensed_index`]); NaN where `status` is not 0.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Pairs {
    /// The peak correlation coefficient, in (0, 1].
    pub cc: Vec<f64>,
    /// The delay (s) of trace `j` behind trace `i` at the correlation
    /// peak, positive when `j` arrives later: the lag of
    /// [`crate::measure`] with `i` as waveform 1 and `j` as waveform 2, and
    /// the time to subtract from the start of `j` to align it with `i`.
    pub lag: Vec<f64>,
    /// [`PairStatus`] code.
    pub status: Vec<i64>,
}

/// The result of [`cluster`]: the pairs, the dendrogram and the clusters.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Clustering {
    /// The pairs.
    pub pairs: Pairs,
    /// The dendrogram on the distance `1 - cc` (2 for an unmeasured pair).
    pub linkage: Vec<Merge>,
    /// The cluster of each trace: the subtrees joined at a distance up to
    /// `1 - min_cc`, numbered from 0 in order of each cluster's first trace
    /// (a trace alone is a cluster too).
    pub cluster: Vec<i64>,
}

/// The result of [`align`]: one value per trace.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Alignment {
    /// The time (s) added to each trace's start time; the shifts of a
    /// cluster average zero, a trace alone has 0.
    pub shift: Vec<f64>,
    /// The cluster of each trace, as [`Clustering::cluster`].
    pub cluster: Vec<i64>,
    /// Pearson's coefficient of each aligned trace with the stack of the
    /// other traces of its cluster where they overlap (each demeaned,
    /// scaled to unit root mean square and placed at its nearest whole
    /// sample of one grid: no interpolation, which would smooth the
    /// noise); NaN for a trace alone, a constant trace or no overlap.
    pub stack_cc: Vec<f64>,
}

/// Buffers of one thread.
#[derive(Default)]
struct PairWork {
    ws: Workspace,
    plans: Plans,
    values: Vec<f64>,
}

/// The traces of one call, checked.
struct Input<'a, T> {
    traces: &'a [T],
    rate: f64,
    starttime: &'a [f64],
    lag: i128,
}

impl<T: AsRef<[f64]> + Sync> Input<'_, T> {
    /// The status, coefficient and lag (s, the delay of `j` behind `i`) of
    /// the pair `(i, j)`.
    fn pair(&self, i: usize, j: usize, work: &mut PairWork) -> (PairStatus, f64, f64) {
        let (ti, tj) = (self.traces[i].as_ref(), self.traces[j].as_ref());
        // The template from the shorter trace (the first on ties).
        let (a, b, flip) = if tj.len() < ti.len() {
            (j, i, true)
        } else {
            (i, j, false)
        };
        let (ta, tb) = (self.traces[a].as_ref(), self.traces[b].as_ref());
        // Sample k of a is at position k + delta of b.
        let delta = (self.starttime[a] - self.starttime[b]) * self.rate;
        let c = samples(delta);
        let l = self.lag;
        let (na, nb) = (ta.len() as i128, tb.len() as i128);
        let k0 = (l - c).max(0);
        let k1 = na.min(nb - c - l);
        if k1 - k0 < 2 {
            return (PairStatus::NoOverlap, f64::NAN, f64::NAN);
        }
        let template = &ta[k0 as usize..k1 as usize];
        let segment = &tb[(k0 + c - l) as usize..(k1 + c + l) as usize];
        let lags = segment.len() - template.len() + 1;
        if Method::Auto.fft(template.len(), lags) {
            work.plans.insert(segment.len());
        }
        let mut values = std::mem::take(&mut work.values);
        let flat = correlate::normalized(
            template,
            segment,
            Method::Auto,
            &work.plans,
            &mut work.ws,
            &mut values,
        )
        .is_err();
        let function = Function {
            component: 0,
            rate: self.rate,
            lag: l,
            offset: -(delta - c as f64),
            values,
        };
        let peak = if flat {
            Err(Status::Flat)
        } else {
            pick(&function, false)
        };
        work.values = function.values;
        match peak {
            // `lag` is the delay of b behind a.
            Ok((lag, cc)) => (PairStatus::Measured, cc, if flip { -lag } else { lag }),
            Err(Status::Flat) => (PairStatus::Flat, f64::NAN, f64::NAN),
            Err(Status::AtLagLimit) => (PairStatus::AtLagLimit, f64::NAN, f64::NAN),
            Err(_) => (PairStatus::NoPeak, f64::NAN, f64::NAN),
        }
    }
}

/// Checks the traces, rates and start times; returns the common rate.
fn check<T: AsRef<[f64]>>(traces: &[T], rates: &[f64], starttime: &[f64]) -> Result<f64> {
    let n = traces.len();
    if n > MAX_TRACES {
        return Err(XcorrError::invalid(format!(
            "{n} traces are more than the limit of {MAX_TRACES}"
        )));
    }
    for (name, len) in [
        ("sampling_rate", rates.len()),
        ("starttime", starttime.len()),
    ] {
        if len != n {
            return Err(XcorrError::invalid(format!(
                "{name} has {len} values but there are {n} traces"
            )));
        }
    }
    if let Some((i, r)) = rates
        .iter()
        .enumerate()
        .find(|(_, r)| !(r.is_finite() && **r > 0.0))
    {
        return Err(XcorrError::invalid(format!(
            "sampling_rate[{i}] must be positive and finite, not {r}"
        )));
    }
    if let Some((i, r)) = rates.iter().enumerate().find(|(_, r)| **r != rates[0]) {
        return Err(XcorrError::invalid(format!(
            "the traces must share one sampling rate: data[0] has {} Hz, data[{i}] {r} Hz",
            rates[0]
        )));
    }
    if let Some((i, t)) = starttime.iter().enumerate().find(|(_, t)| !t.is_finite()) {
        return Err(XcorrError::invalid(format!(
            "starttime[{i}] is {t}; start times must be finite"
        )));
    }
    // Positions in samples stay exact integers in f64 (and finite).
    if let Some(i) = (0..n).find(|&i| ((starttime[i] - starttime[0]) * rates[0]).abs() > MAX_SPAN) {
        return Err(XcorrError::invalid(format!(
            "starttime[{i}] is more than 2^52 samples from starttime[0]"
        )));
    }
    let bad: Vec<usize> = (0..n)
        .filter(|&i| !traces[i].as_ref().iter().all(|v| v.is_finite()))
        .collect();
    if !bad.is_empty() {
        return Err(XcorrError::invalid(format!(
            "data{bad:?} hold non-finite samples"
        )));
    }
    Ok(rates.first().copied().unwrap_or(1.0))
}

/// The correlation of every pair of `traces` (one sampling rate, Hz; start
/// times in s on any common origin), in parallel on the current rayon
/// pool.
///
/// # Errors
///
/// Invalid `max_lag`, lengths, rates or start times, rates that differ,
/// non-finite samples, or more than [`MAX_TRACES`] traces.
pub fn pairs<T: AsRef<[f64]> + Sync>(
    traces: &[T],
    rates: &[f64],
    starttime: &[f64],
    max_lag: f64,
) -> Result<Pairs> {
    Params {
        max_lag,
        ..Params::default()
    }
    .validate()?;
    let rate = check(traces, rates, starttime)?;
    let input = Input {
        traces,
        rate,
        starttime,
        lag: samples(max_lag * rate),
    };
    let n = traces.len();
    let rows: Vec<Vec<(PairStatus, f64, f64)>> = (0..n)
        .into_par_iter()
        .map_init(PairWork::default, |work, i| {
            (i + 1..n).map(|j| input.pair(i, j, work)).collect()
        })
        .collect();
    let mut out = Pairs::default();
    for (status, cc, lag) in rows.into_iter().flatten() {
        out.status.push(status as i64);
        out.cc.push(cc);
        out.lag.push(lag);
    }
    Ok(out)
}

/// Clusters `traces` by similarity (see the module docs): the pairs, the
/// dendrogram and the clusters cut at `min_cc`.
///
/// # Errors
///
/// As [`pairs`], and invalid parameters.
pub fn cluster<T: AsRef<[f64]> + Sync>(
    traces: &[T],
    rates: &[f64],
    starttime: &[f64],
    params: &Params,
) -> Result<Clustering> {
    params.validate()?;
    let pairs = pairs(traces, rates, starttime, params.max_lag)?;
    let n = traces.len();
    let distance: Vec<f64> = pairs
        .cc
        .iter()
        .zip(&pairs.status)
        .map(|(cc, s)| if *s == 0 { 1.0 - cc } else { 2.0 })
        .collect();
    let merges = linkage::linkage(&distance, n, params.linkage)?;
    let (_, cluster) = walk(&pairs, &merges, n, 1.0 - params.min_cc);
    Ok(Clustering {
        pairs,
        linkage: merges,
        cluster,
    })
}

/// Checks that `pairs` and `merges` are of `n` traces: the pair vectors'
/// lengths and the dendrogram's size and structure ([`linkage::check`]).
fn check_clustering(p: &Pairs, merges: &[Merge], n: usize) -> Result<()> {
    let pairs = n * n.saturating_sub(1) / 2;
    for (name, len) in [
        ("cc", p.cc.len()),
        ("lag", p.lag.len()),
        ("status", p.status.len()),
    ] {
        if len != pairs {
            return Err(XcorrError::invalid(format!(
                "{name} has {len} pairs but {n} traces have {pairs}"
            )));
        }
    }
    linkage::check(merges, n)
}

/// Aligns `traces` along a clustering (its `pairs` and dendrogram
/// `merges`), which [`cluster`] made of traces with the same start times
/// and rate and with `params`: walks the dendrogram with the pair lags
/// (nothing is correlated again), then
/// correlates each aligned trace with its cluster's stack. The samples may
/// differ from the clustered ones (filtered, say): only `stack_cc` reads
/// them.
///
/// # Errors
///
/// Invalid traces, rates, start times or parameters, as [`pairs`]; a
/// clustering of another number of traces or a malformed dendrogram; a
/// shift that is not finite.
pub fn align<T: AsRef<[f64]> + Sync>(
    traces: &[T],
    rates: &[f64],
    starttime: &[f64],
    pairs: &Pairs,
    merges: &[Merge],
    params: &Params,
) -> Result<Alignment> {
    params.validate()?;
    check(traces, rates, starttime)?;
    let n = traces.len();
    check_clustering(pairs, merges, n)?;
    let (mut shift, cluster) = walk(pairs, merges, n, 1.0 - params.min_cc);
    let groups = groups(&cluster);
    for members in &groups {
        let mean = members.iter().map(|&k| shift[k]).sum::<f64>() / members.len() as f64;
        members.iter().for_each(|&k| shift[k] -= mean);
    }
    if let Some(k) = shift.iter().position(|s| !s.is_finite()) {
        return Err(XcorrError::invalid(format!(
            "the shift of data[{k}] is not finite: the sampling rate is too small"
        )));
    }
    let rate = rates.first().copied().unwrap_or(1.0);
    let lag = samples(params.max_lag * rate);
    let mut stack_cc = vec![f64::NAN; n];
    for members in groups.iter().filter(|m| m.len() > 1) {
        for (k, cc) in stack_correlations(traces, rate, lag, starttime, &shift, members) {
            stack_cc[k] = cc;
        }
    }
    Ok(Alignment {
        shift,
        cluster,
        stack_cc,
    })
}

/// The shift of each trace and its cluster label, from the merges up to
/// the distance `cut`.
fn walk(pairs: &Pairs, merges: &[Merge], n: usize, cut: f64) -> (Vec<f64>, Vec<i64>) {
    let mut shift = vec![0.0; n];
    let mut members: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut root: Vec<usize> = (0..n).collect();
    for (k, m) in merges.iter().enumerate() {
        let (a, b) = (
            std::mem::take(&mut members[m.a]),
            std::mem::take(&mut members[m.b]),
        );
        if m.distance <= cut {
            // The most correlated measured pair across the two clusters.
            let mut best: Option<(f64, usize, usize)> = None;
            for &p in &a {
                for &q in &b {
                    let at = condensed_index(n, p, q);
                    if pairs.status[at] == 0 && best.is_none_or(|(cc, _, _)| pairs.cc[at] > cc) {
                        best = Some((pairs.cc[at], p, q));
                    }
                }
            }
            if let Some((_, p, q)) = best {
                let at = condensed_index(n, p, q);
                // The delay of q behind p, as measured, less the shifts
                // they have: q (and all of b) moves back by the rest.
                let delay = if p < q { pairs.lag[at] } else { -pairs.lag[at] };
                let delta = -delay - (shift[q] - shift[p]);
                b.iter().for_each(|&x| shift[x] += delta);
                let label = root[a[0]];
                b.iter().for_each(|&x| root[x] = label);
            }
        }
        members.push([a, b].concat());
        debug_assert_eq!(members.len(), n + k + 1);
    }
    // Number the clusters in order of their first trace.
    let mut number = vec![-1i64; n];
    let mut next = 0;
    let cluster = root
        .iter()
        .map(|&r| {
            if number[r] < 0 {
                number[r] = next;
                next += 1;
            }
            number[r]
        })
        .collect();
    (shift, cluster)
}

/// The traces of each cluster, in trace order.
fn groups(cluster: &[i64]) -> Vec<Vec<usize>> {
    let count = cluster.iter().max().map_or(0, |m| *m as usize + 1);
    let mut out = vec![Vec::new(); count];
    for (k, &c) in cluster.iter().enumerate() {
        out[c as usize].push(k);
    }
    out
}

/// One aligned trace on the stack's grid: from grid sample `first` (its
/// nearest), its values demeaned and at unit root mean square.
struct OnGrid {
    trace: usize,
    first: usize,
    values: Vec<f64>,
}

/// The correlation of each member (aligned by `shift`) with the stack of
/// the others, on a grid of the rate starting at the earliest aligned
/// start; none (NaN) when the members span more samples than their
/// lengths and lags (`lag` samples, at most twice the longest trace) allow,
/// which only rounding of extreme start times or rates, or lags that no
/// clustering measured, can cause.
fn stack_correlations<T: AsRef<[f64]>>(
    traces: &[T],
    rate: f64,
    lag: i128,
    starttime: &[f64],
    shift: &[f64],
    members: &[usize],
) -> Vec<(usize, f64)> {
    // Relative to the first start time before adding the shifts, so that
    // large absolute times lose no precision.
    let aligned = |k: usize| (starttime[k] - starttime[0]) + shift[k];
    let origin = members
        .iter()
        .map(|&k| aligned(k))
        .fold(f64::INFINITY, f64::min);
    // A measured lag is under twice the longest trace (the traces overlap),
    // which bounds the span (and the memory) whatever `max_lag` is.
    let longest = members
        .iter()
        .map(|&k| traces[k].as_ref().len())
        .max()
        .unwrap_or(0);
    let lag = lag.min(2 * longest as i128 + 1);
    let span: f64 = members
        .iter()
        .map(|&k| traces[k].as_ref().len() as f64 + 2.0 * lag as f64 + 2.0)
        .sum();
    let mut grids = Vec::new();
    for &k in members {
        let x = traces[k].as_ref();
        let n = x.len();
        // Scaled to a peak of 1 first, so that squares cannot overflow.
        let peak = x.iter().fold(0.0_f64, |p, v| p.max(v.abs()));
        let mean = x.iter().map(|v| v / peak).sum::<f64>() / n.max(1) as f64;
        let rms = (x.iter().map(|v| (v / peak - mean).powi(2)).sum::<f64>() / n.max(1) as f64)
            .sqrt()
            * peak;
        let mean = mean * peak;
        if !(rms > 0.0 && rms.is_finite()) {
            continue;
        }
        // Sample m of trace k at grid sample offset + m, the nearest.
        let offset = ((aligned(k) - origin) * rate).round();
        if !(offset.is_finite() && offset + n as f64 <= span) {
            return Vec::new();
        }
        let values = x.iter().map(|v| (v - mean) / rms).collect();
        grids.push(OnGrid {
            trace: k,
            first: offset as usize,
            values,
        });
    }
    let len = grids
        .iter()
        .map(|g| g.first + g.values.len())
        .max()
        .unwrap_or(0);
    let (mut sum, mut count) = (vec![0.0; len], vec![0u32; len]);
    for g in &grids {
        for (s, v) in sum[g.first..].iter_mut().zip(&g.values) {
            *s += v;
        }
        for c in &mut count[g.first..g.first + g.values.len()] {
            *c += 1;
        }
    }
    grids
        .iter()
        .map(|g| {
            let (mut x, mut y) = (Vec::new(), Vec::new());
            for (o, v) in g.values.iter().enumerate() {
                let at = g.first + o;
                if count[at] > 1 {
                    x.push(*v);
                    y.push((sum[at] - v) / f64::from(count[at] - 1));
                }
            }
            (g.trace, pearson(&x, &y))
        })
        .collect()
}

/// Pearson's coefficient of `x` and `y`; NaN for fewer than two values or
/// a constant one.
fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    if x.len() < 2 {
        return f64::NAN;
    }
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (a, b) in x.iter().zip(y) {
        let (dx, dy) = (a - mx, b - my);
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
    if sxx > 0.0 && syy > 0.0 {
        (sxy / (sxx * syy).sqrt()).clamp(-1.0, 1.0)
    } else {
        f64::NAN
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use proptest::prelude::*;

    /// A Gabor wavelet of `freq` Hz at `t0` s, `n` samples at `rate` Hz,
    /// plus `noise` times a deterministic noise of `seed`.
    fn wavelet(n: usize, rate: f64, t0: f64, freq: f64, noise: f64, seed: u64) -> Vec<f64> {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..n)
            .map(|k| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let r = ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
                let t = k as f64 / rate - t0;
                (-(t * freq / 0.6).powi(2)).exp() * (2.0 * std::f64::consts::PI * freq * t).cos()
                    + noise * r
            })
            .collect()
    }

    fn params() -> Params {
        Params {
            max_lag: 0.5,
            ..Params::default()
        }
    }

    /// The clustering and the alignment of one call, as one.
    #[derive(Debug)]
    struct Run {
        shift: Vec<f64>,
        cluster: Vec<i64>,
        stack_cc: Vec<f64>,
        pairs: Pairs,
        linkage: Vec<Merge>,
    }

    /// [`cluster`], then [`align`] along it; the two label the clusters
    /// alike.
    fn align_all(traces: &[Vec<f64>], rates: &[f64], starts: &[f64], p: &Params) -> Result<Run> {
        let c = cluster(traces, rates, starts, p)?;
        let a = align(traces, rates, starts, &c.pairs, &c.linkage, p)?;
        assert_eq!(a.cluster, c.cluster);
        Ok(Run {
            shift: a.shift,
            cluster: a.cluster,
            stack_cc: a.stack_cc,
            pairs: c.pairs,
            linkage: c.linkage,
        })
    }

    fn run(traces: &[Vec<f64>], starts: &[f64], p: &Params) -> Result<Run> {
        align_all(traces, &vec![100.0; traces.len()], starts, p)
    }

    /// The arrival of trace `k` after alignment: its true arrival plus its
    /// start time and shift.
    fn arrivals(a: &Run, truth: &[f64], starts: &[f64]) -> Vec<f64> {
        (0..truth.len())
            .map(|k| truth[k] + starts[k] + a.shift[k])
            .collect()
    }

    #[test]
    fn recovers_known_shifts() {
        let truth = [3.0, 3.137, 2.861, 3.2049, 2.95, 3.0731];
        let traces: Vec<Vec<f64>> = truth
            .iter()
            .enumerate()
            .map(|(k, t)| wavelet(800, 100.0, *t, 4.0, 0.05, k as u64))
            .collect();
        let starts = vec![0.0; truth.len()];
        for linkage in linkage::Method::NAMES {
            let p = Params {
                linkage: linkage::Method::from_name(linkage).unwrap(),
                ..params()
            };
            let a = run(&traces, &starts, &p).unwrap();
            let at = arrivals(&a, &truth, &starts);
            for t in &at {
                assert!((t - at[0]).abs() < 2e-3, "{linkage}: {at:?}");
            }
            // The shifts average zero: the mean arrival is kept.
            let mean = at.iter().sum::<f64>() / at.len() as f64;
            let true_mean = truth.iter().sum::<f64>() / truth.len() as f64;
            assert!((mean - true_mean).abs() < 2e-3);
            assert_eq!(a.cluster, vec![0; 6]);
            assert!(a.stack_cc.iter().all(|c| *c > 0.95), "{:?}", a.stack_cc);
            assert_eq!(a.linkage.len(), 5);
        }
    }

    #[test]
    fn start_times_count_and_the_template_is_the_shorter_trace() {
        // The same wavelet at 2 s of a long trace and at 0.7 s of a short
        // one starting 1.35 s later: already aligned in time.
        let long = wavelet(600, 100.0, 2.0, 4.0, 0.0, 0);
        let short = wavelet(150, 100.0, 0.65, 4.0, 0.0, 1);
        for (traces, starts) in [
            (vec![long.clone(), short.clone()], vec![0.0, 1.35]),
            (vec![short.clone(), long.clone()], vec![1.35, 0.0]),
        ] {
            let pairs = pairs(&traces, &[100.0; 2], &starts, 0.3).unwrap();
            assert_eq!(pairs.status, vec![0]);
            assert_relative_eq!(pairs.cc[0], 1.0, epsilon = 1e-6);
            assert!(pairs.lag[0].abs() < 1e-6, "{}", pairs.lag[0]);
        }
        // A start time off by a fraction of a sample is a lag of it.
        let traces = vec![long.clone(), long.clone()];
        let pairs = pairs(&traces, &[100.0; 2], &[0.0, 0.0123], 0.3).unwrap();
        assert_relative_eq!(pairs.lag[0], 0.0123, epsilon = 1e-4);
    }

    #[test]
    fn clusters_split_at_min_cc() {
        // Two families of wavelets (4 Hz and a reversed 9 Hz one) and a
        // trace of noise: three clusters, aligned within each.
        let mut traces = Vec::new();
        let mut truth = Vec::new();
        for k in 0..4 {
            let t = 3.0 + 0.031 * k as f64;
            traces.push(wavelet(800, 100.0, t, 4.0, 0.02, k));
            truth.push(t);
        }
        for k in 0..3 {
            let t = 3.5 - 0.047 * k as f64;
            let w: Vec<f64> = wavelet(800, 100.0, t, 9.0, 0.02, 10 + k)
                .iter()
                .map(|v| -v)
                .collect();
            traces.push(w);
            truth.push(t);
        }
        traces.insert(
            2,
            wavelet(800, 100.0, 0.0, 1.0, 1.0, 99)
                .iter()
                .map(|v| v * 1e-3)
                .collect(),
        );
        truth.insert(2, f64::NAN);
        let starts = vec![0.0; traces.len()];
        let a = run(
            &traces,
            &starts,
            &Params {
                min_cc: 0.8,
                ..params()
            },
        )
        .unwrap();
        assert_eq!(a.cluster, vec![0, 0, 1, 0, 0, 2, 2, 2]);
        assert_eq!(a.shift[2], 0.0);
        assert!(a.stack_cc[2].is_nan());
        let at = arrivals(&a, &truth, &starts);
        for group in [[0, 1, 3, 4].as_slice(), &[5, 6, 7]] {
            for &k in group {
                assert!((at[k] - at[group[0]]).abs() < 2e-3, "{at:?}");
            }
        }
    }

    #[test]
    fn pair_statuses() {
        let w = wavelet(200, 100.0, 1.0, 4.0, 0.0, 0);
        // No overlap: one trace a minute later.
        let p = pairs(&[w.clone(), w.clone()], &[100.0; 2], &[0.0, 60.0], 0.2).unwrap();
        assert_eq!(p.status, vec![PairStatus::NoOverlap as i64]);
        assert!(p.cc[0].is_nan() && p.lag[0].is_nan());
        // Flat.
        let p = pairs(&[w.clone(), vec![3.0; 200]], &[100.0; 2], &[0.0, 0.0], 0.2).unwrap();
        assert_eq!(p.status, vec![PairStatus::Flat as i64]);
        // A peak beyond max_lag.
        let broad = wavelet(200, 100.0, 1.0, 0.3, 0.0, 0);
        let late = wavelet(200, 100.0, 1.5, 0.3, 0.0, 0);
        let p = pairs(&[broad, late], &[100.0; 2], &[0.0, 0.0], 0.2).unwrap();
        assert_eq!(p.status, vec![PairStatus::AtLagLimit as i64]);
        // Only negative correlation.
        let neg: Vec<f64> = w.iter().map(|v| -v).collect();
        let p = pairs(&[w.clone(), neg], &[100.0; 2], &[0.0, 0.0], 0.0).unwrap();
        assert_eq!(p.status, vec![PairStatus::NoPeak as i64]);
        // max_lag 0: the zero lag, measured.
        let p = pairs(&[w.clone(), w.clone()], &[100.0; 2], &[0.0, 0.0], 0.0).unwrap();
        assert_eq!(p.status, vec![0]);
        assert_relative_eq!(p.cc[0], 1.0, epsilon = 1e-12);
        // Unmeasured pairs are at distance 2: never aligned.
        let a = run(&[w.clone(), vec![3.0; 200]], &[0.0, 0.0], &params()).unwrap();
        assert_eq!(a.linkage[0].distance, 2.0);
        assert_eq!(a.cluster, vec![0, 1]);
        assert_eq!(a.shift, vec![0.0, 0.0]);
        for (code, _) in PAIR_STATUS {
            assert!((code as i64) < 5);
        }
    }

    #[test]
    fn the_walk_follows_the_most_correlated_cross_pair() {
        // Pairs (0, 1), (0, 2), (1, 2) with inconsistent lags: the second
        // trace of each is 0.1, 0.3 and -0.05 s early.
        let pairs = |cc02: f64| Pairs {
            cc: vec![0.9, cc02, 0.8],
            lag: vec![-0.1, -0.3, 0.05],
            status: vec![0, 0, 0],
        };
        let p = pairs(0.5);
        let d: Vec<f64> = p.cc.iter().map(|c| 1.0 - c).collect();
        let z = linkage::linkage(&d, 3, linkage::Method::Single).unwrap();
        // 0 and 1 merge, then 2 joins through its best pair, (1, 2): the
        // cluster {0, 1} moves so that 1 is -0.05 s from 2.
        let (shift, cluster) = walk(&p, &z, 3, 1.0);
        assert_eq!(cluster, vec![0, 0, 0]);
        assert_relative_eq!(shift[1] - shift[0], 0.1, epsilon = 1e-15);
        assert_relative_eq!(shift[2] - shift[1], -0.05, epsilon = 1e-15);
        // A tie across the clusters goes to the first pair in member order,
        // (2, 0): 0 is then 0.3 s from 2.
        let (shift, _) = walk(&pairs(0.8), &z, 3, 1.0);
        assert_relative_eq!(shift[2] - shift[0], 0.3, epsilon = 1e-15);
        // Above the cut, 2 stays apart and unmoved.
        let (shift, cluster) = walk(&p, &z, 3, 0.15);
        assert_eq!(cluster, vec![0, 0, 1]);
        assert_eq!(shift, vec![0.0, 0.1, 0.0]);
    }

    #[test]
    fn stack_correlation_is_scale_and_epoch_free() {
        let base: Vec<Vec<f64>> = (0..4)
            .map(|k| wavelet(500, 100.0, 2.0 + 0.01 * k as f64, 4.0, 0.05, k))
            .collect();
        let reference = run(&base, &[0.0; 4], &params()).unwrap();
        assert!(reference.stack_cc.iter().all(|c| *c > 0.9));
        for scale in [1e160, 1e-180] {
            let scaled: Vec<Vec<f64>> = base
                .iter()
                .map(|x| x.iter().map(|v| v * scale).collect())
                .collect();
            let a = run(&scaled, &[0.0; 4], &params()).unwrap();
            for (x, y) in a.stack_cc.iter().zip(&reference.stack_cc) {
                assert_relative_eq!(*x, *y, epsilon = 1e-9);
            }
        }
        let epoch = run(&base, &[1.7e9; 4], &params()).unwrap();
        for (x, y) in epoch.stack_cc.iter().zip(&reference.stack_cc) {
            assert_relative_eq!(*x, *y, epsilon = 1e-6);
        }
    }

    fn fnv(acc: &mut u64, v: u64) {
        for b in v.to_le_bytes() {
            *acc ^= u64::from(b);
            *acc = acc.wrapping_mul(0x100_0000_01b3);
        }
    }

    /// Bit for bit the results of the single function (`align_similarity`)
    /// that `cluster` and `align` replaced: digests of every output, taken
    /// from it before the split.
    #[test]
    fn same_bits_as_before_the_split() {
        // 24 traces of two families, lengths 500 to 800, start times off by
        // milliseconds at an epoch of 1.7e9 s.
        let traces: Vec<Vec<f64>> = (0..24u64)
            .map(|k| {
                let (freq, sign) = if k % 3 == 0 { (7.0, -1.0) } else { (3.0, 1.0) };
                wavelet(
                    500 + 13 * k as usize,
                    100.0,
                    2.5 + 0.017 * k as f64,
                    freq,
                    0.2,
                    k,
                )
                .iter()
                .map(|v| sign * v)
                .collect()
            })
            .collect();
        let starts: Vec<f64> = (0..24)
            .map(|k| 1.7e9 + 0.0031 * k as f64 - 0.02 * (k % 5) as f64)
            .collect();
        let golden = [
            ("single", 0.3, 0x8924_be57_8361_956c_u64, 2),
            ("single", 0.5, 0x8924_be57_8361_956c, 2),
            ("single", 0.8, 0x6df8_dd7a_9d6c_ff4a, 9),
            ("complete", 0.3, 0x486f_ab71_444e_c270, 4),
            ("complete", 0.5, 0x486f_ab71_444e_c270, 4),
            ("complete", 0.8, 0x9fbc_f6d5_c4a5_27ad, 10),
            ("average", 0.3, 0x02b6_e66c_b6d6_50f0, 3),
            ("average", 0.5, 0x02b6_e66c_b6d6_50f0, 3),
            ("average", 0.8, 0xf694_331e_2a88_a6a9, 10),
            ("weighted", 0.3, 0x2575_9cce_8c8d_ce9a, 2),
            ("weighted", 0.5, 0x2575_9cce_8c8d_ce9a, 2),
            ("weighted", 0.8, 0xe9ac_7eee_25ac_0df9, 10),
        ];
        for (name, min_cc, digest, clusters) in golden {
            let p = Params {
                max_lag: 0.4,
                linkage: linkage::Method::from_name(name).unwrap(),
                min_cc,
            };
            let a = align_all(&traces, &[100.0; 24], &starts, &p).unwrap();
            // The lags with the sign they had when the digests were
            // recorded, the opposite of xcorr's (NaN stays NaN).
            let recorded: Vec<f64> = a
                .pairs
                .lag
                .iter()
                .map(|l| if l.is_nan() { *l } else { -l })
                .collect();
            let mut acc = 0xcbf2_9ce4_8422_2325_u64;
            for v in a
                .shift
                .iter()
                .chain(&a.stack_cc)
                .chain(&a.pairs.cc)
                .chain(&recorded)
            {
                fnv(&mut acc, v.to_bits());
            }
            for c in a.cluster.iter().chain(&a.pairs.status) {
                fnv(&mut acc, *c as u64);
            }
            for m in &a.linkage {
                fnv(&mut acc, m.a as u64);
                fnv(&mut acc, m.b as u64);
                fnv(&mut acc, m.distance.to_bits());
                fnv(&mut acc, m.count as u64);
            }
            // Bit for bit where the digests were recorded (other math
            // libraries change the wavelets' last bits).
            if seis_testsupport::exact_golden() {
                assert_eq!(acc, digest, "{name} {min_cc}");
            }
            assert_eq!(a.cluster.iter().max().unwrap() + 1, clusters);
        }
    }

    /// [`align`] along a [`Clustering`].
    fn along(
        traces: &[Vec<f64>],
        rates: &[f64],
        starts: &[f64],
        c: &Clustering,
        p: &Params,
    ) -> Result<Alignment> {
        align(traces, rates, starts, &c.pairs, &c.linkage, p)
    }

    #[test]
    fn align_checks_the_clustering() {
        let w = vec![wavelet(300, 100.0, 1.5, 4.0, 0.05, 0); 3];
        let (rates, starts) = ([100.0; 3], [0.0, 0.01, 0.02]);
        let c = cluster(&w, &rates, &starts, &params()).unwrap();
        // Of two traces only.
        let e = along(&w[..2], &rates[..2], &starts[..2], &c, &params()).unwrap_err();
        assert!(
            e.to_string().contains("cc has 3 pairs but 2 traces have 1"),
            "{e}"
        );
        let edits: [fn(&mut Clustering); 4] = [
            |c| c.pairs.lag.truncate(2),
            |c| c.pairs.status.push(0),
            |c| c.linkage[1].a = 7,
            |c| c.linkage.truncate(1),
        ];
        for edit in edits {
            let mut bad = c.clone();
            edit(&mut bad);
            assert!(along(&w, &rates, &starts, &bad, &params()).is_err());
        }
        // Huge finite lags, with a huge max_lag: no stack (NaN), not a huge
        // allocation.
        let mut far = c.clone();
        far.pairs.lag.iter_mut().for_each(|l| *l = 1e12);
        let wide = Params {
            max_lag: 1e12,
            ..params()
        };
        let a = along(&w, &rates, &starts, &far, &wide).unwrap();
        assert!(a.stack_cc.iter().all(|c| c.is_nan()), "{:?}", a.stack_cc);
        // Merge heights out of order or negative.
        let mut bad = c.clone();
        bad.linkage[0].distance = 0.9;
        bad.linkage[1].distance = 0.1;
        assert!(along(&w, &rates, &starts, &bad, &params()).is_err());
        bad.linkage[0].distance = -0.1;
        assert!(along(&w, &rates, &starts, &bad, &params()).is_err());
        // A lag that is not finite gives a shift that is not.
        let mut bad = c.clone();
        bad.pairs.lag.iter_mut().for_each(|l| *l = f64::INFINITY);
        let e = along(&w, &rates, &starts, &bad, &params()).unwrap_err();
        assert!(e.to_string().contains("is not finite"), "{e}");
        // The traces are checked as for clustering.
        let e = along(&w, &[100.0, 100.0, 50.0], &starts, &c, &params()).unwrap_err();
        assert!(e.to_string().contains("one sampling rate"), "{e}");
        let bad = Params {
            min_cc: 2.0,
            ..params()
        };
        assert!(along(&w, &rates, &starts, &c, &bad).is_err());
        // Other samples (here one trace reversed in sign) change only
        // stack_cc.
        let a = along(&w, &rates, &starts, &c, &params()).unwrap();
        let mut flipped = w.clone();
        flipped[0].iter_mut().for_each(|v| *v = -*v);
        let b = along(&flipped, &rates, &starts, &c, &params()).unwrap();
        assert_eq!((&a.shift, &a.cluster), (&b.shift, &b.cluster));
        assert!(
            a.stack_cc[0] > 0.9 && b.stack_cc[0] < -0.9,
            "{:?} {:?}",
            a.stack_cc,
            b.stack_cc
        );
    }

    #[test]
    fn small_inputs() {
        let none: Vec<Vec<f64>> = Vec::new();
        let a = run(&none, &[], &params()).unwrap();
        assert!(a.shift.is_empty() && a.linkage.is_empty() && a.pairs.cc.is_empty());
        let one = vec![wavelet(100, 100.0, 0.5, 4.0, 0.0, 0)];
        let a = run(&one, &[5.0], &params()).unwrap();
        assert_eq!((a.shift, a.cluster), (vec![0.0], vec![0]));
        assert!(a.stack_cc[0].is_nan());
        // Empty and one-sample traces: no pair measured.
        let tiny = vec![vec![], vec![1.0], wavelet(100, 100.0, 0.5, 4.0, 0.0, 0)];
        let a = run(&tiny, &[0.0; 3], &params()).unwrap();
        assert!(
            a.pairs
                .status
                .iter()
                .all(|s| *s == PairStatus::NoOverlap as i64)
        );
        assert_eq!(a.cluster, vec![0, 1, 2]);
    }

    #[test]
    fn errors() {
        let w = vec![wavelet(100, 100.0, 0.5, 4.0, 0.0, 0); 2];
        let starts = [0.0, 0.0];
        let e = align_all(&w, &[100.0; 2], &[0.0, 1e14], &params()).unwrap_err();
        assert!(
            e.to_string().contains("starttime[1] is more than 2^52"),
            "{e}"
        );
        assert!(align_all(&w, &[100.0; 2], &[f64::MAX, -f64::MAX], &params()).is_err());
        assert!(
            align_all(&w, &[100.0, 50.0], &starts, &params())
                .unwrap_err()
                .to_string()
                .contains("data[1] 50 Hz")
        );
        assert!(align_all(&w, &[100.0], &starts, &params()).is_err());
        assert!(align_all(&w, &[0.0, 0.0], &starts, &params()).is_err());
        assert!(align_all(&w, &[100.0; 2], &[0.0], &params()).is_err());
        assert!(align_all(&w, &[100.0; 2], &[0.0, f64::NAN], &params()).is_err());
        let mut bad = w.clone();
        bad[1][3] = f64::INFINITY;
        let e = align_all(&bad, &[100.0; 2], &starts, &params()).unwrap_err();
        assert!(e.to_string().contains("data[1]"), "{e}");
        for p in [
            Params {
                max_lag: -1.0,
                ..params()
            },
            Params {
                max_lag: f64::NAN,
                ..params()
            },
            Params {
                min_cc: -1.0,
                ..params()
            },
            Params {
                min_cc: 1.5,
                ..params()
            },
        ] {
            assert!(align_all(&w, &[100.0; 2], &starts, &p).is_err());
        }
        let many = vec![Vec::<f64>::new(); MAX_TRACES + 1];
        assert!(
            pairs(
                &many,
                &vec![1.0; MAX_TRACES + 1],
                &vec![0.0; MAX_TRACES + 1],
                0.1
            )
            .is_err()
        );
    }

    #[test]
    fn same_result_for_any_thread_count() {
        let traces: Vec<Vec<f64>> = (0..30)
            .map(|k| wavelet(3000, 100.0, 15.0 + 0.013 * k as f64, 3.0, 0.05, k))
            .collect();
        let starts: Vec<f64> = (0..30).map(|k| 0.001 * k as f64).collect();
        let p = Params {
            max_lag: 1.0,
            ..params()
        };
        let run_on = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| run(&traces, &starts, &p).unwrap())
        };
        let one = run_on(1);
        // Bit for bit (Debug prints each f64 exactly; NaN != NaN).
        assert_eq!(format!("{one:?}"), format!("{:?}", run_on(7)));
        assert!(one.cluster.iter().all(|c| *c == 0));
        assert!(one.pairs.status.iter().all(|s| *s == 0));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]

        #[test]
        fn shifted_noisy_copies_are_aligned(
            offsets in prop::collection::vec(-0.15..0.15f64, 2..7),
            starts in prop::collection::vec(-0.05..0.05f64, 7),
            seed in 0u64..1000,
        ) {
            let n = offsets.len();
            let truth: Vec<f64> = offsets.iter().map(|o| 2.0 + o).collect();
            let traces: Vec<Vec<f64>> = (0..n)
                .map(|k| wavelet(400, 100.0, truth[k], 5.0, 0.02, seed + k as u64))
                .collect();
            // Arrival of k in absolute time: starts[k] + truth[k].
            let a = run(&traces, &starts[..n], &params()).unwrap();
            prop_assert_eq!(&a.cluster, &vec![0; n]);
            let at = arrivals(&a, &truth, &starts[..n]);
            for t in &at {
                prop_assert!((t - at[0]).abs() < 3e-3, "{:?}", at);
            }
            let mean: f64 = a.shift.iter().sum::<f64>() / n as f64;
            prop_assert!(mean.abs() < 1e-12);
            // The dendrogram walk: each pair's lag, corrected by the
            // shifts, is near zero for the pairs that made merges.
            for i in 0..n {
                for j in i + 1..n {
                    let at = condensed_index(n, i, j);
                    if a.pairs.status[at] == 0 && a.pairs.cc[at] > 0.9 {
                        let rest = a.pairs.lag[at] + (a.shift[j] - a.shift[i]);
                        prop_assert!(rest.abs() < 3e-3, "{} {} {}", i, j, rest);
                    }
                }
            }
        }

        #[test]
        fn any_input_gives_a_result_or_an_error(
            data in prop::collection::vec(prop::collection::vec(-1e3..1e3f64, 0..60), 0..6),
            starts in prop::collection::vec(-1.0..1.0f64, 6),
            max_lag in 0.0..0.3f64,
            min_cc in -0.99..1.0f64,
        ) {
            let n = data.len();
            let p = Params { max_lag, min_cc, ..params() };
            let a = align_all(&data, &vec![50.0; n], &starts[..n], &p).unwrap();
            prop_assert_eq!(a.shift.len(), n);
            prop_assert_eq!(a.linkage.len(), n.saturating_sub(1));
            prop_assert!(a.shift.iter().all(|s| s.is_finite()));
            for (cc, s) in a.pairs.cc.iter().zip(&a.pairs.status) {
                prop_assert!(*s != 0 || (*cc > 0.0 && *cc <= 1.0));
            }
        }
    }
}
