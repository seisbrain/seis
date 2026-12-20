//! ``Stream.merge``: ObsPy's ``Stream._cleanup`` followed by repeated
//! ``Trace.__add__`` per trace id, with the data kept as runs of input
//! samples (a rope) and materialized once per output trace, so merging
//! many segments costs linear time rather than ObsPy's quadratic copying.

use std::ops::Range;
use std::sync::Arc;

use rayon::prelude::*;

use crate::error::{Result, WaveformError};
use crate::time;
use crate::trim::{MAX_SAMPLES, Segment, slice_range};

/// A numpy sample type that merge supports.
pub trait Sample: Copy + PartialEq + Send + Sync + std::fmt::Debug + 'static {
    /// The value under a masked gap: NaN for floats, the minimum for
    /// integers (``create_empty_data_chunk``).
    const GAP: Self;
    /// ``np.linspace(ls, rs, n + 2)[1:-1]`` cast back to this type, in the
    /// precision numpy computes it (float32 for float32, else float64).
    fn linspace_inner(ls: Self, rs: Self, n: usize) -> Vec<Self>;
    /// ``np.isnan``.
    fn is_nan(self) -> bool;
    /// ``np.isinf``.
    fn is_inf(self) -> bool;
}

/// ``np.linspace(start, stop, num)`` in `f64`.
fn linspace64(start: f64, stop: f64, num: usize) -> Vec<f64> {
    crate::window::linspace(start, stop, num)
}

/// ``np.linspace`` in `f32` (numpy keeps float32 inputs in float32).
fn linspace32(start: f32, stop: f32, num: usize) -> Vec<f32> {
    if num == 0 {
        return Vec::new();
    }
    let div = num.saturating_sub(1) as f32;
    let delta = stop - start;
    if num == 1 {
        return vec![0.0 * delta + start];
    }
    let step = delta / div;
    let mut y: Vec<f32> = if step == 0.0 {
        (0..num).map(|i| i as f32 / div * delta + start).collect()
    } else {
        (0..num).map(|i| i as f32 * step + start).collect()
    };
    y[num - 1] = stop;
    y
}

fn inner<T: Copy>(v: &[T]) -> Vec<T> {
    v[1..v.len() - 1].to_vec()
}

macro_rules! int_sample {
    ($($t:ty),*) => {$(
        impl Sample for $t {
            const GAP: Self = <$t>::MIN;
            fn linspace_inner(ls: Self, rs: Self, n: usize) -> Vec<Self> {
                // float -> int casts truncate, as numpy's astype; the values
                // lie between ls and rs, so they are in range.
                inner(&linspace64(ls as f64, rs as f64, n + 2)).into_iter().map(|x| x as $t).collect()
            }
            fn is_nan(self) -> bool { false }
            fn is_inf(self) -> bool { false }
        }
    )*};
}
int_sample!(i16, i32, i64);

impl Sample for f64 {
    const GAP: Self = f64::NAN;
    fn linspace_inner(ls: Self, rs: Self, n: usize) -> Vec<Self> {
        inner(&linspace64(ls, rs, n + 2))
    }
    fn is_nan(self) -> bool {
        self.is_nan()
    }
    fn is_inf(self) -> bool {
        self.is_infinite()
    }
}

impl Sample for f32 {
    const GAP: Self = f32::NAN;
    fn linspace_inner(ls: Self, rs: Self, n: usize) -> Vec<Self> {
        inner(&linspace32(ls, rs, n + 2))
    }
    fn is_nan(self) -> bool {
        self.is_nan()
    }
    fn is_inf(self) -> bool {
        self.is_infinite()
    }
}

/// One input trace.
#[derive(Debug, Clone, Copy)]
pub struct MergeTrace<'a, T> {
    /// The samples (``np.ma.getdata``).
    pub data: &'a [T],
    /// The mask, if the data has one.
    pub mask: Option<&'a [bool]>,
    /// The data is a numpy masked array (even without masked samples).
    pub masked_container: bool,
    /// ``stats.starttime`` (ns).
    pub start: i64,
    /// ``stats.sampling_rate`` (equal within a group).
    pub sampling_rate: f64,
    /// Rank of the trace id: traces of one id share it, and ranks follow
    /// the order of ``(network, station, location, channel)``.
    pub group: usize,
}

/// How gaps (and differing overlaps, method 0) are filled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fill<T> {
    /// Masked samples (``fill_value=None``).
    Masked,
    /// The last sample before the gap (``"latest"``).
    Latest,
    /// Linear interpolation across the gap (``"interpolate"``).
    Interpolate,
    /// A constant (already cast to the data type).
    Value(T),
}

/// The parameters of ``Stream.merge``.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MergeSpec<T> {
    /// -1 (only clean up), 0 (overlaps that differ become gaps) or 1
    /// (overlaps take the later trace, interpolating over the start).
    pub method: i64,
    /// The gap fill.
    pub fill: Fill<T>,
    /// Samples interpolated in method 1 (-1: the whole overlap).
    pub interpolation_samples: i64,
    /// ``misalignment_threshold`` of ``_cleanup``.
    pub misalignment_threshold: f64,
}

impl<T> MergeSpec<T> {
    /// Checks the parameters (ObsPy raises ``NotImplementedError`` only
    /// when an overlap needs the method; seis checks before merging).
    pub fn validate(&self) -> Result<()> {
        if !matches!(self.method, -1..=1) {
            return Err(WaveformError::invalid(format!(
                "merge method must be -1, 0 or 1, not {}",
                self.method
            )));
        }
        if self.method == 1 && self.interpolation_samples < -1 {
            return Err(WaveformError::invalid(
                "interpolation_samples must be >= -1",
            ));
        }
        if !self.misalignment_threshold.is_finite() {
            return Err(WaveformError::invalid(
                "misalignment_threshold must be finite",
            ));
        }
        Ok(())
    }
}

/// One output trace.
#[derive(Debug, Clone, PartialEq)]
pub struct Merged<T> {
    /// Input trace whose stats the output takes (ObsPy copies the left
    /// trace's stats).
    pub source: usize,
    /// ``stats.starttime`` (ns).
    pub start: i64,
    /// The samples.
    pub data: Vec<T>,
    /// The mask, when samples are masked.
    pub mask: Option<Vec<bool>>,
    /// The output is the unchanged input trace `source` (no merging; its
    /// start may have been aligned).
    pub unchanged: bool,
    /// The merge proper (after the clean-up) joined several traces into
    /// this one; ObsPy lists these first.
    pub several: bool,
    /// The id rank of the output (`MergeTrace::group`).
    pub group: usize,
}

/// A run of samples.
#[derive(Debug, Clone)]
enum Part<T> {
    /// Input trace samples from `offset`.
    Src { input: usize, offset: usize },
    /// A repeated value.
    Fill { value: T, masked: bool },
    /// Computed values from `offset`.
    Owned {
        values: Arc<[T]>,
        mask: Option<Arc<[bool]>>,
        offset: usize,
    },
}

#[derive(Debug, Clone)]
struct Piece<T> {
    part: Part<T>,
    len: usize,
}

/// A trace being merged.
#[derive(Debug, Clone)]
struct Rope<T> {
    pieces: Vec<Piece<T>>,
    /// Cumulative end offset of each piece.
    ends: Vec<usize>,
    start: i64,
    source: usize,
    /// The data is a numpy masked array.
    masked_container: bool,
    /// The rope is input `source`, untouched.
    unchanged: bool,
}

impl<T: Sample> Rope<T> {
    fn empty(start: i64, source: usize) -> Self {
        Self {
            pieces: Vec::new(),
            ends: Vec::new(),
            start,
            source,
            masked_container: false,
            unchanged: false,
        }
    }

    fn from_input(i: usize, t: &MergeTrace<'_, T>) -> Self {
        let mut r = Self::empty(t.start, i);
        r.push(
            Part::Src {
                input: i,
                offset: 0,
            },
            t.data.len(),
        );
        r.masked_container = t.masked_container;
        r.unchanged = true;
        r
    }

    fn len(&self) -> usize {
        self.ends.last().copied().unwrap_or(0)
    }

    fn push(&mut self, part: Part<T>, len: usize) {
        if len > 0 {
            let end = self.len() + len;
            self.pieces.push(Piece { part, len });
            self.ends.push(end);
        }
    }

    fn append(&mut self, other: &Self) {
        for p in &other.pieces {
            self.push(p.part.clone(), p.len);
        }
    }

    /// ``data[a:b]`` (``a <= b <= len``).
    fn slice(&self, a: usize, b: usize) -> Self {
        let mut out = Self::empty(self.start, self.source);
        out.masked_container = self.masked_container;
        if a >= b {
            return out;
        }
        let first = self.ends.partition_point(|&e| e <= a);
        let mut pos = if first == 0 { 0 } else { self.ends[first - 1] };
        for p in &self.pieces[first..] {
            if pos >= b {
                break;
            }
            let (lo, hi) = (a.max(pos) - pos, b.min(pos + p.len) - pos);
            let part = match &p.part {
                Part::Src { input, offset } => Part::Src {
                    input: *input,
                    offset: offset + lo,
                },
                Part::Fill { value, masked } => Part::Fill {
                    value: *value,
                    masked: *masked,
                },
                Part::Owned {
                    values,
                    mask,
                    offset,
                } => Part::Owned {
                    values: values.clone(),
                    mask: mask.clone(),
                    offset: offset + lo,
                },
            };
            out.push(part, hi - lo);
            pos += p.len;
        }
        out
    }

    /// Python ``data[start:stop]``.
    fn py_slice(&self, start: Option<i64>, stop: Option<i64>) -> Self {
        let r = crate::pyslice::range(self.len(), start, stop);
        self.slice(r.start, r.end)
    }

    /// Sample `i` and whether it is masked.
    fn get(&self, i: usize, inputs: &[MergeTrace<'_, T>]) -> (T, bool) {
        let k = self.ends.partition_point(|&e| e <= i);
        let local = i - if k == 0 { 0 } else { self.ends[k - 1] };
        match &self.pieces[k].part {
            Part::Src { input, offset } => {
                let t = &inputs[*input];
                (
                    t.data[offset + local],
                    t.mask.is_some_and(|m| m[offset + local]),
                )
            }
            Part::Fill { value, masked } => (*value, *masked),
            Part::Owned {
                values,
                mask,
                offset,
            } => (
                values[offset + local],
                mask.as_ref().is_some_and(|m| m[offset + local]),
            ),
        }
    }

    fn values(&self, inputs: &[MergeTrace<'_, T>]) -> Vec<(T, bool)> {
        (0..self.len()).map(|i| self.get(i, inputs)).collect()
    }

    fn any_masked(&self, inputs: &[MergeTrace<'_, T>]) -> bool {
        self.pieces.iter().any(|p| match &p.part {
            Part::Src { input, offset } => inputs[*input]
                .mask
                .is_some_and(|m| m[*offset..offset + p.len].iter().any(|&x| x)),
            Part::Fill { masked, .. } => *masked,
            Part::Owned { mask, offset, .. } => mask
                .as_ref()
                .is_some_and(|m| m[*offset..offset + p.len].iter().any(|&x| x)),
        })
    }

    fn segment(&self, sampling_rate: f64) -> Segment {
        Segment {
            start: self.start,
            npts: self.len(),
            sampling_rate,
        }
    }

    fn end(&self, sampling_rate: f64) -> Result<i64> {
        self.segment(sampling_rate).end()
    }

    fn materialize(&self, inputs: &[MergeTrace<'_, T>]) -> (Vec<T>, Option<Vec<bool>>) {
        let n = self.len();
        let mut data = Vec::with_capacity(n);
        let masked = self.any_masked(inputs);
        let mut mask = if masked {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        for p in &self.pieces {
            match &p.part {
                Part::Src { input, offset } => {
                    let t = &inputs[*input];
                    data.extend_from_slice(&t.data[*offset..offset + p.len]);
                    if masked {
                        match t.mask {
                            Some(m) => mask.extend_from_slice(&m[*offset..offset + p.len]),
                            None => mask.resize(mask.len() + p.len, false),
                        }
                    }
                }
                Part::Fill { value, masked: m } => {
                    data.resize(data.len() + p.len, *value);
                    if masked {
                        mask.resize(mask.len() + p.len, *m);
                    }
                }
                Part::Owned {
                    values,
                    mask: m,
                    offset,
                } => {
                    data.extend_from_slice(&values[*offset..offset + p.len]);
                    if masked {
                        match m {
                            Some(m) => mask.extend_from_slice(&m[*offset..offset + p.len]),
                            None => mask.resize(mask.len() + p.len, false),
                        }
                    }
                }
            }
        }
        (data, masked.then_some(mask))
    }
}

fn broadcast_error() -> WaveformError {
    WaveformError::invalid(
        "operands could not be broadcast together (overlapping samples misaligned)",
    )
}

/// numpy's elementwise ``a == b`` with broadcasting of length-1 operands,
/// as (equal, either masked) pairs.
fn compare<T: Sample>(a: &[(T, bool)], b: &[(T, bool)]) -> Result<Vec<(bool, bool)>> {
    let n = if a.len() == b.len() || b.len() == 1 {
        a.len()
    } else if a.len() == 1 {
        b.len()
    } else {
        return Err(broadcast_error());
    };
    let pick = |v: &[(T, bool)], i: usize| if v.len() == 1 { v[0] } else { v[i] };
    Ok((0..n)
        .map(|i| {
            let (x, y) = (pick(a, i), pick(b, i));
            (x.0 == y.0, x.1 || y.1)
        })
        .collect())
}

struct Merger<'a, 'b, T> {
    inputs: &'a [MergeTrace<'b, T>],
    sampling_rate: f64,
}

impl<T: Sample> Merger<'_, '_, T> {
    fn sr(&self) -> f64 {
        self.sampling_rate
    }

    /// The gap of `n` samples between `lt` and `rt`.
    fn gap(&self, n: usize, fill: Fill<T>, lt: &Rope<T>, rt: &Rope<T>) -> Rope<T> {
        let mut g = Rope::empty(0, 0);
        match fill {
            Fill::Masked => g.push(
                Part::Fill {
                    value: T::GAP,
                    masked: true,
                },
                n,
            ),
            Fill::Value(v) => g.push(
                Part::Fill {
                    value: v,
                    masked: false,
                },
                n,
            ),
            Fill::Latest => {
                let v = lt.get(lt.len() - 1, self.inputs).0;
                g.push(
                    Part::Fill {
                        value: v,
                        masked: false,
                    },
                    n,
                );
            }
            Fill::Interpolate => {
                let (ls, rs) = (
                    lt.get(lt.len() - 1, self.inputs).0,
                    rt.get(0, self.inputs).0,
                );
                let values: Arc<[T]> = T::linspace_inner(ls, rs, n).into();
                g.push(
                    Part::Owned {
                        values,
                        mask: None,
                        offset: 0,
                    },
                    n,
                );
            }
        }
        g
    }

    /// ``Trace.__add__`` (without sanity checks).
    fn add(&self, a: Rope<T>, b: Rope<T>, spec: &MergeSpec<T>) -> Result<Rope<T>> {
        let sr = self.sr();
        let (lt, rt) = if time::key(a.start) <= time::key(b.start) {
            (a, b)
        } else {
            (b, a)
        };
        let (lt_end, rt_end) = (lt.end(sr)?, rt.end(sr)?);
        let delta = to_i64(time::round_away(time::sub(rt.start, lt_end) * sr))? - 1;
        let delta_endtime = time::sub(lt_end, rt_end);
        let mut out = Rope::empty(lt.start, lt.source);
        let (ll, rl) = (lt.len() as i64, rt.len());
        if delta < 0 && delta_endtime < 0.0 {
            let d = delta.unsigned_abs() as usize;
            let di = d as i64;
            let tail = lt.py_slice(Some(-di), None).values(self.inputs);
            let head = rt.py_slice(None, Some(di)).values(self.inputs);
            let cmp = compare(&tail, &head)?;
            // np.all of a masked comparison ignores masked positions, and
            // is "masked" (false) when every position is masked.
            let all_masked = !cmp.is_empty() && cmp.iter().all(|c| c.1);
            let equal = !all_masked && cmp.iter().all(|c| c.0 || c.1);
            out.append(&lt.py_slice(None, Some(-di)));
            if equal {
                out.append(&rt);
            } else if spec.method == 0 {
                out.append(&self.gap(d, spec.fill, &lt, &rt));
                out.append(&rt.py_slice(Some(di), None));
            } else {
                let (ls, ls_masked) = if d < lt.len() {
                    lt.get(lt.len() - d - 1, self.inputs)
                } else {
                    lt.get(0, self.inputs)
                };
                let is = if spec.interpolation_samples == -1 {
                    d
                } else {
                    (spec.interpolation_samples as usize).min(d)
                };
                if is >= rl {
                    out = lt.clone();
                } else {
                    let (rs, rs_masked) = rt.get(is, self.inputs);
                    // np.linspace from or to a masked sample is all masked.
                    let part = if ls_masked || rs_masked {
                        Part::Fill {
                            value: T::GAP,
                            masked: true,
                        }
                    } else {
                        Part::Owned {
                            values: T::linspace_inner(ls, rs, is).into(),
                            mask: None,
                            offset: 0,
                        }
                    };
                    out.push(part, is);
                    out.append(&rt.py_slice(Some(is as i64), None));
                }
            }
        } else if delta < 0 {
            // rt lies within lt.
            let d = delta.unsigned_abs() as i64;
            let t1 = ll - d;
            let t2 = t1 + rl as i64;
            let x = lt.py_slice(Some(t1), Some(t2));
            let (xv, yv) = (x.values(self.inputs), rt.values(self.inputs));
            let cmp = compare(&xv, &yv)?;
            if cmp.iter().all(|c| c.0 || c.1) {
                if lt.masked_container || rt.masked_container {
                    if xv.len() != yv.len() {
                        return Err(broadcast_error());
                    }
                    out.append(&lt.py_slice(None, Some(t1)));
                    let (values, mask) = choose_masked(&xv, &yv);
                    let n = values.len();
                    out.push(
                        Part::Owned {
                            values: values.into(),
                            mask: mask.map(Into::into),
                            offset: 0,
                        },
                        n,
                    );
                    out.append(&lt.py_slice(Some(t2), None));
                } else {
                    out = lt.clone();
                }
            } else if spec.method == 0 {
                out.append(&lt.py_slice(None, Some(t1)));
                out.append(&self.gap(rl, spec.fill, &lt, &rt));
                out.append(&lt.py_slice(Some(t2), None));
            } else {
                out = lt.clone();
            }
        } else if delta == 0 {
            out.append(&lt);
            out.append(&rt);
        } else {
            let n = usize::try_from(delta).unwrap_or(usize::MAX);
            if n.saturating_add(lt.len()).saturating_add(rl) > MAX_SAMPLES {
                return Err(WaveformError::invalid(format!(
                    "merged trace would have more than {MAX_SAMPLES} samples"
                )));
            }
            let gap = self.gap(n, spec.fill, &lt, &rt);
            out.append(&lt);
            out.append(&gap);
            out.append(&rt);
        }
        out.start = lt.start;
        out.source = lt.source;
        out.unchanged = false;
        out.masked_container = out.any_masked(self.inputs);
        Ok(out)
    }

    /// ``Stream._cleanup`` of one id's traces (sorted).
    fn cleanup(&self, traces: Vec<Rope<T>>, thr: f64) -> Result<Vec<Rope<T>>> {
        let sr = self.sr();
        let dt = time::delta(sr);
        let mut out = Vec::new();
        let mut it = traces.into_iter();
        let Some(mut cur) = it.next() else {
            return Ok(out);
        };
        let plain = MergeSpec {
            method: 0,
            fill: Fill::Masked,
            interpolation_samples: 0,
            misalignment_threshold: thr,
        };
        for mut trace in it {
            let (start, next) = step(&cur.segment(sr), &trace.segment(sr), dt, thr)?;
            trace.start = start;
            let join = match next {
                Step::Shares { held, new } => {
                    held.len() == new.len()
                        && (held.zip(new))
                            .all(|(i, j)| cur.get(i, self.inputs).0 == trace.get(j, self.inputs).0)
                }
                Step::Follows => true,
                Step::Apart => false,
            };
            if join {
                cur = self.add(cur, trace, &plain)?;
            } else {
                out.push(std::mem::replace(&mut cur, trace));
            }
        }
        out.push(cur);
        Ok(out)
    }

    fn sort(&self, ropes: &mut [Rope<T>]) -> Result<()> {
        let sr = self.sr();
        let mut keys = Vec::with_capacity(ropes.len());
        for r in ropes.iter() {
            keys.push((time::key(r.start), time::key(r.end(sr)?)));
        }
        let mut idx: Vec<usize> = (0..ropes.len()).collect();
        idx.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
        let sorted: Vec<Rope<T>> = idx.iter().map(|&i| ropes[i].clone()).collect();
        ropes.clone_from_slice(&sorted);
        Ok(())
    }
}

/// What ``Stream._cleanup`` does with a trace after the one at hand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step {
    /// They overlap: joined if the samples `held` of the one at hand are the
    /// samples `new` of the trace.
    Shares {
        held: Range<usize>,
        new: Range<usize>,
    },
    /// Joined: the trace starts an interval after the last sample.
    Follows,
    /// Not joined: a gap, or an overlap between the samples.
    Apart,
}

/// The [`Step`] from `cur` to `trace`, which starts no earlier, and the start
/// of `trace`: on the samples of `cur` if it is within `threshold` intervals
/// `delta` (s) of one and follows without a gap.
pub fn step(cur: &Segment, trace: &Segment, delta: f64, threshold: f64) -> Result<(i64, Step)> {
    let mut trace = *trace;
    let cur_end = cur.end()?;
    let gap = time::sub(trace.start, time::add(cur_end, delta)?);
    if threshold > 0.0 && gap <= threshold * delta {
        let mis = time::py_mod(gap, delta);
        if mis != 0.0 {
            let pct = mis / delta;
            if pct <= threshold || pct >= 1.0 - threshold {
                let steps = (time::sub(trace.start, cur.start) / delta).round_ties_even();
                trace.start = time::add(cur.start, steps * delta)?;
            }
        }
    }
    let shift = time::py_mod(
        time::timestamp(trace.start) - time::timestamp(cur.start),
        delta,
    ) / delta;
    let shift = shift.min(1.0 - shift);
    let trace_end = trace.end()?;
    let t1 = trace.start;
    let next = if time::key(t1) <= time::key(cur_end) && shift < threshold {
        let t2 = if time::key(trace_end) < time::key(cur_end) {
            trace_end
        } else {
            cur_end
        };
        let (_, held) = slice_range(cur, t1, t2)?;
        let (_, new) = slice_range(&trace, t1, t2)?;
        Step::Shares { held, new }
    } else if time::key(t1) == time::key(time::add(cur_end, time::delta(cur.sampling_rate))?) {
        Step::Follows
    } else {
        Step::Apart
    };
    Ok((t1, next))
}

/// The contained-trace branch with masked arrays: masked samples of the
/// left trace take the right trace's, samples masked in both become NaN,
/// and (when any value is NaN) NaN and infinite values are masked.
fn choose_masked<T: Sample>(x: &[(T, bool)], y: &[(T, bool)]) -> (Vec<T>, Option<Vec<bool>>) {
    let values: Vec<(T, bool)> = x
        .iter()
        .zip(y)
        .map(|(&(xv, xm), &(yv, ym))| {
            if xm && ym {
                (T::GAP, true)
            } else if xm {
                (yv, false)
            } else {
                (xv, false)
            }
        })
        .collect();
    let any_nan = values.iter().any(|&(v, both)| both || v.is_nan());
    let data: Vec<T> = values.iter().map(|v| v.0).collect();
    let mask = any_nan.then(|| {
        values
            .iter()
            .map(|&(v, both)| both || v.is_nan() || v.is_inf())
            .collect()
    });
    (data, mask)
}

fn to_i64(x: f64) -> Result<i64> {
    if !x.is_finite() || x.abs() > 4.0e18 {
        return Err(WaveformError::invalid("traces are too far apart to merge"));
    }
    Ok(x as i64)
}

/// ``Stream.merge(method, fill_value, interpolation_samples,
/// misalignment_threshold=...)`` of `traces`, which must share sampling
/// rate, dtype and calibration within an id (the caller checks, as
/// ``_merge_checks``). Empty traces are dropped. Ids are merged in
/// parallel. The outputs are in ObsPy's order: for methods 0 and 1 the
/// traces merged from several inputs first, then the others, each in id
/// order; for method -1 in id order.
pub fn merge<T: Sample>(
    traces: &[MergeTrace<'_, T>],
    spec: &MergeSpec<T>,
) -> Result<Vec<Merged<T>>> {
    spec.validate()?;
    for (i, t) in traces.iter().enumerate() {
        if !(t.sampling_rate.is_finite() && t.sampling_rate > 0.0) {
            return Err(WaveformError::invalid("sampling rate must be positive and finite").at(i));
        }
        if t.mask.is_some_and(|m| m.len() != t.data.len()) {
            return Err(WaveformError::invalid("mask and data differ in length").at(i));
        }
    }
    // Sort by (id, start, end), stable; then group by id.
    let mut order: Vec<usize> = (0..traces.len())
        .filter(|&i| !traces[i].data.is_empty())
        .collect();
    let mut keys = vec![(0usize, 0i128, 0i128); traces.len()];
    for &i in &order {
        let t = &traces[i];
        let end = time::endtime(t.start, t.data.len(), t.sampling_rate).map_err(|e| e.at(i))?;
        keys[i] = (t.group, time::key(t.start), time::key(end));
    }
    order.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for &i in &order {
        match groups.last_mut() {
            Some(g) if traces[g[0]].group == traces[i].group => g.push(i),
            _ => groups.push(vec![i]),
        }
    }
    for g in &groups {
        if g.iter()
            .any(|&i| traces[i].sampling_rate != traces[g[0]].sampling_rate)
        {
            return Err(WaveformError::invalid(
                "traces of one id differ in sampling rate",
            ));
        }
    }
    let per_group: Vec<Result<(Vec<Rope<T>>, bool)>> = groups
        .par_iter()
        .map(|g| {
            let m = Merger {
                inputs: traces,
                sampling_rate: traces[g[0]].sampling_rate,
            };
            let ropes: Vec<Rope<T>> = g.iter().map(|&i| Rope::from_input(i, &traces[i])).collect();
            let mut cleaned = m.cleanup(ropes, spec.misalignment_threshold)?;
            if spec.method == -1 {
                return Ok((cleaned, false));
            }
            m.sort(&mut cleaned)?;
            let several = cleaned.len() > 1;
            let mut it = cleaned.into_iter();
            let mut cur = it.next().expect("groups are not empty");
            for t in it {
                cur = m.add(cur, t, spec)?;
            }
            Ok((vec![cur], several))
        })
        .collect();
    let mut first = Vec::new();
    let mut rest = Vec::new();
    for r in per_group {
        let (ropes, several) = r?;
        let tagged = ropes.into_iter().map(|r| (r, several));
        if several {
            first.extend(tagged);
        } else {
            rest.extend(tagged);
        }
    }
    first.extend(rest);
    Ok(first
        .par_iter()
        .map(|(r, several)| {
            let (data, mask) = r.materialize(traces);
            Merged {
                source: r.source,
                start: r.start,
                data,
                mask,
                unchanged: r.unchanged,
                several: *several,
                group: traces[r.source].group,
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: i64 = 1_000_000_000;

    fn tr<'a>(data: &'a [f64], start: i64, group: usize) -> MergeTrace<'a, f64> {
        MergeTrace {
            data,
            mask: None,
            masked_container: false,
            start,
            sampling_rate: 1.0,
            group,
        }
    }

    fn spec(method: i64, fill: Fill<f64>) -> MergeSpec<f64> {
        MergeSpec {
            method,
            fill,
            interpolation_samples: 0,
            misalignment_threshold: 0.01,
        }
    }

    #[test]
    fn gaps_and_fills() {
        let (a, b) = ([1.0, 2.0], [5.0, 6.0]);
        let t = [tr(&a, 0, 0), tr(&b, 4 * S, 0)];
        let m = merge(&t, &spec(0, Fill::Masked)).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].data[..2], [1.0, 2.0]);
        assert!(m[0].data[2].is_nan());
        assert_eq!(
            m[0].mask.as_deref(),
            Some(&[false, false, true, true, false, false][..])
        );
        let m = merge(&t, &spec(0, Fill::Value(0.0))).unwrap();
        assert_eq!(m[0].data, vec![1.0, 2.0, 0.0, 0.0, 5.0, 6.0]);
        assert!(m[0].mask.is_none());
        let m = merge(&t, &spec(0, Fill::Latest)).unwrap();
        assert_eq!(m[0].data, vec![1.0, 2.0, 2.0, 2.0, 5.0, 6.0]);
        let m = merge(&t, &spec(0, Fill::Interpolate)).unwrap();
        assert_eq!(m[0].data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn overlaps() {
        let (a, b) = ([1.0, 2.0, 3.0, 4.0], [3.0, 4.0, 5.0]);
        let t = [tr(&a, 0, 0), tr(&b, 2 * S, 0)];
        let m = merge(&t, &spec(0, Fill::Masked)).unwrap();
        assert_eq!(m[0].data, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let c = [9.0, 9.0, 5.0];
        let t = [tr(&a, 0, 0), tr(&c, 2 * S, 0)];
        let m = merge(&t, &spec(0, Fill::Value(-1.0))).unwrap();
        assert_eq!(m[0].data, vec![1.0, 2.0, -1.0, -1.0, 5.0]);
        let mut s1 = spec(1, Fill::Masked);
        let m = merge(&t, &s1).unwrap();
        assert_eq!(m[0].data, vec![1.0, 2.0, 9.0, 9.0, 5.0]);
        s1.interpolation_samples = -1;
        let m = merge(&t, &s1).unwrap();
        assert_eq!(m[0].data, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        // Contained trace.
        let d = [2.0];
        let t = [tr(&a, 0, 0), tr(&d, S, 0)];
        let m = merge(&t, &spec(0, Fill::Masked)).unwrap();
        assert_eq!(m[0].data, a.to_vec());
        assert!(!m[0].unchanged);
    }

    #[test]
    fn groups_and_order() {
        let (a, b, c) = ([1.0], [2.0], [3.0]);
        // Group 1: adjacent traces, joined by the clean-up, so the result
        // keeps its id-order place.
        let t = [tr(&a, 0, 1), tr(&b, 0, 0), tr(&c, S, 1)];
        let m = merge(&t, &spec(0, Fill::Masked)).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(
            (m[0].source, m[0].unchanged, m[0].data.clone()),
            (1, true, vec![2.0])
        );
        assert_eq!((m[1].unchanged, m[1].data.clone()), (false, vec![1.0, 3.0]));
        // Group 1 with a gap: merged by the merge proper, so it comes first.
        let t = [tr(&a, 0, 1), tr(&b, 0, 0), tr(&c, 3 * S, 1)];
        let m = merge(&t, &spec(0, Fill::Value(0.0))).unwrap();
        assert_eq!(m[0].data, vec![1.0, 0.0, 0.0, 3.0]);
        assert_eq!(m[1].data, vec![2.0]);
        let m = merge(&t, &spec(-1, Fill::Masked)).unwrap();
        assert_eq!(m.len(), 3);
        assert_eq!(m[0].source, 1);
        assert!(merge(&t, &spec(2, Fill::Masked)).is_err());
        let empty: [f64; 0] = [];
        let t = [tr(&empty, 0, 0)];
        assert!(merge(&t, &spec(0, Fill::Masked)).unwrap().is_empty());
    }

    #[test]
    fn integer_interpolation() {
        assert_eq!(i32::linspace_inner(0, 10, 4), vec![2, 4, 6, 8]);
        assert_eq!(f32::linspace_inner(0.0, 1.0, 1), vec![0.5]);
        assert!(f32::GAP.is_nan() && i16::GAP == i16::MIN);
    }

    struct Input {
        data: Vec<f64>,
        mask: Option<Vec<bool>>,
        masked: bool,
        start: i64,
    }

    fn inp(data: Vec<f64>, mask: Option<Vec<bool>>, masked: bool, start: i64) -> Input {
        Input {
            data,
            mask,
            masked,
            start,
        }
    }

    fn sp(method: i64, fill: Fill<f64>, interpolation_samples: i64) -> MergeSpec<f64> {
        MergeSpec {
            method,
            fill,
            interpolation_samples,
            misalignment_threshold: 0.01,
        }
    }

    type Expected = Vec<(i64, Vec<f64>, Option<Vec<bool>>)>;

    /// Merges ``inputs`` (one id, 1 Hz) and compares with ObsPy's result
    /// (sorted by start; masked samples compare as 0).
    fn check(inputs: &[Input], spec: MergeSpec<f64>, expected: Result<Expected>) {
        let traces: Vec<MergeTrace<'_, f64>> = inputs
            .iter()
            .map(|i| MergeTrace {
                data: &i.data,
                mask: i.mask.as_deref(),
                masked_container: i.masked,
                start: i.start,
                sampling_rate: 1.0,
                group: 0,
            })
            .collect();
        let mut got: Expected = merge(&traces, &spec)
            .unwrap()
            .into_iter()
            .map(|m| {
                let mask = m.mask.filter(|m| m.iter().any(|&x| x));
                let data = m
                    .data
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        if mask.as_ref().is_some_and(|m| m[i]) {
                            0.0
                        } else {
                            v
                        }
                    })
                    .collect();
                (m.start, data, mask)
            })
            .collect();
        got.sort_by_key(|g| g.0);
        assert_eq!(got, expected.unwrap());
    }

    /// Cases computed with ObsPy 1.5.2 ``Stream.merge``.
    #[test]
    fn merges_match_obspy() {
        check(
            &[
                inp(vec![1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![10.0, 11.0, 12.0], None, false, 6000000000),
                inp(vec![20.0, 21.0, 22.0, 23.0], None, false, 8000000000),
            ],
            sp(0, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![
                    1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 10.0, 11.0, 0.0, 21.0, 22.0, 23.0,
                ],
                Some(vec![
                    false, false, false, false, true, true, false, false, true, false, false, false,
                ]),
            )]),
        ); // gap_then_overlap
        check(
            &[
                inp(vec![1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![10.0, 11.0, 12.0], None, false, 6000000000),
                inp(vec![20.0, 21.0, 22.0, 23.0], None, false, 8000000000),
            ],
            sp(0, Fill::Value(0.0), 0),
            Ok(vec![(
                0,
                vec![
                    1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 10.0, 11.0, 0.0, 21.0, 22.0, 23.0,
                ],
                None,
            )]),
        ); // gap_then_overlap
        check(
            &[
                inp(vec![1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![10.0, 11.0, 12.0], None, false, 6000000000),
                inp(vec![20.0, 21.0, 22.0, 23.0], None, false, 8000000000),
            ],
            sp(0, Fill::Latest, 0),
            Ok(vec![(
                0,
                vec![
                    1.0, 2.0, 3.0, 4.0, 4.0, 4.0, 10.0, 11.0, 12.0, 21.0, 22.0, 23.0,
                ],
                None,
            )]),
        ); // gap_then_overlap
        check(
            &[
                inp(vec![1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![10.0, 11.0, 12.0], None, false, 6000000000),
                inp(vec![20.0, 21.0, 22.0, 23.0], None, false, 8000000000),
            ],
            sp(0, Fill::Interpolate, 0),
            Ok(vec![(
                0,
                vec![
                    1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 11.0, 16.0, 21.0, 22.0, 23.0,
                ],
                None,
            )]),
        ); // gap_then_overlap
        check(
            &[
                inp(vec![1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![10.0, 11.0, 12.0], None, false, 6000000000),
                inp(vec![20.0, 21.0, 22.0, 23.0], None, false, 8000000000),
            ],
            sp(1, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![
                    1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 10.0, 11.0, 20.0, 21.0, 22.0, 23.0,
                ],
                Some(vec![
                    false, false, false, false, true, true, false, false, false, false, false,
                    false,
                ]),
            )]),
        ); // gap_then_overlap
        check(
            &[
                inp(vec![1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![10.0, 11.0, 12.0], None, false, 6000000000),
                inp(vec![20.0, 21.0, 22.0, 23.0], None, false, 8000000000),
            ],
            sp(1, Fill::Interpolate, -1),
            Ok(vec![(
                0,
                vec![
                    1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 11.0, 16.0, 21.0, 22.0, 23.0,
                ],
                None,
            )]),
        ); // gap_then_overlap
        check(
            &[
                inp(vec![1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![10.0, 11.0, 12.0], None, false, 6000000000),
                inp(vec![20.0, 21.0, 22.0, 23.0], None, false, 8000000000),
            ],
            sp(1, Fill::Masked, 2),
            Ok(vec![(
                0,
                vec![
                    1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 10.0, 11.0, 16.0, 21.0, 22.0, 23.0,
                ],
                Some(vec![
                    false, false, false, false, true, true, false, false, false, false, false,
                    false,
                ]),
            )]),
        ); // gap_then_overlap
        check(
            &[
                inp(vec![1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![10.0, 11.0, 12.0], None, false, 6000000000),
                inp(vec![20.0, 21.0, 22.0, 23.0], None, false, 8000000000),
            ],
            sp(1, Fill::Masked, 5),
            Ok(vec![(
                0,
                vec![
                    1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 10.0, 11.0, 16.0, 21.0, 22.0, 23.0,
                ],
                Some(vec![
                    false, false, false, false, true, true, false, false, false, false, false,
                    false,
                ]),
            )]),
        ); // gap_then_overlap
        check(
            &[
                inp(vec![1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![10.0, 11.0, 12.0], None, false, 6000000000),
                inp(vec![20.0, 21.0, 22.0, 23.0], None, false, 8000000000),
            ],
            sp(-1, Fill::Masked, 0),
            Ok(vec![
                (0, vec![1.0, 2.0, 3.0, 4.0], None),
                (6000000000, vec![10.0, 11.0, 12.0], None),
                (8000000000, vec![20.0, 21.0, 22.0, 23.0], None),
            ]),
        ); // gap_then_overlap
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(
                    vec![103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
                    None,
                    false,
                    3000000000,
                ),
                inp(
                    vec![206.0, 207.0, 208.0, 209.0, 210.0],
                    None,
                    false,
                    6000000000,
                ),
            ],
            sp(0, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 209.0, 210.0],
                Some(vec![
                    false, false, false, true, true, true, true, true, true, false, false,
                ]),
            )]),
        ); // chained_overlaps
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(
                    vec![103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
                    None,
                    false,
                    3000000000,
                ),
                inp(
                    vec![206.0, 207.0, 208.0, 209.0, 210.0],
                    None,
                    false,
                    6000000000,
                ),
            ],
            sp(0, Fill::Value(0.0), 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 209.0, 210.0],
                None,
            )]),
        ); // chained_overlaps
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(
                    vec![103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
                    None,
                    false,
                    3000000000,
                ),
                inp(
                    vec![206.0, 207.0, 208.0, 209.0, 210.0],
                    None,
                    false,
                    6000000000,
                ),
            ],
            sp(0, Fill::Latest, 0),
            Ok(vec![(
                0,
                vec![
                    0.0, 1.0, 2.0, 5.0, 5.0, 5.0, 108.0, 108.0, 108.0, 209.0, 210.0,
                ],
                None,
            )]),
        ); // chained_overlaps
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(
                    vec![103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
                    None,
                    false,
                    3000000000,
                ),
                inp(
                    vec![206.0, 207.0, 208.0, 209.0, 210.0],
                    None,
                    false,
                    6000000000,
                ),
            ],
            sp(0, Fill::Interpolate, 0),
            Ok(vec![(
                0,
                vec![
                    0.0, 1.0, 2.0, 29.5, 54.0, 78.5, 132.5, 157.0, 181.5, 209.0, 210.0,
                ],
                None,
            )]),
        ); // chained_overlaps
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(
                    vec![103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
                    None,
                    false,
                    3000000000,
                ),
                inp(
                    vec![206.0, 207.0, 208.0, 209.0, 210.0],
                    None,
                    false,
                    6000000000,
                ),
            ],
            sp(1, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![
                    0.0, 1.0, 2.0, 103.0, 104.0, 105.0, 206.0, 207.0, 208.0, 209.0, 210.0,
                ],
                None,
            )]),
        ); // chained_overlaps
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(
                    vec![103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
                    None,
                    false,
                    3000000000,
                ),
                inp(
                    vec![206.0, 207.0, 208.0, 209.0, 210.0],
                    None,
                    false,
                    6000000000,
                ),
            ],
            sp(1, Fill::Interpolate, -1),
            Ok(vec![(
                0,
                vec![
                    0.0, 1.0, 2.0, 28.0, 54.0, 80.0, 112.25, 144.5, 176.75, 209.0, 210.0,
                ],
                None,
            )]),
        ); // chained_overlaps
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(
                    vec![103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
                    None,
                    false,
                    3000000000,
                ),
                inp(
                    vec![206.0, 207.0, 208.0, 209.0, 210.0],
                    None,
                    false,
                    6000000000,
                ),
            ],
            sp(1, Fill::Masked, 2),
            Ok(vec![(
                0,
                vec![
                    0.0,
                    1.0,
                    2.0,
                    36.333333333333336,
                    70.66666666666667,
                    105.0,
                    139.33333333333334,
                    173.66666666666669,
                    208.0,
                    209.0,
                    210.0,
                ],
                None,
            )]),
        ); // chained_overlaps
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(
                    vec![103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
                    None,
                    false,
                    3000000000,
                ),
                inp(
                    vec![206.0, 207.0, 208.0, 209.0, 210.0],
                    None,
                    false,
                    6000000000,
                ),
            ],
            sp(1, Fill::Masked, 5),
            Ok(vec![(
                0,
                vec![
                    0.0, 1.0, 2.0, 28.0, 54.0, 80.0, 112.25, 144.5, 176.75, 209.0, 210.0,
                ],
                None,
            )]),
        ); // chained_overlaps
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(
                    vec![103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
                    None,
                    false,
                    3000000000,
                ),
                inp(
                    vec![206.0, 207.0, 208.0, 209.0, 210.0],
                    None,
                    false,
                    6000000000,
                ),
            ],
            sp(-1, Fill::Masked, 0),
            Ok(vec![
                (0, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None),
                (
                    3000000000,
                    vec![103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
                    None,
                ),
                (6000000000, vec![206.0, 207.0, 208.0, 209.0, 210.0], None),
            ]),
        ); // chained_overlaps
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    None,
                    false,
                    0,
                ),
                inp(vec![50.0, 51.0], None, false, 3000000000),
            ],
            sp(0, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 0.0, 0.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                Some(vec![
                    false, false, false, true, true, false, false, false, false, false,
                ]),
            )]),
        ); // contained_differs
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    None,
                    false,
                    0,
                ),
                inp(vec![50.0, 51.0], None, false, 3000000000),
            ],
            sp(0, Fill::Value(0.0), 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 0.0, 0.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // contained_differs
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    None,
                    false,
                    0,
                ),
                inp(vec![50.0, 51.0], None, false, 3000000000),
            ],
            sp(0, Fill::Latest, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 9.0, 9.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // contained_differs
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    None,
                    false,
                    0,
                ),
                inp(vec![50.0, 51.0], None, false, 3000000000),
            ],
            sp(0, Fill::Interpolate, 0),
            Ok(vec![(
                0,
                vec![
                    0.0,
                    1.0,
                    2.0,
                    22.666666666666664,
                    36.33333333333333,
                    5.0,
                    6.0,
                    7.0,
                    8.0,
                    9.0,
                ],
                None,
            )]),
        ); // contained_differs
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    None,
                    false,
                    0,
                ),
                inp(vec![50.0, 51.0], None, false, 3000000000),
            ],
            sp(1, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // contained_differs
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    None,
                    false,
                    0,
                ),
                inp(vec![50.0, 51.0], None, false, 3000000000),
            ],
            sp(1, Fill::Interpolate, -1),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // contained_differs
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    None,
                    false,
                    0,
                ),
                inp(vec![50.0, 51.0], None, false, 3000000000),
            ],
            sp(1, Fill::Masked, 2),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // contained_differs
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    None,
                    false,
                    0,
                ),
                inp(vec![50.0, 51.0], None, false, 3000000000),
            ],
            sp(1, Fill::Masked, 5),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // contained_differs
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    None,
                    false,
                    0,
                ),
                inp(vec![50.0, 51.0], None, false, 3000000000),
            ],
            sp(-1, Fill::Masked, 0),
            Ok(vec![
                (
                    0,
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    None,
                ),
                (3000000000, vec![50.0, 51.0], None),
            ]),
        ); // contained_differs
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![2.0, 3.0, 4.0], None, false, 2000000000),
            ],
            sp(0, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, false, false, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![2.0, 3.0, 4.0], None, false, 2000000000),
            ],
            sp(0, Fill::Value(0.0), 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, false, false, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![2.0, 3.0, 4.0], None, false, 2000000000),
            ],
            sp(0, Fill::Latest, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, false, false, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![2.0, 3.0, 4.0], None, false, 2000000000),
            ],
            sp(0, Fill::Interpolate, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, false, false, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![2.0, 3.0, 4.0], None, false, 2000000000),
            ],
            sp(1, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, false, false, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![2.0, 3.0, 4.0], None, false, 2000000000),
            ],
            sp(1, Fill::Interpolate, -1),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, false, false, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![2.0, 3.0, 4.0], None, false, 2000000000),
            ],
            sp(1, Fill::Masked, 2),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, false, false, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![2.0, 3.0, 4.0], None, false, 2000000000),
            ],
            sp(1, Fill::Masked, 5),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, false, false, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![2.0, 3.0, 4.0], None, false, 2000000000),
            ],
            sp(-1, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, false, false, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![9.0, 9.0], Some(vec![true, true]), true, 7000000000),
            ],
            sp(0, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, true, true, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_both_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![9.0, 9.0], Some(vec![true, true]), true, 7000000000),
            ],
            sp(0, Fill::Value(0.0), 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, true, true, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_both_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![9.0, 9.0], Some(vec![true, true]), true, 7000000000),
            ],
            sp(0, Fill::Latest, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, true, true, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_both_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![9.0, 9.0], Some(vec![true, true]), true, 7000000000),
            ],
            sp(0, Fill::Interpolate, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, true, true, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_both_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![9.0, 9.0], Some(vec![true, true]), true, 7000000000),
            ],
            sp(1, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, true, true, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_both_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![9.0, 9.0], Some(vec![true, true]), true, 7000000000),
            ],
            sp(1, Fill::Interpolate, -1),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, true, true, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_both_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![9.0, 9.0], Some(vec![true, true]), true, 7000000000),
            ],
            sp(1, Fill::Masked, 2),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, true, true, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_both_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![9.0, 9.0], Some(vec![true, true]), true, 7000000000),
            ],
            sp(1, Fill::Masked, 5),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                Some(vec![
                    false, false, true, true, false, false, false, true, false, false,
                ]),
            )]),
        ); // contained_both_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                    true,
                    0,
                ),
                inp(vec![9.0, 9.0], Some(vec![true, true]), true, 7000000000),
            ],
            sp(-1, Fill::Masked, 0),
            Ok(vec![
                (
                    0,
                    vec![0.0, 1.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0],
                    Some(vec![
                        false, false, true, true, false, false, false, true, false, false,
                    ]),
                ),
                (7000000000, vec![0.0, 0.0], Some(vec![true, true])),
            ]),
        ); // contained_both_masked
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                    Some(vec![false, false, false, false, true, true]),
                    true,
                    0,
                ),
                inp(
                    vec![4.0, 5.0, 6.0, 7.0],
                    Some(vec![false, true, false, false]),
                    true,
                    4000000000,
                ),
                inp(vec![20.0, 21.0], None, false, 10000000000),
            ],
            sp(0, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 6.0, 7.0, 0.0, 0.0, 20.0, 21.0],
                Some(vec![
                    false, false, false, false, true, true, false, false, true, true, false, false,
                ]),
            )]),
        ); // masked_overlap
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                    Some(vec![false, false, false, false, true, true]),
                    true,
                    0,
                ),
                inp(
                    vec![4.0, 5.0, 6.0, 7.0],
                    Some(vec![false, true, false, false]),
                    true,
                    4000000000,
                ),
                inp(vec![20.0, 21.0], None, false, 10000000000),
            ],
            sp(0, Fill::Value(0.0), 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 6.0, 7.0, 0.0, 0.0, 20.0, 21.0],
                Some(vec![
                    false, false, false, false, true, true, false, false, false, false, false,
                    false,
                ]),
            )]),
        ); // masked_overlap
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                    Some(vec![false, false, false, false, true, true]),
                    true,
                    0,
                ),
                inp(
                    vec![4.0, 5.0, 6.0, 7.0],
                    Some(vec![false, true, false, false]),
                    true,
                    4000000000,
                ),
                inp(vec![20.0, 21.0], None, false, 10000000000),
            ],
            sp(0, Fill::Latest, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 6.0, 7.0, 7.0, 7.0, 20.0, 21.0],
                Some(vec![
                    false, false, false, false, true, true, false, false, false, false, false,
                    false,
                ]),
            )]),
        ); // masked_overlap
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                    Some(vec![false, false, false, false, true, true]),
                    true,
                    0,
                ),
                inp(
                    vec![4.0, 5.0, 6.0, 7.0],
                    Some(vec![false, true, false, false]),
                    true,
                    4000000000,
                ),
                inp(vec![20.0, 21.0], None, false, 10000000000),
            ],
            sp(0, Fill::Interpolate, 0),
            Ok(vec![(
                0,
                vec![
                    0.0,
                    1.0,
                    2.0,
                    3.0,
                    0.0,
                    0.0,
                    6.0,
                    7.0,
                    11.333333333333332,
                    15.666666666666666,
                    20.0,
                    21.0,
                ],
                Some(vec![
                    false, false, false, false, true, true, false, false, false, false, false,
                    false,
                ]),
            )]),
        ); // masked_overlap
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                    Some(vec![false, false, false, false, true, true]),
                    true,
                    0,
                ),
                inp(
                    vec![4.0, 5.0, 6.0, 7.0],
                    Some(vec![false, true, false, false]),
                    true,
                    4000000000,
                ),
                inp(vec![20.0, 21.0], None, false, 10000000000),
            ],
            sp(1, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 6.0, 7.0, 0.0, 0.0, 20.0, 21.0],
                Some(vec![
                    false, false, false, false, true, true, false, false, true, true, false, false,
                ]),
            )]),
        ); // masked_overlap
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                    Some(vec![false, false, false, false, true, true]),
                    true,
                    0,
                ),
                inp(
                    vec![4.0, 5.0, 6.0, 7.0],
                    Some(vec![false, true, false, false]),
                    true,
                    4000000000,
                ),
                inp(vec![20.0, 21.0], None, false, 10000000000),
            ],
            sp(1, Fill::Interpolate, -1),
            Ok(vec![(
                0,
                vec![
                    0.0,
                    1.0,
                    2.0,
                    3.0,
                    0.0,
                    0.0,
                    6.0,
                    7.0,
                    11.333333333333332,
                    15.666666666666666,
                    20.0,
                    21.0,
                ],
                Some(vec![
                    false, false, false, false, true, true, false, false, false, false, false,
                    false,
                ]),
            )]),
        ); // masked_overlap
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                    Some(vec![false, false, false, false, true, true]),
                    true,
                    0,
                ),
                inp(
                    vec![4.0, 5.0, 6.0, 7.0],
                    Some(vec![false, true, false, false]),
                    true,
                    4000000000,
                ),
                inp(vec![20.0, 21.0], None, false, 10000000000),
            ],
            sp(1, Fill::Masked, 2),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 6.0, 7.0, 0.0, 0.0, 20.0, 21.0],
                Some(vec![
                    false, false, false, false, true, true, false, false, true, true, false, false,
                ]),
            )]),
        ); // masked_overlap
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                    Some(vec![false, false, false, false, true, true]),
                    true,
                    0,
                ),
                inp(
                    vec![4.0, 5.0, 6.0, 7.0],
                    Some(vec![false, true, false, false]),
                    true,
                    4000000000,
                ),
                inp(vec![20.0, 21.0], None, false, 10000000000),
            ],
            sp(1, Fill::Masked, 5),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 6.0, 7.0, 0.0, 0.0, 20.0, 21.0],
                Some(vec![
                    false, false, false, false, true, true, false, false, true, true, false, false,
                ]),
            )]),
        ); // masked_overlap
        check(
            &[
                inp(
                    vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                    Some(vec![false, false, false, false, true, true]),
                    true,
                    0,
                ),
                inp(
                    vec![4.0, 5.0, 6.0, 7.0],
                    Some(vec![false, true, false, false]),
                    true,
                    4000000000,
                ),
                inp(vec![20.0, 21.0], None, false, 10000000000),
            ],
            sp(-1, Fill::Masked, 0),
            Ok(vec![
                (
                    0,
                    vec![0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 6.0, 7.0],
                    Some(vec![false, false, false, false, true, true, false, false]),
                ),
                (10000000000, vec![20.0, 21.0], None),
            ]),
        ); // masked_overlap
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 5003000000),
            ],
            sp(0, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_late
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 5003000000),
            ],
            sp(0, Fill::Value(0.0), 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_late
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 5003000000),
            ],
            sp(0, Fill::Latest, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_late
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 5003000000),
            ],
            sp(0, Fill::Interpolate, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_late
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 5003000000),
            ],
            sp(1, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_late
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 5003000000),
            ],
            sp(1, Fill::Interpolate, -1),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_late
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 5003000000),
            ],
            sp(1, Fill::Masked, 2),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_late
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 5003000000),
            ],
            sp(1, Fill::Masked, 5),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_late
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 5003000000),
            ],
            sp(-1, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_late
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4998000000),
            ],
            sp(0, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_early
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4998000000),
            ],
            sp(0, Fill::Value(0.0), 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_early
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4998000000),
            ],
            sp(0, Fill::Latest, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_early
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4998000000),
            ],
            sp(0, Fill::Interpolate, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_early
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4998000000),
            ],
            sp(1, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_early
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4998000000),
            ],
            sp(1, Fill::Interpolate, -1),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_early
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4998000000),
            ],
            sp(1, Fill::Masked, 2),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_early
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4998000000),
            ],
            sp(1, Fill::Masked, 5),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_early
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4998000000),
            ],
            sp(-1, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // aligned_early
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4300000000),
            ],
            sp(0, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // misaligned
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4300000000),
            ],
            sp(0, Fill::Value(0.0), 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // misaligned
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4300000000),
            ],
            sp(0, Fill::Latest, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // misaligned
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4300000000),
            ],
            sp(0, Fill::Interpolate, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // misaligned
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4300000000),
            ],
            sp(1, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // misaligned
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4300000000),
            ],
            sp(1, Fill::Interpolate, -1),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // misaligned
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4300000000),
            ],
            sp(1, Fill::Masked, 2),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // misaligned
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4300000000),
            ],
            sp(1, Fill::Masked, 5),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                None,
            )]),
        ); // misaligned
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0], None, false, 4300000000),
            ],
            sp(-1, Fill::Masked, 0),
            Ok(vec![
                (0, vec![0.0, 1.0, 2.0, 3.0, 4.0], None),
                (4300000000, vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0], None),
            ]),
        ); // misaligned
        check(
            &[
                inp(vec![1.0], None, false, 0),
                inp(vec![1.0, 2.0, 3.0], None, false, 0),
            ],
            sp(0, Fill::Masked, 0),
            Ok(vec![(0, vec![1.0, 2.0, 3.0], None)]),
        ); // short_overlap
        check(
            &[
                inp(vec![1.0], None, false, 0),
                inp(vec![1.0, 2.0, 3.0], None, false, 0),
            ],
            sp(0, Fill::Value(0.0), 0),
            Ok(vec![(0, vec![1.0, 2.0, 3.0], None)]),
        ); // short_overlap
        check(
            &[
                inp(vec![1.0], None, false, 0),
                inp(vec![1.0, 2.0, 3.0], None, false, 0),
            ],
            sp(0, Fill::Latest, 0),
            Ok(vec![(0, vec![1.0, 2.0, 3.0], None)]),
        ); // short_overlap
        check(
            &[
                inp(vec![1.0], None, false, 0),
                inp(vec![1.0, 2.0, 3.0], None, false, 0),
            ],
            sp(0, Fill::Interpolate, 0),
            Ok(vec![(0, vec![1.0, 2.0, 3.0], None)]),
        ); // short_overlap
        check(
            &[
                inp(vec![1.0], None, false, 0),
                inp(vec![1.0, 2.0, 3.0], None, false, 0),
            ],
            sp(1, Fill::Masked, 0),
            Ok(vec![(0, vec![1.0, 2.0, 3.0], None)]),
        ); // short_overlap
        check(
            &[
                inp(vec![1.0], None, false, 0),
                inp(vec![1.0, 2.0, 3.0], None, false, 0),
            ],
            sp(1, Fill::Interpolate, -1),
            Ok(vec![(0, vec![1.0, 2.0, 3.0], None)]),
        ); // short_overlap
        check(
            &[
                inp(vec![1.0], None, false, 0),
                inp(vec![1.0, 2.0, 3.0], None, false, 0),
            ],
            sp(1, Fill::Masked, 2),
            Ok(vec![(0, vec![1.0, 2.0, 3.0], None)]),
        ); // short_overlap
        check(
            &[
                inp(vec![1.0], None, false, 0),
                inp(vec![1.0, 2.0, 3.0], None, false, 0),
            ],
            sp(1, Fill::Masked, 5),
            Ok(vec![(0, vec![1.0, 2.0, 3.0], None)]),
        ); // short_overlap
        check(
            &[
                inp(vec![1.0], None, false, 0),
                inp(vec![1.0, 2.0, 3.0], None, false, 0),
            ],
            sp(-1, Fill::Masked, 0),
            Ok(vec![(0, vec![1.0, 2.0, 3.0], None)]),
        ); // short_overlap
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(vec![70.0, 71.0], None, false, 4000000000),
            ],
            sp(0, Fill::Masked, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 0.0, 0.0],
                Some(vec![false, false, false, false, true, true]),
            )]),
        ); // interp_beyond
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(vec![70.0, 71.0], None, false, 4000000000),
            ],
            sp(0, Fill::Value(0.0), 0),
            Ok(vec![(0, vec![0.0, 1.0, 2.0, 3.0, 0.0, 0.0], None)]),
        ); // interp_beyond
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(vec![70.0, 71.0], None, false, 4000000000),
            ],
            sp(0, Fill::Latest, 0),
            Ok(vec![(0, vec![0.0, 1.0, 2.0, 3.0, 5.0, 5.0], None)]),
        ); // interp_beyond
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(vec![70.0, 71.0], None, false, 4000000000),
            ],
            sp(0, Fill::Interpolate, 0),
            Ok(vec![(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 26.666666666666668, 48.333333333333336],
                None,
            )]),
        ); // interp_beyond
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(vec![70.0, 71.0], None, false, 4000000000),
            ],
            sp(1, Fill::Masked, 0),
            Ok(vec![(0, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None)]),
        ); // interp_beyond
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(vec![70.0, 71.0], None, false, 4000000000),
            ],
            sp(1, Fill::Interpolate, -1),
            Ok(vec![(0, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None)]),
        ); // interp_beyond
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(vec![70.0, 71.0], None, false, 4000000000),
            ],
            sp(1, Fill::Masked, 2),
            Ok(vec![(0, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None)]),
        ); // interp_beyond
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(vec![70.0, 71.0], None, false, 4000000000),
            ],
            sp(1, Fill::Masked, 5),
            Ok(vec![(0, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None)]),
        ); // interp_beyond
        check(
            &[
                inp(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None, false, 0),
                inp(vec![70.0, 71.0], None, false, 4000000000),
            ],
            sp(-1, Fill::Masked, 0),
            Ok(vec![
                (0, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], None),
                (4000000000, vec![70.0, 71.0], None),
            ]),
        ); // interp_beyond
    }

    #[test]
    fn samples() {
        assert!(f32::linspace_inner(0.0, 1.0, 0).is_empty());
        assert_eq!(f32::linspace_inner(0.0, 4.0, 3), vec![1.0, 2.0, 3.0]);
        assert_eq!(linspace32(2.0, 5.0, 1), vec![2.0]);
        assert!(linspace32(2.0, 5.0, 0).is_empty());
        assert_eq!(i32::linspace_inner(0, 10, 4), vec![2, 4, 6, 8]);
        assert!(!1i16.is_nan() && !1i64.is_inf());
        assert!(f32::NAN.is_nan() && Sample::is_inf(f32::INFINITY));
        assert!(Sample::is_nan(f64::NAN) && Sample::is_inf(f64::NEG_INFINITY));
    }

    #[test]
    fn invalid_specs_and_traces() {
        let a = [1.0, 2.0];
        let mut s = sp(1, Fill::Masked, -2);
        assert!(merge(&[tr(&a, 0, 0)], &s).is_err());
        s.interpolation_samples = 0;
        s.misalignment_threshold = f64::NAN;
        assert!(merge(&[tr(&a, 0, 0)], &s).is_err());
        let s = sp(0, Fill::Masked, 0);
        let mut bad = tr(&a, 0, 0);
        bad.sampling_rate = 0.0;
        assert!(merge(&[bad], &s).is_err());
        let mask = [true];
        let mut bad = tr(&a, 0, 0);
        bad.mask = Some(&mask);
        assert!(merge(&[bad], &s).is_err());
        let mut other = tr(&a, 5 * S, 0);
        other.sampling_rate = 2.0;
        assert!(merge(&[tr(&a, 0, 0), other], &s).is_err());
        // Too far apart for the sample count.
        let far = tr(&a, i64::MAX / 2, 0);
        assert!(merge(&[tr(&a, 0, 0), far], &s).is_err());
        assert!(merge::<f64>(&[], &s).unwrap().is_empty());
    }

    #[test]
    fn interpolation_from_a_masked_sample_is_masked() {
        // ObsPy 1.5.2: Stream.merge(method=1, interpolation_samples=2).
        check(
            &[
                inp(vec![1.0, 2.0, 3.0, 4.0], None, false, 0),
                inp(
                    vec![30.0, 31.0, 32.0, 33.0],
                    Some(vec![false, false, true, false]),
                    true,
                    2 * S,
                ),
            ],
            sp(1, Fill::Masked, 2),
            Ok(vec![(
                0,
                vec![1.0, 2.0, 0.0, 0.0, 0.0, 33.0],
                Some(vec![false, false, true, true, true, false]),
            )]),
        );
    }
}
