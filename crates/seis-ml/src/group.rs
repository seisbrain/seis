//! SeisBench's ``GroupingHelper`` with ``grouping="instrument"``: the
//! traces of each instrument ([`TraceId::instrument`]) are aligned to the sample
//! grid, the times some component covers are split into intervals,
//! intervals shorter than a window are merged or dropped by SeisBench's
//! greedy rule, and each interval becomes one [`Stretch`]: an array, and
//! which samples of which traces fill it. All of it needs the times of the
//! traces ([`Span`]), not their samples.

use std::collections::HashMap;
use std::ops::Range;

use seis_waveform::time::{self, key};
use seis_waveform::trim::Segment;

use crate::error::{MlError, Result};
use crate::npsort;
use crate::spec::ModelSpec;
use crate::stream::{Notes, TraceId};

/// Where a trace lies: all of it but its samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Span {
    /// Position of its id in the stream's ids.
    pub id: usize,
    /// ``stats.starttime`` (ns).
    pub start: i64,
    /// ``stats.sampling_rate`` (Hz).
    pub sampling_rate: f64,
    /// Number of samples.
    pub npts: usize,
    /// ``stats.t_offset``, set by SeisBench's alignment (0 before).
    pub t_offset: f64,
}

impl Span {
    /// ``stats.endtime`` (ns).
    pub fn end(&self) -> Result<i64> {
        Ok(time::endtime(self.start, self.npts, self.sampling_rate)?)
    }

    /// Its time axis.
    #[must_use]
    pub fn segment(&self) -> Segment {
        Segment {
            start: self.start,
            npts: self.npts,
            sampling_rate: self.sampling_rate,
        }
    }
}

/// Component letter to network input row (``_build_comp_dict``).
pub type CompDict = HashMap<char, usize>;

/// The component rows of `order`, with 1 for N and 2 for E (and the
/// reverse) when `flexible`.
#[must_use]
pub fn comp_dict(order: &str, flexible: bool) -> CompDict {
    let mut d: CompDict = order.chars().enumerate().map(|(i, c)| (c, i)).collect();
    if flexible {
        for (a, b) in [('1', 'N'), ('2', 'E')] {
            if let Some(&i) = d.get(&a) {
                d.insert(b, i);
            } else if let Some(&i) = d.get(&b) {
                d.insert(a, i);
            }
        }
    }
    d
}

/// Instruments with both 1 and N, or both 2 and E, among `traces` (SeisBench
/// warns about each), when `flexible`.
#[must_use]
pub fn both_horizontals(
    traces: &[Span],
    ids: &[TraceId],
    comp: &CompDict,
    flexible: bool,
) -> Vec<String> {
    if !flexible {
        return Vec::new();
    }
    let mut seen: HashMap<String, Vec<char>> = HashMap::new();
    for t in traces {
        let c = ids[t.id].component();
        if comp.contains_key(&c) && t.npts > 0 {
            seen.entry(ids[t.id].instrument()).or_default().push(c);
        }
    }
    let mut out: Vec<String> = seen
        .into_iter()
        .filter(|(_, cs)| {
            [('1', 'N'), ('2', 'E')]
                .iter()
                .any(|(a, b)| cs.contains(a) && cs.contains(b))
        })
        .map(|(i, _)| i)
        .collect();
    out.sort();
    out
}

/// ``_align_fractional_samples``: moves the start to the nearest point of
/// the grid ``k / sampling_rate`` counted from 1970 and records the shift
/// in ``t_offset``.
pub fn align(t: &Span) -> Result<Span> {
    let ts = time::timestamp(t.start);
    let sr = t.sampling_rate;
    let aligned = (ts * sr).round_ties_even() / sr;
    Ok(Span {
        t_offset: ts - aligned,
        start: time::add(0, aligned)?,
        ..*t
    })
}

/// ``_bin_search_idx``: the last coordinate not after `t` (0 if none).
fn bin_search(coords: &[i64], t: i64) -> usize {
    debug_assert!(!coords.is_empty());
    let (mut lo, mut hi) = (0, coords.len());
    while hi - lo != 1 {
        let m = (hi + lo) / 2;
        if key(coords[m]) > key(t) {
            hi = m;
        } else {
            lo = m;
        }
    }
    lo
}

/// The error SeisBench's ``IndexError`` in the interval merge becomes
/// (possible only once a merge has moved coordinates out of order).
fn index_error() -> MlError {
    MlError::input(
        "the coverage of the traces cannot be split into intervals (SeisBench fails with an IndexError)",
    )
}

/// Element `i`, or [`index_error`].
fn at<T: Copy>(v: &[T], i: usize) -> Result<T> {
    v.get(i).copied().ok_or_else(index_error)
}

/// The coverage of one group: `covered[segment][station]` between the
/// times `coords` (one more than the segments).
#[derive(Debug, Clone, PartialEq)]
pub struct Coverage {
    pub coords: Vec<i64>,
    pub covered: Vec<Vec<bool>>,
}

/// One interval: the stations active in it and its times.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Interval {
    pub stations: Vec<usize>,
    pub t0: i64,
    pub t1: i64,
}

impl Coverage {
    fn column(&self, p: usize) -> Result<&[bool]> {
        self.covered
            .get(p)
            .map(Vec::as_slice)
            .ok_or_else(index_error)
    }

    fn same(&self, a: usize, b: usize) -> Result<bool> {
        Ok(self.column(a)? == self.column(b)?)
    }

    /// ``encompassing_interval``.
    fn encompassing(&self, t0: i64, t1: i64) -> Result<(usize, usize)> {
        let mut p0 = bin_search(&self.coords, t0);
        while p0 > 0 && self.same(p0 - 1, p0)? {
            p0 -= 1;
        }
        let mut p1 = bin_search(&self.coords, t1);
        if key(self.coords[p1]) != key(t1) {
            p1 += 1;
        }
        while p1 + 1 < self.covered.len() && self.same(p1 + 1, p1)? {
            p1 += 1;
        }
        Ok((p0, p1))
    }

    /// Stations covered in every segment of `p0..p1` (``np.all`` over an
    /// empty range is true).
    fn merged_cover(&self, p0: usize, p1: usize) -> Vec<bool> {
        let n = self.covered.first().map_or(0, Vec::len);
        let end = p1.min(self.covered.len());
        (0..n)
            .map(|s| (p0..end).all(|p| self.covered[p][s]))
            .collect()
    }

    /// ``merge_costs``: station seconds lost by merging the interval.
    fn merge_costs(&self, t0: i64, t1: i64, min_len: f64) -> Result<f64> {
        let first = self.coords[0];
        let last = self.coords[self.coords.len() - 1];
        if key(t0) < key(first) || key(t1) > key(last) {
            return Ok(f64::INFINITY);
        }
        let (p0, p1) = self.encompassing(t0, t1)?;
        let merged = self.merged_cover(p0, p1);
        if !merged.iter().any(|&m| m) {
            return Ok(f64::INFINITY);
        }
        let n_merged = merged.iter().filter(|&&m| m).count() as i64;
        let mut cost = 0.0;
        for p in p0..p1 {
            let (c0, c1) = (at(&self.coords, p)?, at(&self.coords, p + 1)?);
            let delta_t = if time::sub(t0, c0) > min_len {
                time::sub(t0, time::add(c1, -min_len)?)
            } else if time::sub(c1, t1) > min_len {
                time::sub(t1, time::add(c0, min_len)?)
            } else {
                time::sub(c1, c0)
            };
            let n_cov = self.column(p)?.iter().filter(|&&c| c).count() as i64;
            cost += delta_t * (n_cov - n_merged) as f64;
        }
        Ok(cost)
    }

    /// ``merge_interval``.
    fn merge_interval(&mut self, t0: i64, t1: i64, min_len: f64) -> Result<()> {
        let (p0, p1) = self.encompassing(t0, t1)?;
        let merged = self.merged_cover(p0, p1);
        for p in p0..p1 {
            let (c0, c1) = (at(&self.coords, p)?, at(&self.coords, p + 1)?);
            if time::sub(t0, c0) > min_len {
                self.coords[p + 1] = t0;
            } else if time::sub(c1, t1) > min_len {
                self.coords[p] = t1;
            } else {
                self.column(p)?;
                self.covered[p].clone_from(&merged);
            }
        }
        Ok(())
    }

    /// ``fix_interval_if_necessary`` of the run of segments starting at
    /// `start` and ending at coordinate `end`.
    fn fix(&mut self, start: usize, end: usize, min_len: f64, warned: &mut bool) -> Result<()> {
        let t0 = at(&self.coords, start)?;
        let t1 = at(&self.coords, end)?;
        if !(self.column(start)?.iter().any(|&a| a) && time::sub(t1, t0) < min_len) {
            return Ok(());
        }
        *warned = true;
        let mut cands = Vec::new();
        for p in (0..=start).rev() {
            if time::sub(t1, self.coords[p]) > min_len {
                break;
            }
            cands.push(self.coords[p]);
        }
        for &c in &self.coords[start + 1..] {
            if time::sub(c, t0) > min_len {
                break;
            }
            cands.push(time::add(c, -min_len)?);
        }
        let cands = npsort::unique(&cands);
        let mut best: Option<(usize, f64)> = None;
        for (i, &t) in cands.iter().enumerate() {
            let c = self.merge_costs(t, time::add(t, min_len)?, min_len)?;
            if best.is_none_or(|(_, b)| c < b) {
                best = Some((i, c));
            }
        }
        match best {
            Some((i, c)) if c.is_finite() => {
                let t = cands[i];
                self.merge_interval(t, time::add(t, min_len)?, min_len)
            }
            _ => {
                // ``act &= False``: only the run's first segment is cleared.
                self.covered[start].iter_mut().for_each(|a| *a = false);
                Ok(())
            }
        }
    }

    /// ``_merge_intervals``: SeisBench's greedy merge of runs shorter than
    /// `min_len` seconds. Returns whether any run was too short.
    pub fn merge_short(&mut self, min_len: f64) -> Result<bool> {
        let mut warned = false;
        let n = self.covered.len();
        let mut start = 0;
        for i in 1..n {
            if self.same(start, i)? {
                continue;
            }
            self.fix(start, i, min_len, &mut warned)?;
            start = i;
        }
        self.fix(start, n, min_len, &mut warned)?;
        Ok(warned)
    }

    /// The runs of equal coverage with an active station.
    pub fn intervals(&self) -> Result<Vec<Interval>> {
        let mut out = Vec::new();
        let n = self.covered.len();
        let mut start = 0;
        let emit = |out: &mut Vec<Interval>, start: usize, end: usize| -> Result<()> {
            let act = self.column(start)?;
            if act.iter().any(|&a| a) {
                out.push(Interval {
                    stations: (0..act.len()).filter(|&s| act[s]).collect(),
                    t0: at(&self.coords, start)?,
                    t1: at(&self.coords, end)?,
                });
            }
            Ok(())
        };
        for i in 1..n {
            if self.same(start, i)? {
                continue;
            }
            emit(&mut out, start, i)?;
            start = i;
        }
        if n > 0 {
            emit(&mut out, start, n)?;
        }
        Ok(out)
    }
}

/// ``_get_intervals`` of one instrument's aligned traces: the coordinates
/// are the start and end times of all of them, the coverage that of the
/// component traces (any component, or all if `strict`).
pub fn coverage(
    traces: &[Span],
    ids: &[TraceId],
    comp: &CompDict,
    strict: bool,
) -> Result<Option<Coverage>> {
    let mut times = Vec::with_capacity(2 * traces.len());
    times.extend(traces.iter().map(|t| t.start));
    for t in traces {
        times.push(t.end()?);
    }
    let coords = npsort::unique(&times);
    if coords.len() <= 1 {
        return Ok(None);
    }
    let n_comp = comp.values().max().map_or(0, |m| m + 1);
    let segs = coords.len() - 1;
    let mut by_comp = vec![vec![false; n_comp]; segs];
    for t in traces {
        let Some(&c) = comp.get(&ids[t.id].component()) else {
            continue;
        };
        let p0 = bin_search(&coords, t.start);
        let p1 = bin_search(&coords, t.end()?);
        for seg in &mut by_comp[p0..p1.max(p0)] {
            seg[c] = true;
        }
    }
    let covered = by_comp
        .into_iter()
        .map(|cs| {
            vec![if strict {
                cs.iter().all(|&c| c)
            } else {
                cs.iter().any(|&c| c)
            }]
        })
        .collect();
    Ok(Some(Coverage { coords, covered }))
}

/// A trace cut to an interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sliced {
    /// Its position among the traces.
    pub trace: usize,
    /// Its first sample in the interval.
    pub first: usize,
    /// What of it is in the interval.
    pub span: Span,
}

/// Python 2 rounding (halves away from zero) of SeisBench's ``_round_py2``.
fn round_py2(x: f64) -> f64 {
    if x > 0.0 {
        (x + 0.5).floor()
    } else {
        (x - 0.5).ceil()
    }
}

/// The traces of an instrument, to be cut to one interval after the other
/// without a look at all of them.
#[derive(Debug)]
pub struct Slicer<'a> {
    traces: &'a [Span],
    /// Those of each id by start: the position, the start and the last end so
    /// far (ns), a sample wider than they are.
    by_start: Vec<Vec<(usize, i64, i64)>>,
}

impl<'a> Slicer<'a> {
    pub fn new(traces: &'a [Span]) -> Result<Self> {
        let mut of: HashMap<usize, usize> = HashMap::new();
        let mut by_start: Vec<Vec<(usize, i64, i64)>> = Vec::new();
        for (i, t) in traces.iter().enumerate() {
            let k = *of.entry(t.id).or_insert(by_start.len());
            if k == by_start.len() {
                by_start.push(Vec::new());
            }
            let sample = (1e9 * time::delta(t.sampling_rate)).ceil() as i64;
            let (start, end) = (t.start, t.end()?);
            by_start[k].push((i, start.saturating_sub(sample), end.saturating_add(sample)));
        }
        for traces in &mut by_start {
            traces.sort_by_key(|t| t.1);
            let mut last = i64::MIN;
            for (_, _, end) in traces {
                last = last.max(*end);
                *end = last;
            }
        }
        Ok(Self { traces, by_start })
    }

    /// The positions of the traces that may have samples in `t0..t1`, and some
    /// that do not, in order.
    fn within(&self, t0: i64, t1: i64) -> Vec<usize> {
        let of = |traces: &Vec<(usize, i64, i64)>| {
            let from = traces.partition_point(|t| t.2 < t0);
            let to = traces.partition_point(|t| t.1 <= t1).max(from);
            traces[from..to].iter().map(|t| t.0).collect::<Vec<_>>()
        };
        let mut out: Vec<usize> = self.by_start.iter().flat_map(of).collect();
        out.sort_unstable();
        out
    }

    /// SeisBench's ``stream_slice``: the samples of each trace nearest to
    /// `t0..t1`, the times first snapped to the samples of the first trace.
    /// Traces left with fewer than two samples at the start are skipped.
    pub fn slice(&self, t0: i64, t1: i64) -> Result<Vec<Sliced>> {
        let Some(first) = self.traces.first() else {
            return Err(MlError::input("Stream is empty and cannot be sliced."));
        };
        if key(t0) >= key(t1) {
            return Err(MlError::input("starttime must be earlier than endtime."));
        }
        let (fsr, fdelta) = (first.sampling_rate, time::delta(first.sampling_rate));
        let start = time::add(
            first.start,
            round_py2(time::sub(t0, first.start) * fsr) * fdelta,
        )?;
        let fend = first.end()?;
        let end = time::add(fend, round_py2(time::sub(t1, fend) * fsr) * fdelta)?;
        let mut out = Vec::new();
        for trace in self.within(start, end) {
            let t = &self.traces[trace];
            let sr = t.sampling_rate;
            let npts = t.npts as i64;
            let s0 = (round_py2(time::sub(start, t.start) * sr) as i64).max(0);
            if s0 >= npts - 1 {
                continue;
            }
            let slice_start = time::add(t.start, s0 as f64 * time::delta(sr))?;
            let s1 = (round_py2(time::sub(end, slice_start) * sr) as i64 + s0 + 1).min(npts);
            if s1 - s0 <= 0 {
                continue;
            }
            out.push(Sliced {
                trace,
                first: s0 as usize,
                span: Span {
                    start: slice_start,
                    npts: (s1 - s0) as usize,
                    ..*t
                },
            });
        }
        Ok(out)
    }
}

/// Samples of a trace in a [`Stretch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Part {
    /// The trace (its position among them) and the first sample of it.
    pub trace: usize,
    pub first: usize,
    /// The component of the network, and the sample of the stretch.
    pub row: usize,
    pub at: usize,
    /// How many samples.
    pub count: usize,
}

/// The array of one group (SeisBench's ``stream_to_array``): the components
/// in network order from the earliest start to the latest end, zeros where
/// no trace has data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stretch {
    /// A trace id of the instrument (index into the ids).
    pub id: usize,
    /// Its start (ns), shifted by the mean offset of the component traces.
    pub start: i64,
    pub samples: usize,
    /// In order: later parts overwrite earlier ones.
    pub parts: Vec<Part>,
    /// The samples whose predictions are kept.
    pub keep: Range<usize>,
}

/// The [`Stretch`] of the sliced traces of one group. `None` when the group
/// has no component trace (SeisBench fails there).
pub fn stretch(group: &[Sliced], ids: &[TraceId], comp: &CompDict) -> Result<Option<Stretch>> {
    let Some(first) = group.first() else {
        return Ok(None);
    };
    let sr = first.span.sampling_rate;
    let mut t_start = first.span.start;
    let mut t_end = first.span.end()?;
    for g in &group[1..] {
        let end = g.span.end()?;
        // Python's min and max keep the first of equal values.
        if key(g.span.start) < key(t_start) {
            t_start = g.span.start;
        }
        if key(end) > key(t_end) {
            t_end = end;
        }
    }
    // SeisBench fills an array of one sample more and cuts that off.
    let filled = (time::sub(t_end, t_start) * sr) as usize + 2;
    let samples = filled - 1;
    let mut parts = Vec::with_capacity(group.len());
    let mut offsets = Vec::with_capacity(group.len());
    for g in group {
        let at = (time::sub(g.span.start, t_start) * sr) as usize;
        let Some(&row) = comp.get(&ids[g.span.id].component()) else {
            continue;
        };
        // numpy fails to broadcast a trace that its rounded extent cuts.
        if at.saturating_add(g.span.npts) > filled {
            return Err(MlError::input(format!(
                "{} starting {} ns after its group does not fit the group's {filled} \
                 samples at {sr} Hz (SeisBench fails here too)",
                ids[g.span.id].dotted(),
                time::sub(g.span.start, t_start) * 1e9,
            )));
        }
        parts.push(Part {
            trace: g.trace,
            first: g.first,
            row,
            at,
            count: g.span.npts.min(samples.saturating_sub(at)),
        });
        offsets.push(g.span.t_offset);
    }
    if offsets.is_empty() {
        return Ok(None);
    }
    Ok(Some(Stretch {
        id: first.span.id,
        start: time::add(t_start, seis_waveform::sum::mean(&offsets))?,
        samples,
        parts,
        keep: 0..samples,
    }))
}

/// The arrays SeisBench annotates: the groups of at least a window of
/// samples, by instrument in order of first appearance, then by time. What
/// it would warn about goes into `notes`.
pub fn stretches(
    traces: &[Span],
    ids: &[TraceId],
    spec: &ModelSpec,
    strict: bool,
    flexible: bool,
    notes: &mut Notes,
) -> Result<Vec<Stretch>> {
    let comp = comp_dict(&spec.component_order, flexible);
    notes.both_horizontals = both_horizontals(traces, ids, &comp, flexible);
    let min_len = (spec.in_samples - 1) as f64 / spec.sampling_rate;
    let mut out = Vec::new();
    for members in instruments(traces, ids) {
        let aligned = members
            .iter()
            .map(|&i| align(&traces[i]))
            .collect::<Result<Vec<Span>>>()?;
        let Some(mut cov) = coverage(&aligned, ids, &comp, strict)? else {
            continue;
        };
        notes.short_fragments |= cov.merge_short(min_len)?;
        let slicer = Slicer::new(&aligned)?;
        for iv in cov.intervals()? {
            let cut = slicer.slice(iv.t0, iv.t1)?;
            let Some(mut s) = stretch(&cut, ids, &comp)? else {
                continue;
            };
            if s.samples < spec.in_samples {
                notes.short_fragments = true;
                continue;
            }
            for p in &mut s.parts {
                p.trace = members[p.trace];
            }
            out.push(s);
        }
    }
    Ok(out)
}

/// The traces of each instrument in order of first appearance
/// (``_group_instrument``'s pre-groups), as indices into `traces`.
#[must_use]
pub fn instruments(traces: &[Span], ids: &[TraceId]) -> Vec<Vec<usize>> {
    alike(traces, |t| ids[t.id].instrument())
}

/// Those of each station ([`TraceId::site`]).
#[must_use]
pub fn stations(traces: &[Span], ids: &[TraceId]) -> Vec<Vec<usize>> {
    alike(traces, |t| ids[t.id].site())
}

fn alike(traces: &[Span], key: impl Fn(&Span) -> String) -> Vec<Vec<usize>> {
    let mut pos: HashMap<String, usize> = HashMap::new();
    let mut out: Vec<Vec<usize>> = Vec::new();
    for (i, t) in traces.iter().enumerate() {
        let k = *pos.entry(key(t)).or_insert_with(|| {
            out.push(Vec::new());
            out.len() - 1
        });
        out[k].push(i);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: i64 = 1_000_000_000;

    fn tr(id: usize, start: i64, npts: usize) -> Span {
        Span {
            id,
            start,
            sampling_rate: 1.0,
            npts,
            t_offset: 0.0,
        }
    }

    fn ids() -> Vec<TraceId> {
        ["HHZ", "HHN", "HH1", "HHE", "HHX"]
            .iter()
            .map(|c| TraceId {
                network: "XX".into(),
                station: "A".into(),
                location: String::new(),
                channel: (*c).into(),
            })
            .collect()
    }

    #[test]
    fn comp_dicts() {
        let d = comp_dict("ZNE", true);
        assert_eq!((d[&'1'], d[&'2'], d[&'N']), (1, 2, 1));
        let d = comp_dict("Z12", true);
        assert_eq!((d[&'N'], d[&'E']), (1, 2));
        let d = comp_dict("ZNE", false);
        assert!(!d.contains_key(&'1'));
        let ids = ids();
        let t = [tr(0, 0, 3), tr(1, 0, 3), tr(2, 0, 3)];
        let comp = comp_dict("ZNE", true);
        assert_eq!(both_horizontals(&t, &ids, &comp, true), ["XX.A..HH"]);
        assert!(both_horizontals(&t[..2], &ids, &comp, true).is_empty());
        assert!(both_horizontals(&t, &ids, &comp, false).is_empty());
    }

    #[test]
    fn aligns_to_the_grid() {
        let mut t = tr(0, 123_456_789, 3);
        t.sampling_rate = 100.0;
        let t = align(&t).unwrap();
        assert_eq!(t.start, 120_000_000);
        assert!((t.t_offset - 0.003_456_789).abs() < 1e-15);
        // Far from 1970 the grid point is the float's, within a microsecond.
        let mut t = tr(0, 1_700_000_000 * S + 123_456_789, 3);
        t.sampling_rate = 100.0;
        let t = align(&t).unwrap();
        assert_eq!(key(t.start), key(1_700_000_000 * S + 120_000_000));
        assert!((t.t_offset - 0.003_456_789).abs() < 1e-6);
    }

    #[test]
    fn bin_search_and_round() {
        let c = [0, 10 * S, 20 * S];
        assert_eq!(bin_search(&c, -S), 0);
        assert_eq!(bin_search(&c, 10 * S), 1);
        assert_eq!(bin_search(&c, 15 * S), 1);
        assert_eq!(bin_search(&c, 30 * S), 2);
        assert_eq!(
            (round_py2(2.5), round_py2(-2.5), round_py2(0.0)),
            (3.0, -3.0, 0.0)
        );
        assert!(at::<i64>(&[], 0).is_err());
    }

    #[test]
    fn interval_index_errors_are_typed() {
        // Coordinates that end before the coverage does: SeisBench indexes
        // past them (IndexError); here a typed error.
        let c = Coverage {
            coords: vec![0],
            covered: vec![vec![true]],
        };
        let e = c.intervals().unwrap_err();
        assert!(e.to_string().contains("IndexError"), "{e}");
        let mut c = Coverage {
            coords: vec![0, S],
            covered: vec![vec![true], vec![false]],
        };
        assert!(c.merge_short(10.0).is_err());
    }

    #[test]
    fn coverage_and_intervals() {
        let ids = ids();
        let comp = comp_dict("ZNE", true);
        // Z covers 0..100 s, N 50..250 s, X (no component) 300..400 s.
        let t = [tr(0, 0, 101), tr(1, 50 * S, 201), tr(4, 300 * S, 101)];
        let c = coverage(&t, &ids, &comp, false).unwrap().unwrap();
        assert_eq!(c.coords, [0, 50 * S, 100 * S, 250 * S, 300 * S, 400 * S]);
        assert_eq!(
            c.covered,
            [[true], [true], [true], [false], [false]].map(|a| a.to_vec())
        );
        let iv = c.intervals().unwrap();
        assert_eq!(
            iv,
            [Interval {
                stations: vec![0],
                t0: 0,
                t1: 250 * S
            }]
        );
        let c = coverage(&t, &ids, &comp, true).unwrap().unwrap();
        assert!(c.covered.iter().all(|s| !s[0]));
        assert!(c.intervals().unwrap().is_empty());
        assert!(coverage(&t[..1], &ids, &comp, false).unwrap().is_some());
        assert!(
            coverage(&[tr(0, 0, 1)], &ids, &comp, false)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn short_runs_lose_their_first_segment() {
        let ids = ids();
        let comp = comp_dict("ZNE", true);
        // Coverage 0..10 (Z) and 5..10 (N) is one run of two segments,
        // 10 s, shorter than 30 s: SeisBench clears only the first.
        let t = [tr(0, 0, 11), tr(1, 5 * S, 6), tr(0, 100 * S, 101)];
        let mut c = coverage(&t, &ids, &comp, false).unwrap().unwrap();
        assert!(c.merge_short(30.0).unwrap());
        let iv = c.intervals().unwrap();
        let spans: Vec<(i64, i64)> = iv.iter().map(|i| (i.t0, i.t1)).collect();
        assert_eq!(spans, [(5 * S, 10 * S), (100 * S, 200 * S)]);
        let mut c = coverage(&t[2..], &ids, &comp, false).unwrap().unwrap();
        assert!(!c.merge_short(30.0).unwrap());
    }

    #[test]
    fn slices_like_seisbench() {
        let t = [tr(0, 0, 100), tr(1, 10 * S, 5), tr(3, 50 * S, 100)];
        let of = Slicer::new(&t).unwrap();
        let s = of.slice(12 * S + 400_000_000, 60 * S).unwrap();
        let got: Vec<(usize, i64, usize)> = s
            .iter()
            .map(|s| (s.span.id, s.span.start, s.span.npts))
            .collect();
        assert_eq!(got, [(0, 12 * S, 49), (1, 12 * S, 3), (3, 50 * S, 11)]);
        let first: Vec<(usize, usize)> = s.iter().map(|s| (s.trace, s.first)).collect();
        assert_eq!(first, [(0, 12), (1, 2), (2, 0)]);
        assert!(of.slice(5 * S, 5 * S).is_err());
        assert!(Slicer::new(&[]).unwrap().slice(0, S).is_err());
        // A trace whose start index is its last sample is skipped.
        let s = of.slice(14 * S, 20 * S).unwrap();
        assert!(s.iter().all(|s| s.span.id != 1));
    }

    #[test]
    fn only_traces_within_are_sliced() {
        // Ten of 5 s, the last first, and one of 43 s in another channel.
        let mut t: Vec<Span> = (0..10).map(|k| tr(0, (9 - k) * 10 * S, 5)).collect();
        t.push(tr(1, 20 * S + 300_000_000, 43));
        let of = Slicer::new(&t).unwrap();
        assert_eq!(of.within(41 * S, 52 * S), [4, 5, 10]);
        assert_eq!(of.within(66 * S, 68 * S), [] as [usize; 0]);
        let all = Slicer {
            traces: &t,
            by_start: vec![(0..t.len()).map(|k| (k, i64::MIN, i64::MAX)).collect()],
        };
        let quarter = |k: i64| k * S / 4;
        for a in -8..400 {
            for b in [1, 2, 5, 21, 60, 200] {
                let (t0, t1) = (quarter(a), quarter(a + b));
                assert_eq!(of.slice(t0, t1).unwrap(), all.slice(t0, t1).unwrap());
            }
        }
    }

    #[test]
    fn instruments_in_stream_order() {
        let mut ids = ids();
        ids.push(TraceId {
            station: "B".into(),
            ..ids[0].clone()
        });
        let t = [tr(5, 0, 2), tr(0, 0, 2), tr(5, 0, 2), tr(1, 0, 2)];
        assert_eq!(instruments(&t, &ids), [vec![0, 2], vec![1, 3]]);
    }
}
