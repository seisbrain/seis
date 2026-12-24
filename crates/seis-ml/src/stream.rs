//! The stream handling of SeisBench's ``annotate`` before grouping, on
//! integer nanoseconds with ObsPy's ``UTCDateTime`` arithmetic
//! (``seis_waveform::time``):
//!
//! 1. ``stream.merge(-1)``: ObsPy's ``Stream._cleanup`` ([`cleanup`]).
//! 2. ``annotate_stream_pre``: the weight's filter, then resampling to the
//!    model's rate ([`preprocess`]).
//! 3. ``annotate_stream_validate``: every rate is the model's, then
//!    ``sanitize_mismatching_overlapping_records`` ([`sanitize`]).

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

use rayon::prelude::*;
use seis_waveform::butterworth::Filter;
use seis_waveform::merge::{Step, is_exact, step};
use seis_waveform::time;

use crate::error::{MlError, Result};
use crate::group::Span;
use crate::resample;
use crate::spec::{Bandpass, ModelSpec};

/// numpy's type number of float64 (``np.dtype("float64").num``), the data
/// type of a trace after ObsPy filters or resamples it.
pub const FLOAT64: i32 = 12;

/// A trace id: network, station, location and channel codes.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TraceId {
    pub network: String,
    pub station: String,
    pub location: String,
    pub channel: String,
}

impl TraceId {
    /// ``NET.STA.LOC``.
    #[must_use]
    pub fn site(&self) -> String {
        format!("{}.{}.{}", self.network, self.station, self.location)
    }

    /// The channel code without the component.
    #[must_use]
    pub fn instrument_code(&self) -> &str {
        let mut code = self.channel.chars();
        code.next_back();
        code.as_str()
    }

    /// What is annotated on its own: the instrument at its site. (SeisBench's
    /// key is ``NET.STA.LOC``, so that channels of two instruments there
    /// overwrite each other.)
    #[must_use]
    pub fn instrument(&self) -> String {
        format!("{}.{}", self.site(), self.instrument_code())
    }

    /// ``NET.STA.LOC.CHA``, ObsPy's ``trace.id``.
    #[must_use]
    pub fn dotted(&self) -> String {
        format!("{}.{}", self.site(), self.channel)
    }

    /// The last character of ``NET.STA.LOC.CHA`` (``trace.id[-1]``), the
    /// component SeisBench matches: the dot for an empty channel code.
    #[must_use]
    pub fn component(&self) -> char {
        self.channel.chars().last().unwrap_or('.')
    }
}

/// One input trace.
#[derive(Debug, Clone)]
pub struct Trace<'a> {
    /// Position of its id in the stream's ids.
    pub id: usize,
    /// ``stats.starttime`` (ns).
    pub start: i64,
    /// ``stats.sampling_rate`` (Hz).
    pub sampling_rate: f64,
    /// The samples as float64.
    pub data: Cow<'a, [f64]>,
    /// numpy's type number of the original data type (only equality and
    /// [`FLOAT64`] matter: ObsPy merges traces of one type only).
    pub dtype: i32,
    /// ``stats.calib``.
    pub calib: f64,
}

impl<'a> Trace<'a> {
    /// ``stats.endtime`` (ns).
    pub fn end(&self) -> Result<i64> {
        Ok(time::endtime(
            self.start,
            self.data.len(),
            self.sampling_rate,
        )?)
    }

    /// Where it lies.
    #[must_use]
    pub fn span(&self) -> Span {
        Span {
            id: self.id,
            start: self.start,
            sampling_rate: self.sampling_rate,
            npts: self.data.len(),
            t_offset: 0.0,
        }
    }
}

/// What the stream handling noticed, for the warnings SeisBench logs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Notes {
    /// A band-pass at or above Nyquist became a high-pass (ObsPy warns).
    pub became_highpass: bool,
    /// Resampling left one sample of a trace that would have had none.
    pub one_sample: bool,
    /// Overlapping traces that disagree were dropped: each id, and for how long
    /// (ns) it is missing.
    pub mismatching_records: Vec<(String, i64)>,
    /// Coverage fragments were shorter than a window or misaligned.
    pub short_fragments: bool,
    /// Instruments with both 1 and N (or 2 and E) components.
    pub both_horizontals: Vec<String>,
    /// For how long (ns) an instrument has no probabilities, as every window
    /// there holds a NaN.
    pub nan_samples: BTreeMap<String, i64>,
}

impl Notes {
    /// Adds what was noticed of other instruments.
    pub(crate) fn add(&mut self, other: Notes) {
        self.became_highpass |= other.became_highpass;
        self.one_sample |= other.one_sample;
        self.mismatching_records.extend(other.mismatching_records);
        self.short_fragments |= other.short_fragments;
        self.both_horizontals.extend(other.both_horizontals);
        for (instrument, ns) in other.nan_samples {
            *self.nan_samples.entry(instrument).or_default() += ns;
        }
    }

    /// Adds `samples` at `rate` without a probability to those of `id`.
    pub(crate) fn add_nan(&mut self, id: &TraceId, samples: usize, rate: f64) {
        if samples > 0 {
            let ns = (samples as f64 / rate * 1e9).round() as i64;
            *self.nan_samples.entry(id.instrument()).or_default() += ns;
        }
    }
}

/// The rank of each id in the order ObsPy sorts traces (network, station,
/// location, channel).
fn ranks(ids: &[TraceId]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..ids.len()).collect();
    order.sort_by(|&a, &b| ids[a].cmp(&ids[b]));
    let mut rank = vec![0; ids.len()];
    let mut r = 0;
    for (k, &i) in order.iter().enumerate() {
        if k > 0 && ids[i] != ids[order[k - 1]] {
            r += 1;
        }
        rank[i] = r;
    }
    rank
}

/// The positions of the traces of each id, in the order of the ids, as
/// ``Stream.sort`` orders them: by id, start and end (stable), of short
/// samples to the nanosecond.
pub fn by_id(traces: &[Span], ids: &[TraceId]) -> Result<Vec<Vec<usize>>> {
    let rank = ranks(ids);
    let mut order: Vec<(usize, i128, i128, usize)> = Vec::with_capacity(traces.len());
    for (i, t) in traces.iter().enumerate() {
        let exact = is_exact(time::delta(t.sampling_rate), MISALIGNMENT);
        let key = |ns| if exact { i128::from(ns) } else { time::key(ns) };
        order.push((rank[t.id], key(t.start), key(t.end()?), i));
    }
    order.sort_unstable();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (k, &(r, .., i)) in order.iter().enumerate() {
        if k > 0 && order[k - 1].0 == r {
            groups.last_mut().expect("a group").push(i);
        } else {
            groups.push(vec![i]);
        }
    }
    Ok(groups)
}

/// The misalignment threshold of ``merge(-1)`` (ObsPy's default).
pub(crate) const MISALIGNMENT: f64 = 0.01;

/// Whether two traces of one id may be joined (``Trace.__add__`` raises
/// ``TypeError`` otherwise): what differs, if anything.
#[allow(clippy::float_cmp)]
fn differs(a: &Trace<'_>, b: &Trace<'_>) -> Option<&'static str> {
    // ObsPy compares with != (a NaN calibration never matches).
    if a.sampling_rate != b.sampling_rate {
        Some("sampling rate")
    } else if a.dtype != b.dtype {
        Some("data type")
    } else if a.calib != b.calib {
        Some("calibration factor")
    } else {
        None
    }
}

/// The error of two traces of `id` that touch but differ.
pub(crate) fn unlike(id: &TraceId, what: &str) -> MlError {
    MlError::input(format!(
        "traces of {} touch but differ in {what}: ObsPy's merge(-1), which SeisBench runs, fails on them",
        id.dotted()
    ))
}

/// ObsPy's ``Stream._cleanup()`` (``merge(-1)``): empty traces are dropped,
/// the traces sorted by id, start and end, and the traces of one id that
/// are adjacent or overlap with equal samples joined. ObsPy 1.5.2 means to
/// do nothing when traces of one id differ in sampling rate, data type or
/// calibration, but its check never fires: it goes on, and fails where two
/// such traces would be joined; so does this.
pub fn cleanup<'a>(traces: Vec<Trace<'a>>, ids: &[TraceId]) -> Result<Vec<Trace<'a>>> {
    let traces: Vec<Trace<'a>> = traces.into_iter().filter(|t| !t.data.is_empty()).collect();
    let spans: Vec<Span> = traces.iter().map(Trace::span).collect();
    let mut slots: Vec<Option<Trace<'a>>> = traces.into_iter().map(Some).collect();
    let groups: Vec<Vec<Trace<'a>>> = by_id(&spans, ids)?
        .into_iter()
        .map(|g| {
            g.into_iter()
                .map(|i| slots[i].take().expect("each trace once"))
                .collect()
        })
        .collect();
    // The error of the first id, whichever thread is first.
    let joined: Vec<Result<Vec<Trace<'a>>>> =
        groups.into_par_iter().map(|g| join(g, ids)).collect();
    let mut out = Vec::with_capacity(spans.len());
    for traces in joined {
        out.extend(traces?);
    }
    Ok(out)
}

/// ``_cleanup``'s loop over the sorted traces of one id: the sample interval
/// of the first trace sets the misalignment tolerance.
fn join<'a>(traces: Vec<Trace<'a>>, ids: &[TraceId]) -> Result<Vec<Trace<'a>>> {
    let mut it = traces.into_iter();
    let mut cur = it.next().expect("a group is not empty");
    let delta = time::delta(cur.sampling_rate);
    let mut out = Vec::new();
    for mut trace in it {
        let (start, next) = step(
            &cur.span().segment(),
            &trace.span().segment(),
            delta,
            MISALIGNMENT,
        )?;
        trace.start = start;
        let joins = match next {
            Step::Shares { held, new } => cur.data[held] == trace.data[new],
            Step::Follows => true,
            Step::Apart => false,
        };
        if !joins {
            out.push(std::mem::replace(&mut cur, trace));
            continue;
        }
        if let Some(what) = differs(&cur, &trace) {
            return Err(unlike(&ids[cur.id], what));
        }
        if let Some(at) = takes_over(&cur.span(), &trace.span())? {
            let data = cur.data.to_mut();
            data.truncate(at);
            data.extend_from_slice(&trace.data);
        }
    }
    out.push(cur);
    Ok(out)
}

/// The sample of `cur` from which on `next`, which follows it or shares equal
/// samples and starts no earlier, gives the samples of the two joined
/// (``Trace.__add__``); `None` where `cur` holds all of `next`.
pub(crate) fn takes_over(cur: &Span, next: &Span) -> Result<Option<usize>> {
    let steps = time::seconds(next.start, cur.end()?) * cur.sampling_rate;
    let shared = (1.0 - time::round_away(steps)) as usize;
    let at = cur.npts.saturating_sub(shared);
    Ok((at + next.npts > cur.npts).then_some(at))
}

/// The model's band-pass at `sampling_rate`, if it has one.
fn filter(spec: &ModelSpec, sampling_rate: f64) -> Result<Option<Filter>> {
    let of = |f: Bandpass| {
        let band = (f.freqmin, f.freqmax);
        Filter::new(band, f.corners, f.zerophase, sampling_rate)
    };
    Ok(spec.filter.map(of).transpose()?)
}

/// The model's band-pass on one trace, if it has one, and whether it became
/// a high-pass.
pub(crate) fn bandpass(t: &mut Trace<'_>, spec: &ModelSpec) -> Result<bool> {
    let Some(filter) = filter(spec, t.sampling_rate)? else {
        return Ok(false);
    };
    filter.run(t.data.to_mut());
    t.dtype = FLOAT64;
    Ok(filter.is_highpass())
}

/// Whether [`bandpass`] becomes a high-pass for one of `traces`, or fails.
pub(crate) fn check_bandpass(traces: &[Span], spec: &ModelSpec) -> Result<bool> {
    if spec.filter.is_none() {
        return Ok(false);
    }
    let mut highpass = false;
    let mut rates: Vec<f64> = Vec::new();
    for (i, t) in traces.iter().enumerate() {
        if t.npts > 0 && !rates.contains(&t.sampling_rate) {
            let filter = filter(spec, t.sampling_rate).map_err(|e| e.at(i))?;
            highpass |= filter.is_some_and(|f| f.is_highpass());
            rates.push(t.sampling_rate);
        }
    }
    Ok(highpass)
}

/// SeisBench's ``annotate_stream_pre`` and the rate check of
/// ``annotate_stream_validate``: the model's band-pass on every trace (ObsPy's
/// ``Stream.filter``), cut to [`resample::whole`] before, then each trace
/// resampled to the model's rate.
pub fn preprocess(
    traces: &mut [Trace<'_>],
    spec: &ModelSpec,
    zerophase_resample: bool,
    notes: &mut Notes,
) -> Result<()> {
    let target = spec.sampling_rate;
    let results: Vec<Result<(bool, bool)>> = traces
        .par_iter_mut()
        .enumerate()
        .map(|(i, t)| {
            let of_trace = |e: MlError| e.at(i);
            let n = resample::whole(t.data.len(), t.sampling_rate, target);
            match &mut t.data {
                Cow::Borrowed(x) => *x = &x[..n],
                Cow::Owned(x) => x.truncate(n),
            }
            let highpass = bandpass(t, spec).map_err(of_trace)?;
            let mut one = false;
            if let Some(r) =
                resample::resample(&t.data, t.sampling_rate, target, zerophase_resample)
                    .map_err(of_trace)?
            {
                one = r.one_sample;
                t.data = Cow::Owned(r.data);
                t.sampling_rate = r.sampling_rate;
                t.dtype = FLOAT64;
            }
            Ok((highpass, one))
        })
        .collect();
    for r in results {
        let (highpass, one) = r?;
        notes.became_highpass |= highpass;
        notes.one_sample |= one;
    }
    if let Some(t) = traces.iter().find(|t| t.sampling_rate != target) {
        // Resampling always gives the target rate; kept as SeisBench's check.
        return Err(MlError::input(format!(
            "a trace at {} Hz is not at the model's {target} Hz",
            t.sampling_rate
        )));
    }
    Ok(())
}

/// SeisBench's ``sanitize_mismatching_overlapping_records``: ``merge(-1)``,
/// then for each id the traces in order of start time, dropping every trace
/// of a run in which two overlap (they disagree, or the merge would have
/// joined them).
pub fn sanitize<'a>(
    traces: Vec<Trace<'a>>,
    ids: &[TraceId],
    notes: &mut Notes,
) -> Result<Vec<Trace<'a>>> {
    let traces = cleanup(traces, ids)?;
    let spans: Vec<Span> = traces.iter().map(Trace::span).collect();
    let delete = mismatching(&spans, ids, notes)?;
    Ok(traces
        .into_iter()
        .zip(delete)
        .filter_map(|(t, d)| (!d).then_some(t))
        .collect())
}

/// Which of the traces [`sanitize`] drops.
pub(crate) fn mismatching(
    traces: &[Span],
    ids: &[TraceId],
    notes: &mut Notes,
) -> Result<Vec<bool>> {
    let mut by_id: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut pos: HashMap<usize, usize> = HashMap::new();
    for (i, t) in traces.iter().enumerate() {
        let k = *pos.entry(t.id).or_insert_with(|| {
            by_id.push((t.id, Vec::new()));
            by_id.len() - 1
        });
        by_id[k].1.push(i);
    }
    let mut delete = vec![false; traces.len()];
    for (id, members) in &by_id {
        let mut starts: Vec<(i128, i128, usize)> = Vec::with_capacity(members.len());
        for &i in members {
            starts.push((time::key(traces[i].start), time::key(traces[i].end()?), i));
        }
        // Python's stable sort on the start time only.
        starts.sort_by_key(|s| s.0);
        let mut conflict = false;
        let mut active: BinaryHeap<Reverse<(i128, usize)>> = BinaryHeap::new();
        for &(start, end, idx) in &starts {
            while let Some(&Reverse((e, i))) = active.peek() {
                if e > start {
                    break;
                }
                active.pop();
                if conflict {
                    delete[i] = true;
                }
            }
            if active.is_empty() {
                conflict = false;
            }
            active.push(Reverse((end, idx)));
            if active.len() > 1 {
                conflict = true;
            }
        }
        if conflict {
            for Reverse((_, i)) in active {
                delete[i] = true;
            }
        }
        let (mut missing, mut reach) = (0, i128::MIN);
        for &(start, end, _) in starts.iter().filter(|s| delete[s.2]) {
            missing += (end - start.max(reach)).max(0);
            reach = reach.max(end);
        }
        if missing > 0 {
            let missing = i64::try_from(missing).unwrap_or(i64::MAX);
            notes.mismatching_records.push((ids[*id].dotted(), missing));
        }
    }
    Ok(delete)
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: i64 = 1_000_000_000;

    pub(crate) fn id(sta: &str, cha: &str) -> TraceId {
        TraceId {
            network: "XX".into(),
            station: sta.into(),
            location: String::new(),
            channel: cha.into(),
        }
    }

    fn tr(id: usize, start: i64, data: Vec<f64>) -> Trace<'static> {
        Trace {
            id,
            start,
            sampling_rate: 1.0,
            data: Cow::Owned(data),
            dtype: FLOAT64,
            calib: 1.0,
        }
    }

    #[test]
    fn ids() {
        let a = id("A", "HHZ");
        assert_eq!(a.instrument(), "XX.A..HH");
        assert_eq!(a.component(), 'Z');
        assert_eq!(a.dotted(), "XX.A..HHZ");
        let b = TraceId {
            channel: String::new(),
            location: "00".into(),
            ..a.clone()
        };
        assert_eq!(b.component(), '.');
        assert_eq!(
            ranks(&[id("B", "Z"), id("A", "Z"), id("B", "Z")]),
            [1, 0, 1]
        );
    }

    #[test]
    fn cleanup_joins_adjacent_and_sorts() {
        let ids = [id("B", "HHZ"), id("A", "HHZ")];
        let t = vec![
            tr(0, 3 * S, vec![4.0, 5.0]),
            tr(0, 0, vec![1.0, 2.0, 3.0]),
            tr(1, 0, vec![9.0]),
            tr(1, 0, vec![]),
        ];
        let out = cleanup(t, &ids).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].id, 1);
        assert_eq!(out[1].data.as_ref(), [1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    /// The starts (ms) and samples of what is made of traces of one id at 1 Hz.
    fn joined(traces: &[(i64, &[f64])]) -> Vec<(i64, Vec<f64>)> {
        let ms = S / 1000;
        let traces = traces.iter().map(|&(at, x)| tr(0, at * ms, x.to_vec()));
        let out = cleanup(traces.collect(), &[id("A", "HHZ")]).unwrap();
        let of = |t: &Trace<'_>| (t.start / ms, t.data.to_vec());
        out.iter().map(of).collect()
    }

    #[test]
    fn joins_as_obspy() {
        // Computed with ObsPy 1.5.2 (``Stream.merge(-1)``).
        let count = |from: i32, n: i32| (from..from + n).map(f64::from).collect::<Vec<_>>();
        let (five, ten) = (count(0, 5), count(0, 10));
        let apart: [&[(i64, &[f64])]; 5] = [
            // A gap, and an overlap that contradicts.
            &[
                (0, &count(1, 4)),
                (6000, &count(10, 3)),
                (8000, &count(20, 4)),
            ],
            &[
                (0, &count(0, 6)),
                (3000, &count(103, 6)),
                (6000, &count(206, 5)),
            ],
            // One that contradicts within the other, and past its end.
            &[(0, &ten), (3000, &[50.0, 51.0])],
            &[(0, &count(0, 6)), (4000, &[70.0, 71.0])],
            // Samples between the samples.
            &[(0, &five), (4300, &count(4, 6))],
        ];
        for traces in apart {
            let same: Vec<_> = traces.iter().map(|&(at, x)| (at, x.to_vec())).collect();
            assert_eq!(joined(traces), same);
        }
        let one: [&[(i64, &[f64])]; 4] = [
            // Up to a hundredth of a sample late or early.
            &[(0, &five), (5003, &count(5, 5))],
            &[(0, &five), (4998, &count(5, 5))],
            // An overlap that agrees, and one within the other.
            &[(0, &count(0, 7)), (4000, &count(4, 6))],
            &[(0, &ten), (3000, &count(3, 4))],
        ];
        for traces in one {
            assert_eq!(joined(traces), [(0, ten.clone())]);
        }
        assert_eq!(
            joined(&[(0, &[1.0]), (0, &[1.0, 2.0, 3.0])]),
            [(0, count(1, 3))]
        );
    }

    #[test]
    fn a_nan_agrees_with_nothing() {
        let nan = f64::NAN;
        assert_eq!(joined(&[(0, &[1.0, nan]), (1000, &[nan, 2.0])]).len(), 2);
        let out = joined(&[(0, &[1.0, nan]), (2000, &[3.0])]);
        assert!(out.len() == 1 && out[0].1[1].is_nan() && out[0].1[2] == 3.0);
    }

    #[test]
    fn joins_where_a_sample_is_no_longer_than_times_resolve() {
        // Times compare in whole microseconds: ObsPy counts samples between
        // the traces that are not missing, or finds both to end together.
        let at = |rate, start, x: &[f64]| {
            let mut t = tr(0, start, x.to_vec());
            t.sampling_rate = rate;
            t
        };
        for (a, b, want) in [
            (
                at(1e6, 1500, &[1.0, 2.0, 3.0]),
                at(1e6, 3500, &[3.0, 4.0]),
                vec![1.0, 2.0, 3.0, 4.0],
            ),
            (at(5e5, 600, &[1.0]), at(5e5, 3200, &[2.0]), vec![1.0, 2.0]),
        ] {
            let out = cleanup(vec![a, b], &[id("A", "HHZ")]).unwrap();
            assert_eq!(out.len(), 1);
            assert_eq!(out[0].data.as_ref(), want);
        }
    }

    #[test]
    fn records_of_short_samples_are_joined() {
        // The starts of seis issue #191, and a file that rounds them to the
        // microsecond.
        let x: Vec<f64> = (0..700).map(|i| (f64::from(i) * 0.37).sin()).collect();
        for (rate, first, second) in [
            (5e5, 1_700_000_000 * S, 1_700_000_000 * S + 802_000),
            (22e3, 1_700_001_548_267_771_000, 1_700_001_548_286_134_636),
            (48e3, 1_704_067_200_000_592_000, 1_704_067_200_008_946_000),
        ] {
            let at = |start, x: &[f64]| Trace {
                sampling_rate: rate,
                ..tr(0, start, x.to_vec())
            };
            let shared = ((second - first) as f64 / 1e9 * rate).round() as usize;
            let traces = vec![at(first, &x[..500]), at(second, &x[shared..])];
            let out = cleanup(traces, &[id("A", "HHZ")]).unwrap();
            assert_eq!(out.len(), 1, "{rate}");
            assert_eq!(out[0].data.as_ref(), x, "{rate}");
        }
    }

    #[test]
    fn a_record_within_another_of_short_samples_is_joined() {
        // The second starts in the microsecond of the first and ends earlier.
        let x: Vec<f64> = (0..6001).map(|i| (f64::from(i) * 0.37).sin()).collect();
        let at = |start, x: &[f64]| Trace {
            sampling_rate: 4e6,
            ..tr(0, start, x.to_vec())
        };
        let mut traces = vec![at(S, &x), at(S + 250, &x[1..3002])];
        for _ in 0..2 {
            let out = cleanup(traces.clone(), &[id("A", "HHZ")]).unwrap();
            assert_eq!(out.len(), 1);
            assert_eq!((out[0].start, out[0].data.as_ref()), (S, &x[..]));
            traces.reverse();
        }
    }

    #[test]
    fn the_first_id_that_fails_is_named() {
        let ids: Vec<TraceId> = (0..64).map(|i| id(&format!("S{i:02}"), "HHZ")).collect();
        let traces: Vec<Trace<'_>> = (0..64)
            .flat_map(|i| {
                let mut b = tr(i, 3 * S, vec![1.0; 3]);
                b.dtype = 11;
                [tr(i, 0, vec![1.0; 3]), b]
            })
            .collect();
        let e = cleanup(traces, &ids).unwrap_err().to_string();
        assert!(e.contains("S00"), "{e}");
    }

    proptest::proptest! {
        /// Pieces of a series in any order, that overlap, are the series.
        #[test]
        fn pieces_join_to_the_series(
            cuts in proptest::collection::vec((0usize..200, 1usize..60), 1..8),
            turn in 0usize..10,
        ) {
            let x: Vec<f64> = (0..260).map(|i| (f64::from(i) * 0.37).sin()).collect();
            let mut pieces = vec![(0, 130), (120, 260)];
            pieces.extend(cuts.iter().map(|&(a, n)| (a, a + n)));
            let n = pieces.len();
            pieces.rotate_left(turn % n);
            let traces: Vec<(i64, &[f64])> =
                pieces.iter().map(|&(a, b)| (a as i64 * 1000, &x[a..b])).collect();
            proptest::prop_assert_eq!(joined(&traces), [(0, x.clone())]);
        }

        /// So they are where many samples are in a microsecond, or few.
        #[test]
        fn pieces_of_short_samples_join_to_the_series(
            cuts in proptest::collection::vec((0usize..200, 1usize..60), 1..8),
            turn in 0usize..10,
            rate in proptest::sample::select(vec![22e3, 1e5, 1e6, 3e6, 4e6, 4e7]),
            first in 0i64..2000,
        ) {
            let x: Vec<f64> = (0..260).map(|i| (f64::from(i) * 0.37).sin()).collect();
            let mut pieces = vec![(0, 130), (120, 260)];
            pieces.extend(cuts.iter().map(|&(a, n)| (a, a + n)));
            let n = pieces.len();
            pieces.rotate_left(turn % n);
            let traces = (pieces.iter())
                .map(|&(a, b)| Trace {
                    sampling_rate: rate,
                    ..tr(0, S + first + (a as f64 / rate * 1e9).round() as i64, x[a..b].to_vec())
                })
                .collect();
            let out = cleanup(traces, &[id("A", "HHZ")]).unwrap();
            proptest::prop_assert_eq!(out.len(), 1);
            proptest::prop_assert_eq!((out[0].start, out[0].data.as_ref()), (S + first, &x[..]));
        }
    }

    #[test]
    fn cleanup_of_unlike_traces_sorts_and_fails_where_they_touch() {
        let ids = [id("A", "HHZ")];
        // Different rates with a gap: sorted, not joined (ObsPy's check
        // does not stop it).
        let mut fast = tr(0, 0, vec![1.0; 10]);
        fast.sampling_rate = 2.0;
        let t = vec![tr(0, 100 * S, vec![1.0; 10]), fast.clone()];
        let out = cleanup(t, &ids).unwrap();
        let starts: Vec<i64> = out.iter().map(|t| t.start).collect();
        assert_eq!(starts, [0, 100 * S]);
        // Like traces after an unlike one are still joined.
        let t = vec![
            fast.clone(),
            tr(0, 100 * S, vec![1.0; 10]),
            tr(0, 110 * S, vec![2.0; 5]),
            tr(0, 112 * S, vec![2.0; 2]),
        ];
        let out = cleanup(t, &ids).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[1].data.len(), 15);
        // Touching traces of different data types fail, as in ObsPy.
        let mut int = tr(0, 10 * S, vec![1.0; 10]);
        int.dtype = 7;
        let e = cleanup(vec![tr(0, 0, vec![1.0; 10]), int], &ids).unwrap_err();
        assert!(e.to_string().contains("data type"), "{e}");
        // Equal overlap of unlike calibration also fails.
        let mut cal = tr(0, 5 * S, vec![1.0; 10]);
        cal.calib = 2.0;
        let e = cleanup(vec![tr(0, 0, vec![1.0; 10]), cal.clone()], &ids).unwrap_err();
        assert!(e.to_string().contains("calibration"), "{e}");
        // Overlap with other samples: kept apart.
        cal.data = Cow::Owned(vec![3.0; 10]);
        assert_eq!(
            cleanup(vec![tr(0, 0, vec![1.0; 10]), cal], &ids)
                .unwrap()
                .len(),
            2
        );
        // A slightly misaligned trace of another rate is moved onto the grid
        // of the first trace's interval.
        let t = vec![fast, tr(0, 5 * S + 5_000_000, vec![1.0; 3])];
        let e = cleanup(t, &ids).unwrap_err();
        assert!(e.to_string().contains("sampling rate"), "{e}");
        assert_eq!(differs(&tr(0, 0, vec![]), &tr(0, 0, vec![])), None);
    }

    #[test]
    fn sanitize_drops_disagreeing_overlaps() {
        let ids = [id("A", "HHZ"), id("A", "HHN")];
        let mut notes = Notes::default();
        let t = vec![
            tr(0, 0, vec![1.0; 10]),
            tr(0, 5 * S, vec![2.0; 10]),
            tr(0, 30 * S, vec![3.0; 5]),
            tr(1, 0, vec![1.0; 10]),
        ];
        let out = sanitize(t, &ids, &mut notes).unwrap();
        let name = ids[0].dotted();
        assert_eq!(notes.mismatching_records, [(name, 14 * S)]);
        let kept: Vec<(usize, i64)> = out.iter().map(|t| (t.id, t.start)).collect();
        assert_eq!(kept, [(1, 0), (0, 30 * S)]);
        // A conflict that lasts to the end drops the active traces too.
        let mut notes = Notes::default();
        let t = vec![tr(0, 0, vec![1.0; 10]), tr(0, 2 * S, vec![2.0; 3])];
        let out = sanitize(t, &ids, &mut notes).unwrap();
        assert!(out.is_empty());
        assert_eq!(notes.mismatching_records[0].1, 9 * S);
        // Equal overlaps merge and are kept.
        let mut notes = Notes::default();
        let t = vec![tr(0, 0, vec![1.0; 10]), tr(0, 2 * S, vec![1.0; 3])];
        let out = sanitize(t, &ids, &mut notes).unwrap();
        assert_eq!(out.len(), 1);
        assert!(notes.mismatching_records.is_empty());
    }

    #[test]
    fn preprocess_filters_and_resamples() {
        let spec = ModelSpec {
            filter: Some(crate::spec::Bandpass {
                freqmin: 1.0,
                freqmax: 45.0,
                corners: 2,
                zerophase: true,
            }),
            ..crate::tests::phasenet_spec()
        };
        let mut notes = Notes::default();
        let mut t = vec![tr(0, 0, vec![0.0; 300]), tr(0, 0, vec![1.0; 300])];
        t[0].sampling_rate = 200.0;
        t[0].dtype = 7;
        t[1].sampling_rate = 50.0;
        preprocess(&mut t, &spec, true, &mut notes).unwrap();
        assert_eq!((t[0].data.len(), t[0].dtype), (150, FLOAT64));
        assert_eq!(t[1].data.len(), 600);
        // 45 Hz is above the 25 Hz Nyquist of the 50 Hz trace.
        assert!(notes.became_highpass);
        let mut bad = vec![tr(0, 0, vec![1.0; 10])];
        bad[0].sampling_rate = 1.5;
        let e = preprocess(&mut bad, &spec, true, &mut notes).unwrap_err();
        assert!(e.to_string().contains("trace 0"), "{e}");
    }
}
