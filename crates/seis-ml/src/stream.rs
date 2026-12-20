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
use std::collections::{BinaryHeap, HashMap};

use rayon::prelude::*;
use seis_waveform::filter::{Band, Butterworth};
use seis_waveform::merge::{self, Fill, MergeSpec, MergeTrace, Step, merge};
use seis_waveform::time::{self, py_mod};

use crate::error::{MlError, Result};
use crate::group::Span;
use crate::resample;
use crate::spec::ModelSpec;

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
    /// ``NET.STA.LOC``, SeisBench's instrument key.
    #[must_use]
    pub fn instrument(&self) -> String {
        format!("{}.{}.{}", self.network, self.station, self.location)
    }

    /// ``NET.STA.LOC.CHA``, ObsPy's ``trace.id``.
    #[must_use]
    pub fn dotted(&self) -> String {
        format!("{}.{}", self.instrument(), self.channel)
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

    /// The header with no samples.
    fn clone_meta(&self) -> Trace<'a> {
        Trace {
            data: Cow::Owned(Vec::new()),
            ..*self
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
    /// Overlapping traces of one id that disagree were dropped.
    pub mismatching_records: bool,
    /// Coverage fragments were shorter than a window or misaligned.
    pub short_fragments: bool,
    /// Instruments with both 1 and N (or 2 and E) components.
    pub both_horizontals: Vec<String>,
}

impl Notes {
    /// Adds what was noticed of other instruments.
    pub(crate) fn add(&mut self, other: Notes) {
        self.became_highpass |= other.became_highpass;
        self.one_sample |= other.one_sample;
        self.mismatching_records |= other.mismatching_records;
        self.short_fragments |= other.short_fragments;
        self.both_horizontals.extend(other.both_horizontals);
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
/// ``Stream.sort`` orders them: by id, start and end (stable).
pub fn by_id(traces: &[Span], ids: &[TraceId]) -> Result<Vec<Vec<usize>>> {
    let rank = ranks(ids);
    let mut order: Vec<(usize, i128, i128, usize)> = Vec::with_capacity(traces.len());
    for (i, t) in traces.iter().enumerate() {
        order.push((rank[t.id], time::key(t.start), time::key(t.end()?), i));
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
    let groups = by_id(&spans, ids)?;
    let mixed: Vec<bool> = groups
        .iter()
        .map(|g| {
            g.iter()
                .any(|&i| differs(&traces[g[0]], &traces[i]).is_some())
        })
        .collect();
    // Ids of several compatible traces: seis-waveform's merge, all at once.
    let several: Vec<(usize, usize)> = groups
        .iter()
        .enumerate()
        .filter(|(gi, g)| g.len() > 1 && !mixed[*gi])
        .flat_map(|(gi, g)| g.iter().map(move |&i| (gi, i)))
        .collect();
    let inputs: Vec<MergeTrace<'_, f64>> = several
        .iter()
        .map(|&(gi, i)| MergeTrace {
            data: &traces[i].data,
            mask: None,
            masked_container: false,
            start: traces[i].start,
            sampling_rate: traces[i].sampling_rate,
            group: gi,
        })
        .collect();
    let spec = MergeSpec {
        method: -1,
        fill: Fill::Masked,
        interpolation_samples: 0,
        misalignment_threshold: MISALIGNMENT,
    };
    let merged = merge(&inputs, &spec)?;
    let mut results: Vec<Vec<Trace<'a>>> = (0..groups.len()).map(|_| Vec::new()).collect();
    for m in merged {
        let like = &traces[several[m.source].1];
        results[m.group].push(Trace {
            data: Cow::Owned(m.data),
            start: m.start,
            ..like.clone_meta()
        });
    }
    let mut slots: Vec<Option<Trace<'a>>> = traces.into_iter().map(Some).collect();
    for (gi, g) in groups.iter().enumerate() {
        if g.len() == 1 {
            results[gi].push(slots[g[0]].take().expect("each trace once"));
        } else if mixed[gi] {
            let members: Vec<Trace<'a>> = g
                .iter()
                .map(|&i| slots[i].take().expect("each trace once"))
                .collect();
            results[gi] = cleanup_mixed(members, ids)?;
        }
    }
    Ok(results.into_iter().flatten().collect())
}

/// ``_cleanup``'s loop over the sorted traces of one id that are not all
/// alike: the sample interval of the first trace sets the misalignment
/// tolerance, and joining two traces that differ fails as in ObsPy.
fn cleanup_mixed<'a>(traces: Vec<Trace<'a>>, ids: &[TraceId]) -> Result<Vec<Trace<'a>>> {
    let mut it = traces.into_iter();
    let mut cur = it.next().expect("a group is not empty");
    let delta = time::delta(cur.sampling_rate);
    let mut out = Vec::new();
    for mut trace in it {
        let (start, next) = merge::step(
            &cur.span().segment(),
            &trace.span().segment(),
            delta,
            MISALIGNMENT,
        )?;
        trace.start = start;
        let join = match next {
            Step::Shares { held, new } => cur.data[held] == trace.data[new],
            Step::Follows => true,
            Step::Apart => false,
        };
        if !join {
            out.push(std::mem::replace(&mut cur, trace));
            continue;
        }
        if let Some(what) = differs(&cur, &trace) {
            return Err(unlike(&ids[cur.id], what));
        }
        let pair = [&cur, &trace].map(|t| MergeTrace {
            data: &t.data,
            mask: None,
            masked_container: false,
            start: t.start,
            sampling_rate: t.sampling_rate,
            group: 0,
        });
        let plain = MergeSpec {
            method: 0,
            fill: Fill::Masked,
            interpolation_samples: 0,
            misalignment_threshold: MISALIGNMENT,
        };
        let mut joined = merge(&pair, &plain)?;
        debug_assert_eq!(joined.len(), 1);
        let m = joined.swap_remove(0);
        cur = Trace {
            data: Cow::Owned(m.data),
            start: m.start,
            ..cur.clone_meta()
        };
    }
    out.push(cur);
    Ok(out)
}

/// How many times its traces' samples Fourier resampling may give one call
/// beyond [`crate::MAX_SAMPLES`]: far above any real rate change (1 Hz to
/// 100 Hz is 100), far below what tiny inputs at absurd rates ask for.
pub const MAX_GROWTH: f64 = 1000.0;

/// Refuses Fourier resampling that would give more than
/// [`crate::MAX_SAMPLES`] samples and more than [`MAX_GROWTH`] times the
/// samples resampled: what bounds a call whose traces are resampled in
/// parallel, each within the limit of one trace. `traces` are the
/// (samples, rate) of the traces resampled to `target` Hz.
pub fn check_fourier_growth(
    traces: impl IntoIterator<Item = (usize, f64)>,
    target: f64,
) -> Result<()> {
    let (mut given, mut made) = (0.0_f64, 0.0_f64);
    for (n, rate) in traces {
        given += n as f64;
        made += n as f64 * target / rate;
    }
    if made > crate::MAX_SAMPLES as f64 && made > MAX_GROWTH * given {
        return Err(MlError::input(format!(
            "resampling to {target} Hz gives {made:.0} samples from {given:.0}: more \
             than {} in all and {MAX_GROWTH} times as many",
            crate::MAX_SAMPLES
        )));
    }
    Ok(())
}

/// The model's band-pass, if it has one.
fn butterworth(spec: &ModelSpec) -> Option<Butterworth> {
    spec.filter.map(|f| Butterworth {
        band: Band::Bandpass(f.freqmin, f.freqmax),
        corners: f.corners,
        zerophase: f.zerophase,
    })
}

/// The model's band-pass on one trace, if it has one, and whether it became
/// a high-pass.
pub(crate) fn bandpass(t: &mut Trace<'_>, spec: &ModelSpec) -> Result<bool> {
    let Some(f) = butterworth(spec) else {
        return Ok(false);
    };
    let mut x = t.data.to_vec();
    let design = seis_waveform::filter::filter(&mut x, t.sampling_rate, &f)?;
    t.data = Cow::Owned(x);
    t.dtype = FLOAT64;
    Ok(design.became_highpass)
}

/// Whether [`bandpass`] becomes a high-pass for one of `traces`, or fails.
pub(crate) fn check_bandpass(traces: &[Span], spec: &ModelSpec) -> Result<bool> {
    let Some(f) = butterworth(spec) else {
        return Ok(false);
    };
    let mut highpass = false;
    let mut rates: Vec<f64> = Vec::new();
    for (i, t) in traces.iter().enumerate() {
        if t.npts > 0 && !rates.contains(&t.sampling_rate) {
            let design = seis_waveform::filter::design(&f, t.sampling_rate);
            highpass |= design.map_err(|e| e.at(i))?.became_highpass;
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
    check_fourier_growth(
        traces
            .iter()
            .filter(|t| t.sampling_rate != target && py_mod(t.sampling_rate, target) != 0.0)
            .map(|t| (t.data.len(), t.sampling_rate)),
        target,
    )?;
    let results: Vec<Result<(bool, bool)>> = traces
        .par_iter_mut()
        .enumerate()
        .map(|(i, t)| {
            let of_trace = |e| match e {
                MlError::Waveform(w) => MlError::Waveform(w.at(i)),
                other => other,
            };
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
    let delete = mismatching(&spans)?;
    notes.mismatching_records |= delete.contains(&true);
    Ok(traces
        .into_iter()
        .zip(delete)
        .filter_map(|(t, d)| (!d).then_some(t))
        .collect())
}

/// Which of the traces [`sanitize`] drops.
pub(crate) fn mismatching(traces: &[Span]) -> Result<Vec<bool>> {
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
    for (_, members) in &by_id {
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
        assert_eq!(a.instrument(), "XX.A.");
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
        assert!(notes.mismatching_records);
        let kept: Vec<(usize, i64)> = out.iter().map(|t| (t.id, t.start)).collect();
        assert_eq!(kept, [(1, 0), (0, 30 * S)]);
        // A conflict that lasts to the end drops the active traces too.
        let mut notes = Notes::default();
        let t = vec![tr(0, 0, vec![1.0; 10]), tr(0, 2 * S, vec![2.0; 3])];
        let out = sanitize(t, &ids, &mut notes).unwrap();
        assert!(out.is_empty());
        assert!(notes.mismatching_records);
        // Equal overlaps merge and are kept.
        let mut notes = Notes::default();
        let t = vec![tr(0, 0, vec![1.0; 10]), tr(0, 2 * S, vec![1.0; 3])];
        let out = sanitize(t, &ids, &mut notes).unwrap();
        assert_eq!(out.len(), 1);
        assert!(!notes.mismatching_records);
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

    #[test]
    fn fourier_resampling_is_bounded_in_all() {
        // Each trace's 1.5e9 new samples are below the limit, both together
        // are not, from 2 samples: refused before any is resampled.
        let spec = crate::tests::phasenet_spec();
        let mut t = vec![tr(0, 0, vec![1.0]), tr(1, 0, vec![1.0])];
        for x in &mut t {
            x.sampling_rate = 100.0 / 1.5e9;
        }
        let e = preprocess(&mut t, &spec, true, &mut Notes::default()).unwrap_err();
        assert!(e.to_string().contains("more than"), "{e}");
        assert_eq!(t[0].data.len(), 1);
    }

    #[test]
    fn network_days_resample_in_one_call() {
        // A day of 100 three-component stations at 40 Hz to 100 Hz: 2.6e9
        // samples, beyond MAX_SAMPLES but 2.5 times the input.
        let day = 86_400 * 40;
        check_fourier_growth(std::iter::repeat_n((day, 40.0), 300), 100.0).unwrap();
        // and at 1 Hz (LH), 100 times
        check_fourier_growth(std::iter::repeat_n((86_400, 1.0), 30_000), 100.0).unwrap();
        // a lone tiny trace may ask as much as one trace may have
        check_fourier_growth([(1, 1e-7)], 100.0).unwrap();
        // many may not
        let e = check_fourier_growth(std::iter::repeat_n((1, 1e-7), 1000), 100.0);
        assert!(e.unwrap_err().to_string().contains("1000 times as many"));
    }
}
