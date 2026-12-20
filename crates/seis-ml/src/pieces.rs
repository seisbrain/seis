//! Picks of recordings of any length, read and annotated in pieces.
//!
//! [`Picker`] is given where the traces lie, not their samples. It says
//! which samples it needs next ([`Picker::next`]), and takes them
//! ([`Picker::give`]). An instrument of at most `longest` samples goes
//! through [`annotate`] as a whole, several small ones together. The arrays
//! of a larger one ([`Stretch`]) are cut between windows:
//!
//! - A piece is a run of windows. The next one starts with the first window
//!   that reaches past the samples this one completes, so every sample gets
//!   the sum of the same windows in the same order, and the stacked
//!   predictions are those of the whole, bit for bit.
//! - The filters of the model need samples before and after a piece:
//!   [`margin`] is where what lies beyond has no more effect than rounding.
//! - A trigger that is on at the end of a piece waits for the next.
//!
//! Records of one channel that follow each other, or overlap with equal
//! samples, are one, as [`stream::cleanup`] makes them; those that overlap
//! otherwise, and rates without a small whole ratio to the model's, leave
//! an instrument (its records without a gap between them) to [`annotate`].

use std::borrow::Cow;
use std::collections::VecDeque;
use std::ops::Range;

use seis_waveform::time::{self, py_mod};

use crate::annotate::{self, annotate, window_offsets};
use crate::classify::{self, Rule, classify};
use crate::error::{MlError, Result};
use crate::group::{self, Part, Span, Stretch};
use crate::network::Network;
use crate::resample;
use crate::spec::{AnnotateParams, ModelSpec};
use crate::stream::{self, FLOAT64, MISALIGNMENT, Notes, Trace, TraceId};

/// Samples of a trace: `count` from `first` on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Read {
    pub trace: usize,
    pub first: usize,
    pub count: usize,
}

/// The samples of a [`Read`], and the number of the type they are stored in
/// ([`Trace::dtype`]).
#[derive(Debug, Clone)]
pub struct Samples<'a> {
    pub data: Cow<'a, [f64]>,
    pub dtype: i32,
}

/// A pick or a detection, as [`classify::Found`], and the id of a trace of
/// its instrument in place of the annotation.
pub type Found = classify::Found;

/// The seconds by which a response `exp(-2 pi f sin(pi / 2n) t)` of a
/// Butterworth filter of `corners` n falls by 1e-20.
fn settled(f: f64, corners: usize) -> f64 {
    46.0 / (std::f64::consts::TAU * f * (std::f64::consts::FRAC_PI_2 / corners as f64).sin())
}

/// The seconds a piece of Fourier resampling needs beyond its ends, where
/// the transform joins them.
const FOURIER_MARGIN: f64 = 10.0;

/// The seconds of samples at `rate` a piece needs before and after it.
fn margin(spec: &ModelSpec, rate: f64) -> f64 {
    let target = spec.sampling_rate;
    let filter = spec.filter.map_or(0.0, |f| {
        settled(f.freqmin.min((f.freqmax - f.freqmin) / 2.0), f.corners)
    });
    if rate == target {
        filter
    } else if py_mod(rate, target) == 0.0 {
        filter + settled(target / 2.0, 4)
    } else {
        filter + FOURIER_MARGIN
    }
}

/// `rate / target` as a ratio of whole numbers (samples in, samples out),
/// if there is one of at most 10,000 samples out and a million in.
fn ratio(rate: f64, target: f64) -> Option<(usize, usize)> {
    let r = rate / target;
    if py_mod(rate, target) == 0.0 {
        return (r <= 1e6).then_some((r as usize, 1));
    }
    // The convergents of the continued fraction.
    let (mut x, mut p, mut q) = (r, (1.0, r.floor()), (0.0, 1.0));
    while q.1 <= 1e4 && p.1 <= 1e6 {
        if (r - p.1 / q.1).abs() <= 1e-13 * r {
            return (p.1 >= 1.0).then_some((p.1 as usize, q.1 as usize));
        }
        x = 1.0 / (x - x.floor());
        p = (p.1, x.floor() * p.1 + p.0);
        q = (q.1, x.floor() * q.1 + q.0);
    }
    None
}

/// The traces of a channel that are one record, at their own rate.
#[derive(Debug)]
struct Record {
    span: Span,
    /// The sample at which each trace takes over, and its first of use.
    members: Vec<(usize, Read)>,
    /// Samples in and out of the resampling.
    ratio: (usize, usize),
    /// The stored type of the samples read so far.
    dtype: Option<i32>,
}

impl Record {
    /// Where the samples of `range` are.
    fn reads(&self, range: Range<usize>) -> Vec<Read> {
        let from = self.members.partition_point(|(at, _)| *at <= range.start);
        self.members[from.saturating_sub(1)..]
            .iter()
            .take_while(|(at, _)| *at < range.end)
            .filter_map(|&(at, r)| {
                let (a, b) = (range.start.max(at), range.end.min(at + r.count));
                (a < b).then(|| Read {
                    trace: r.trace,
                    first: r.first + (a - at),
                    count: b - a,
                })
            })
            .collect()
    }

    /// The span at the model's rate.
    fn resampled(&self, target: f64) -> Span {
        Span {
            npts: resample::samples(self.span.npts, self.span.sampling_rate, target),
            sampling_rate: target,
            ..self.span
        }
    }
}

/// Two reads of the same samples.
type Overlap = (Read, Read);

/// The records of the traces `members`, as [`stream::cleanup`] joins them,
/// and the overlaps whose samples must be equal for it (of at most `longest`
/// samples in both); `None` when two overlap without sharing a grid, or touch
/// without sharing a rate.
fn records(
    traces: &[Span],
    members: &[usize],
    ids: &[TraceId],
    target: f64,
    longest: usize,
) -> Result<Option<(Vec<Record>, Vec<Overlap>)>> {
    let spans: Vec<Span> = members.iter().map(|&i| traces[i]).collect();
    let (mut out, mut overlaps) = (Vec::new(), Vec::new());
    for channel in stream::by_id(&spans, ids)? {
        let mut open: Option<Record> = None;
        for i in channel {
            let (trace, span) = (members[i], spans[i]);
            if let Some(r) = &mut open {
                let delta = time::delta(r.span.sampling_rate);
                let gap = time::sub(span.start, time::add(r.span.end()?, delta)?) / delta;
                if gap <= MISALIGNMENT {
                    let aligned = (gap - gap.round()).abs() <= MISALIGNMENT;
                    if !aligned || span.sampling_rate != r.span.sampling_rate {
                        return Ok(None);
                    }
                    let shared = -gap.round() as usize;
                    let Some(at) = r.span.npts.checked_sub(shared) else {
                        return Ok(None);
                    };
                    let mut first = 0;
                    let most = (longest / 2).max(1);
                    for a in r.reads(at..r.span.npts.min(at + span.npts)) {
                        for k in (0..a.count).step_by(most) {
                            let count = most.min(a.count - k);
                            let held = Read {
                                first: a.first + k,
                                count,
                                ..a
                            };
                            overlaps.push((
                                held,
                                Read {
                                    trace,
                                    first,
                                    count,
                                },
                            ));
                            first += count;
                        }
                    }
                    if let Some(count) = span.npts.checked_sub(shared).filter(|&n| n > 0) {
                        let first = shared;
                        r.members.push((
                            r.span.npts,
                            Read {
                                trace,
                                first,
                                count,
                            },
                        ));
                        r.span.npts += count;
                    }
                    continue;
                }
            }
            let Some(ratio) = ratio(span.sampling_rate, target) else {
                return Ok(None);
            };
            let all = Read {
                trace,
                first: 0,
                count: span.npts,
            };
            out.extend(open.replace(Record {
                span,
                members: vec![(0, all)],
                ratio,
                dtype: None,
            }));
        }
        out.extend(open);
    }
    Ok(Some((out, overlaps)))
}

/// What a piece needs of a record.
#[derive(Debug)]
struct Block {
    record: usize,
    /// The samples of the record.
    raw: Range<usize>,
    /// Of what preprocessing makes of them, the part that goes into the
    /// array.
    part: Part,
}

/// A run of windows of a stretch.
#[derive(Debug)]
struct Piece {
    stretch: usize,
    /// Its first sample in the stretch, and how many it has.
    start: usize,
    samples: usize,
    /// The windows, from its first sample.
    offsets: Vec<usize>,
    /// The samples of the stretch it completes.
    done: Range<usize>,
    blocks: Vec<Block>,
}

/// An instrument that is read in pieces.
#[derive(Debug)]
struct Long {
    records: Vec<Record>,
    stretches: Vec<Stretch>,
}

impl Long {
    /// The pieces of its stretches, each of about `longest` samples of all
    /// components together.
    fn pieces(&self, spec: &ModelSpec, overlap: usize, longest: usize) -> Vec<Piece> {
        let faster = (self.records.iter())
            .map(|r| r.ratio.0 as f64 / r.ratio.1 as f64)
            .fold(1.0, f64::max);
        let n = spec.in_samples;
        let most = ((longest / spec.channels()) as f64 / faster) as usize;
        let mut out = Vec::new();
        for (stretch, s) in self.stretches.iter().enumerate() {
            let offsets = window_offsets(s.samples, n, overlap);
            let (mut a, mut b, mut done) = (0, 0, 0);
            while b < offsets.len() {
                let start = offsets[a];
                b = (b + 1).max(offsets.partition_point(|&o| o + n <= start.saturating_add(most)));
                let end = offsets.get(b).copied().unwrap_or(s.samples);
                let samples = offsets[b - 1] + n - start;
                out.push(Piece {
                    stretch,
                    start,
                    samples,
                    offsets: offsets[a..b].iter().map(|o| o - start).collect(),
                    done: done..end,
                    blocks: self.blocks(s, start..start + samples, spec),
                });
                done = end;
                a += offsets[a..b].partition_point(|&o| o + n <= done);
            }
        }
        out
    }

    /// What the samples `range` of a stretch need of the records.
    fn blocks(&self, stretch: &Stretch, range: Range<usize>, spec: &ModelSpec) -> Vec<Block> {
        let mut out = Vec::new();
        for p in &stretch.parts {
            let (a, b) = (range.start.max(p.at), range.end.min(p.at + p.count));
            if a >= b {
                continue;
            }
            let r = &self.records[p.trace];
            let (first, last) = (p.first + (a - p.at), p.first + (b - p.at));
            let (i, o) = r.ratio;
            let rate = r.span.sampling_rate;
            let beyond = (margin(spec, rate) * rate).ceil() as usize;
            // Whole numbers of samples out start at multiples of `i`.
            let from = (first / o * i).saturating_sub(beyond) / i * i;
            let npts = r.span.npts;
            let to = match (last.div_ceil(o) * i).saturating_add(beyond) {
                to if to < npts => to.next_multiple_of(i).min(npts),
                _ => npts,
            };
            out.push(Block {
                record: p.trace,
                raw: from..to,
                part: Part {
                    trace: out.len(),
                    first: first - from / i * o,
                    row: p.row,
                    at: a - range.start,
                    count: b - a,
                },
            });
        }
        out
    }
}

/// What to do next.
#[derive(Debug)]
enum Job {
    /// Annotate these traces.
    Whole(Vec<usize>),
    /// Compare the overlaps of the traces `members`, from the last; if all
    /// are equal, they are `records`.
    Compare {
        members: Vec<usize>,
        records: Vec<Record>,
        overlaps: Vec<Overlap>,
        batch: usize,
    },
    /// Pieces of [`Picker::long`].
    Pieces(Vec<Piece>),
    /// The instrument of the pieces that follow.
    Open(Long),
}

/// The predictions of the stretch at hand that may belong to a trigger which
/// is still on.
#[derive(Debug, Default)]
struct Held {
    /// By class.
    of: Vec<HeldClass>,
}

#[derive(Debug, Default, Clone)]
struct HeldClass {
    /// The first sample of the stretch with a prediction.
    begin: Option<usize>,
    /// Where `values` start, counted from that one.
    first: usize,
    values: Vec<f32>,
}

impl HeldClass {
    /// Adds the predictions from sample `at` of the stretch on, and gives
    /// what is found in them once all triggers are off (at the end of the
    /// stretch, they are).
    fn push(
        &mut self,
        mut values: Vec<f32>,
        at: usize,
        (label, rules): (usize, &[Rule]),
        (stretch, rate): (&Stretch, f64),
        last: bool,
    ) -> Result<Vec<Found>> {
        if self.begin.is_none() {
            // SeisBench's annotations start with the first prediction.
            let Some(b) = values.iter().position(|v| !v.is_nan()) else {
                return Ok(Vec::new());
            };
            values.drain(..b);
            self.begin = Some(at + b);
        }
        let old = self.values.len();
        self.values.append(&mut values);
        let off = (rules.iter().filter(|r| r.label == label))
            .map(Rule::off)
            .fold(f32::INFINITY, f32::min);
        let is_off = |v: &f32| v.is_nan() || *v < off;
        let end = if last {
            self.values.len()
        } else {
            match self.values[old..].iter().rposition(is_off) {
                Some(k) => old + k + 1,
                None => return Ok(Vec::new()),
            }
        };
        let begin = self.begin.expect("a first prediction") as f64;
        let annotation = classify::Trace {
            label,
            start: time::add(stretch.start, begin / rate)?,
            sampling_rate: rate,
            data: &self.values[..end],
        };
        let found = classify::trace_found(stretch.id, &annotation, self.first, rules)?;
        self.values.drain(..end);
        self.first += end;
        Ok(found)
    }
}

/// Picks and detections of traces whose samples are asked for as they are
/// needed (see the module).
pub struct Picker<'a> {
    traces: Vec<Span>,
    ids: &'a [TraceId],
    spec: &'a ModelSpec,
    params: &'a AnnotateParams,
    rules: &'a [Rule],
    net: &'a dyn Network,
    longest: usize,
    jobs: VecDeque<Job>,
    long: Option<Long>,
    held: Held,
    found: Vec<Found>,
    notes: Notes,
}

impl<'a> Picker<'a> {
    /// Of `traces` (their ids indexing `ids`), reading about `longest`
    /// samples at a time.
    pub fn new(
        traces: Vec<Span>,
        ids: &'a [TraceId],
        spec: &'a ModelSpec,
        params: &'a AnnotateParams,
        rules: &'a [Rule],
        net: &'a dyn Network,
        longest: usize,
    ) -> Result<Self> {
        annotate::check_model(spec, params, net)?;
        annotate::check_traces(&traces, ids)?;
        classify::check_rules(rules)?;
        let flexible = params.flexible_horizontal_components;
        let comp = group::comp_dict(&spec.component_order, flexible);
        let mut out = Self {
            ids,
            spec,
            params,
            rules,
            net,
            longest,
            jobs: VecDeque::new(),
            long: None,
            held: Held::default(),
            found: Vec::new(),
            notes: Notes {
                both_horizontals: group::both_horizontals(&traces, ids, &comp, flexible),
                ..Notes::default()
            },
            traces,
        };
        let mut together = Vec::new();
        let mut samples = 0_usize;
        for mut members in group::instruments(&out.traces, ids) {
            members.retain(|&i| out.traces[i].npts > 0);
            let n = out.samples(&members);
            if n > longest {
                for job in out.plan(members)? {
                    out.jobs.push_back(job);
                }
                continue;
            }
            if samples.saturating_add(n) > longest {
                out.jobs
                    .push_back(Job::Whole(std::mem::take(&mut together)));
                samples = 0;
            }
            together.append(&mut members);
            samples += n;
        }
        if !together.is_empty() {
            out.jobs.push_back(Job::Whole(together));
        }
        Ok(out)
    }

    /// The samples of traces, or of what resampling makes of them if that is
    /// more.
    fn samples(&self, members: &[usize]) -> usize {
        (members.iter().map(|&i| &self.traces[i])).fold(0, |sum, t| {
            let more = (self.spec.sampling_rate / t.sampling_rate).max(1.0);
            sum.saturating_add((t.npts as f64 * more) as usize)
        })
    }

    /// The jobs of traces of one instrument.
    fn plan(&mut self, members: Vec<usize>) -> Result<Vec<Job>> {
        if self.samples(&members) <= self.longest {
            return Ok(vec![Job::Whole(members)]);
        }
        let target = self.spec.sampling_rate;
        match records(&self.traces, &members, self.ids, target, self.longest)? {
            Some((records, overlaps)) => self.compared(members, records, overlaps),
            None => self.apart(members),
        }
    }

    /// The jobs of traces that are `records` if their overlaps are equal.
    fn compared(
        &mut self,
        members: Vec<usize>,
        records: Vec<Record>,
        overlaps: Vec<Overlap>,
    ) -> Result<Vec<Job>> {
        if !overlaps.is_empty() {
            // As many as fit, at least one.
            let mut samples = 0;
            let batch = (overlaps.iter().rev())
                .take_while(|(a, _)| {
                    samples += 2 * a.count;
                    samples <= self.longest
                })
                .count()
                .max(1);
            return Ok(vec![Job::Compare {
                members,
                records,
                overlaps,
                batch,
            }]);
        }
        let target = self.spec.sampling_rate;
        let spans: Vec<Span> = records.iter().map(|r| r.resampled(target)).collect();
        for pair in spans.windows(2) {
            let next = time::add(pair[0].end()?, time::delta(target))?;
            let gap = time::sub(pair[1].start, next) * target;
            // (joined after the resampling, or at odds)
            if pair[0].id == pair[1].id && gap <= MISALIGNMENT {
                return self.apart(members);
            }
        }
        let mut notes = Notes::default();
        let stretches = group::stretches(
            &spans,
            self.ids,
            self.spec,
            self.params.strict,
            self.params.flexible_horizontal_components,
            &mut notes,
        )?;
        self.notes.add(&notes);
        let long = Long { records, stretches };
        let pieces = long.pieces(self.spec, self.params.overlap, self.longest);
        let mut jobs = vec![Job::Open(long)];
        let mut samples = usize::MAX;
        for piece in pieces {
            let read: usize = piece.blocks.iter().map(|b| b.raw.len()).sum();
            let n = read.max(piece.samples * self.spec.channels());
            match jobs.last_mut() {
                Some(Job::Pieces(with)) if samples.saturating_add(n) <= self.longest => {
                    with.push(piece);
                    samples += n;
                }
                _ => {
                    jobs.push(Job::Pieces(vec![piece]));
                    samples = n;
                }
            }
        }
        Ok(jobs)
    }

    /// The jobs of traces that are no [`records`]: each run of them without
    /// a gap by itself, or all at once where there is one.
    fn apart(&mut self, mut members: Vec<usize>) -> Result<Vec<Job>> {
        let of = |i: &usize| self.traces[*i];
        members.sort_by_key(|i| of(i).start);
        let slowest = (members.iter().map(|i| of(i).sampling_rate)).fold(f64::INFINITY, f64::min);
        let far = 1.0 + 2.0 / slowest.min(self.spec.sampling_rate);
        let mut runs: Vec<Vec<usize>> = Vec::new();
        let mut end = i64::MIN;
        for i in members {
            let t = self.traces[i];
            match runs.last_mut() {
                Some(run) if time::sub(t.start, end) <= far => run.push(i),
                _ => runs.push(vec![i]),
            }
            end = end.max(t.end()?);
        }
        if runs.len() == 1 {
            return Ok(runs.into_iter().map(Job::Whole).collect());
        }
        let mut jobs = Vec::new();
        for run in runs {
            jobs.extend(self.plan(run)?);
        }
        Ok(jobs)
    }

    /// The samples to give next; `None` at the end.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Option<Vec<Read>> {
        while let Some(Job::Open(_)) = self.jobs.front() {
            let Some(Job::Open(long)) = self.jobs.pop_front() else {
                unreachable!("the job at the front");
            };
            self.long = Some(long);
        }
        Some(match self.jobs.front()? {
            Job::Whole(traces) => (traces.iter())
                .map(|&trace| Read {
                    trace,
                    first: 0,
                    count: self.traces[trace].npts,
                })
                .collect(),
            Job::Compare {
                overlaps, batch, ..
            } => (overlaps.iter().rev().take(*batch))
                .flat_map(|&(a, b)| [a, b])
                .collect(),
            Job::Pieces(pieces) => {
                let long = self.long.as_ref().expect("the instrument of the pieces");
                (pieces.iter().flat_map(|p| &p.blocks))
                    .flat_map(|b| long.records[b.record].reads(b.raw.clone()))
                    .collect()
            }
            Job::Open(_) => unreachable!("opened above"),
        })
    }

    /// Takes the samples that [`Picker::next`] asked for, in its order.
    pub fn give(&mut self, samples: Vec<Samples<'_>>) -> Result<()> {
        match self.jobs.pop_front() {
            Some(Job::Whole(traces)) => self.whole(&traces, samples),
            Some(Job::Compare {
                members,
                records,
                mut overlaps,
                batch,
            }) => {
                let equal = (samples.as_chunks().0.iter()).all(|[a, b]| a.data == b.data);
                let jobs = if equal {
                    overlaps.truncate(overlaps.len() - batch);
                    self.compared(members, records, overlaps)?
                } else {
                    self.apart(members)?
                };
                for job in jobs.into_iter().rev() {
                    self.jobs.push_front(job);
                }
                Ok(())
            }
            Some(Job::Pieces(pieces)) => self.pieces(&pieces, samples),
            _ => Err(MlError::input("no samples were asked for")),
        }
    }

    /// What was found (by trace in [`Found::trace`] the position of its id),
    /// in no order, and the notes on the waveforms.
    #[must_use]
    pub fn finish(self) -> (Vec<Found>, Notes) {
        (self.found, self.notes)
    }

    fn whole(&mut self, traces: &[usize], samples: Vec<Samples<'_>>) -> Result<()> {
        let input = (traces.iter().zip(samples))
            .map(|(&i, s)| Trace {
                id: self.traces[i].id,
                start: self.traces[i].start,
                sampling_rate: self.traces[i].sampling_rate,
                data: s.data,
                dtype: s.dtype,
                calib: 1.0,
            })
            .collect();
        let out = annotate(input, self.ids, self.spec, self.params, self.net)?;
        self.notes.add(&out.notes);
        let annotations: Vec<classify::Trace<'_>> = (out.annotations.iter())
            .map(|a| classify::Trace {
                label: a.label,
                start: a.start,
                sampling_rate: a.sampling_rate,
                data: &a.data,
            })
            .collect();
        for f in classify(&annotations, self.rules)? {
            let trace = out.annotations[f.trace].id;
            self.found.push(Found { trace, ..f });
        }
        Ok(())
    }

    fn pieces(&mut self, pieces: &[Piece], samples: Vec<Samples<'_>>) -> Result<()> {
        let long = self.long.as_mut().expect("the instrument of the pieces");
        let mut samples = samples.into_iter();
        let mut prepared = Vec::with_capacity(pieces.len());
        for piece in pieces {
            let mut traces = Vec::with_capacity(piece.blocks.len());
            for block in &piece.blocks {
                let record = &mut long.records[block.record];
                let reads = record.reads(block.raw.clone()).len();
                traces.push(join(record, samples.by_ref().take(reads), self.ids)?);
            }
            prepared.push(traces);
        }
        {
            use rayon::prelude::*;
            let ratios = pieces
                .iter()
                .map(|p| p.blocks.iter().map(|b| long.records[b.record].ratio));
            let all: Vec<_> = prepared
                .iter_mut()
                .flatten()
                .zip(ratios.flatten())
                .collect();
            let highpass = all
                .into_par_iter()
                .map(|(t, ratio)| prepare(t, self.spec, self.params.zerophase_resample, ratio))
                .collect::<Result<Vec<bool>>>()?;
            self.notes.became_highpass |= highpass.contains(&true);
        }
        let arrays = pieces.iter().zip(prepared).map(|(p, traces)| {
            let filled = Stretch {
                id: 0,
                start: 0,
                samples: p.samples,
                parts: p.blocks.iter().map(|b| b.part).collect(),
            };
            let data = annotate::fill(&filled, &traces, self.spec.channels());
            (data, p.offsets.clone())
        });
        let mut at = pieces.iter();
        let (held, found) = (&mut self.held, &mut self.found);
        let (rules, rate) = (self.rules, self.spec.sampling_rate);
        annotate::run(arrays, self.spec, self.params, self.net, |stack| {
            let p = at.next().expect("a stack for each piece");
            let stretch = &long.stretches[p.stretch];
            if p.done.start == 0 {
                held.of = vec![HeldClass::default(); self.net.classes()];
            }
            let last = p.done.end == stretch.samples;
            for (label, held) in held.of.iter_mut().enumerate() {
                if rules.iter().all(|r| r.label != label) {
                    continue;
                }
                let mut values = stack.class(label);
                values.truncate(p.done.end - p.start);
                values.drain(..p.done.start - p.start);
                let of = (stretch, rate);
                found.extend(held.push(values, p.done.start, (label, rules), of, last)?);
            }
            Ok(())
        })
    }
}

/// The samples of `reads` of a record, one after the other.
fn join<'s>(
    record: &mut Record,
    reads: impl Iterator<Item = Samples<'s>>,
    ids: &[TraceId],
) -> Result<Trace<'s>> {
    let mut data: Option<Cow<'s, [f64]>> = None;
    for s in reads {
        if *record.dtype.get_or_insert(s.dtype) != s.dtype {
            return Err(stream::unlike(&ids[record.span.id], "data type"));
        }
        match &mut data {
            None => data = Some(s.data),
            Some(d) => d.to_mut().extend_from_slice(&s.data),
        }
    }
    Ok(Trace {
        id: record.span.id,
        start: 0,
        sampling_rate: record.span.sampling_rate,
        data: data.unwrap_or_default(),
        dtype: FLOAT64,
        calib: 1.0,
    })
}

/// [`stream::preprocess`] of a block of a record, which starts at a whole
/// number of samples out and ends at one, or with the record: Fourier
/// resampling keeps the times of the samples only of whole numbers, so the
/// last sample is repeated up to one. Whether the band-pass became a
/// high-pass.
fn prepare(
    t: &mut Trace<'_>,
    spec: &ModelSpec,
    zerophase: bool,
    (i, o): (usize, usize),
) -> Result<bool> {
    let target = spec.sampling_rate;
    let highpass = stream::bandpass(t, spec)?;
    if t.sampling_rate == target {
        return Ok(highpass);
    }
    if o == 1 && py_mod(t.sampling_rate, target) == 0.0 {
        if let Some(r) = resample::resample(&t.data, t.sampling_rate, target, zerophase)? {
            t.data = Cow::Owned(r.data);
        }
        return Ok(highpass);
    }
    let whole = t.data.len().next_multiple_of(i);
    let last = t.data.last().copied().unwrap_or_default();
    t.data.to_mut().resize(whole, last);
    let data = resample::fourier(&t.data, t.sampling_rate, target, whole / i * o);
    t.data = Cow::Owned(data);
    Ok(highpass)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{Bandpass, Norm, NormAxes, Stacking};
    use ndarray::{Array3, ArrayView3};

    const RATE: f64 = 100.0;
    const WINDOW: usize = 40;
    const NS: i64 = 1_000_000_000;
    const START: i64 = 1_700_000_000 * NS;

    /// `y = x^2 / (1 + x^2)` of component 0 and 1.
    struct Fake;

    impl Network for Fake {
        fn channels(&self) -> usize {
            2
        }
        fn samples(&self) -> usize {
            WINDOW
        }
        fn classes(&self) -> usize {
            2
        }
        fn run(&self, x: ArrayView3<'_, f32>) -> Result<Array3<f32>> {
            let y = |x: f32| x * x / (1.0 + x * x);
            Ok(x.mapv(y))
        }
        fn parallel(&self) -> bool {
            true
        }
        fn batch_size(&self) -> usize {
            3
        }
    }

    fn spec(filter: Option<Bandpass>) -> ModelSpec {
        ModelSpec {
            component_order: "ZN".into(),
            in_samples: WINDOW,
            sampling_rate: RATE,
            norm: Norm::Peak,
            norm_axes: NormAxes::Channel,
            taper: false,
            filter,
        }
    }

    fn params(strict: bool, overlap: usize) -> AnnotateParams {
        AnnotateParams {
            overlap,
            blinding: (3, 3),
            stacking: Stacking::Avg,
            strict,
            flexible_horizontal_components: true,
            zerophase_resample: true,
            batch_size: 7,
        }
    }

    fn ids() -> Vec<TraceId> {
        [("A", "HHZ"), ("A", "HHN"), ("B", "HHZ"), ("B", "HHX")]
            .map(|(station, channel)| TraceId {
                network: "XX".into(),
                station: station.into(),
                location: String::new(),
                channel: channel.into(),
            })
            .to_vec()
    }

    const RULES: [Rule; 3] = [
        Rule {
            label: 0,
            threshold: 0.45,
            kind: classify::Kind::Pick,
        },
        Rule {
            label: 1,
            threshold: 0.45,
            kind: classify::Kind::Pick,
        },
        Rule {
            label: 1,
            threshold: 0.3,
            kind: classify::Kind::Detection,
        },
    ];

    /// A trace: its id, first sample on a grid of 10 ms, rate, samples, type.
    type Given = (usize, i64, f64, Vec<f64>, i32);

    fn span((id, start, rate, data, _): &Given) -> Span {
        Span {
            id: *id,
            start: START + start * 10_000_000,
            sampling_rate: *rate,
            npts: data.len(),
            t_offset: 0.0,
        }
    }

    /// What is found with parts of `longest` samples, sorted; the notes, and
    /// the samples of each read.
    fn find(
        given: &[Given],
        spec: &ModelSpec,
        params: &AnnotateParams,
        longest: usize,
    ) -> Result<(Vec<Found>, Notes, Vec<usize>)> {
        let ids = ids();
        let spans = given.iter().map(span).collect();
        let mut picker = Picker::new(spans, &ids, spec, params, &RULES, &Fake, longest)?;
        let mut sizes = Vec::new();
        while let Some(reads) = picker.next() {
            sizes.push(reads.iter().map(|r| r.count).sum());
            let samples = (reads.iter())
                .map(|r| Samples {
                    data: Cow::Borrowed(&given[r.trace].3[r.first..r.first + r.count]),
                    dtype: given[r.trace].4,
                })
                .collect();
            picker.give(samples)?;
        }
        assert!(picker.give(Vec::new()).is_err());
        let (mut found, notes) = picker.finish();
        for f in &mut found {
            // (any trace of the instrument)
            f.trace = usize::from(ids[f.trace].station == "B");
        }
        found.sort_by_key(|f| (f.trace, f.rule, f.start));
        Ok((found, notes, sizes))
    }

    /// Noise whose size changes, so that triggers last for a while.
    fn noise(seed: u64, n: usize) -> Vec<f64> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut out: Vec<f64> = (0..n)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = (s >> 11) as f64 / (1_u64 << 53) as f64 - 0.5;
                u * (1.0 + 3.0 * (i as f64 * 0.013).sin().powi(8))
            })
            .collect();
        for i in 1..n {
            out[i] += 0.9 * out[i - 1];
        }
        out
    }

    const LONG: usize = usize::MAX;

    #[test]
    fn pieces_give_what_the_whole_gives() {
        let given = vec![
            (0, 0, RATE, noise(1, 9000), 12),
            (1, 250, RATE, noise(2, 3000), 12),
            // a gap inside a piece, and one that ends near a seam
            (1, 3260, RATE, noise(3, 990), 12),
            (1, 4300, RATE, noise(4, 4700), 12),
            (2, 17, RATE, noise(5, 800), 12),
        ];
        for strict in [false, true] {
            for overlap in [0, 10, 33] {
                let (spec, params) = (spec(None), params(strict, overlap));
                let (want, notes, sizes) = find(&given, &spec, &params, LONG).unwrap();
                assert!(want.len() > 40, "{}", want.len());
                assert_eq!(sizes, [18_490]);
                for longest in [1, 500, 1717, 4000, 18_000] {
                    let (got, n, sizes) = find(&given, &spec, &params, longest).unwrap();
                    assert_eq!(got, want, "{strict} {overlap} {longest}");
                    assert_eq!(n, notes);
                    if longest >= 500 {
                        let most = sizes.iter().max().unwrap();
                        assert!(*most <= longest.max(800), "{most} of {longest}");
                    }
                }
            }
        }
    }

    #[test]
    fn records_that_follow_or_repeat_each_other_are_one() {
        let x = noise(7, 6000);
        let cut = |a: usize, b: usize| (0, a as i64, RATE, x[a..b].to_vec(), 12);
        let (spec, params) = (spec(None), params(false, 10));
        let (want, _, sizes) = find(&[cut(0, 6000)], &spec, &params, 900).unwrap();
        // Day files that follow each other, share their last sample, or
        // more, or lie in one another.
        let files = [
            vec![cut(0, 2000), cut(2000, 4100), cut(4100, 6000)],
            vec![cut(0, 2001), cut(2000, 4101), cut(4100, 6000)],
            vec![cut(4000, 6000), cut(0, 2500), cut(1700, 4300)],
            vec![cut(0, 4000), cut(500, 900), cut(500, 6000), cut(0, 6000)],
        ];
        for given in &files {
            let (got, notes, read) = find(given, &spec, &params, 900).unwrap();
            assert_eq!(got, want);
            assert_eq!(find(given, &spec, &params, LONG).unwrap().0, want);
            assert!(!notes.mismatching_records);
            assert!(read.iter().all(|&n| n <= 900), "{read:?}");
        }
        assert!(sizes.len() > 6);
        // One that says otherwise: the whole of what it touches, as before,
        // but not what is after a gap.
        let mut other = vec![cut(0, 1500), cut(1400, 3000), cut(3900, 6000)];
        other[1].3[50] += 1.0;
        let (got, notes, read) = find(&other, &spec, &params, 900).unwrap();
        assert!(notes.mismatching_records);
        let (want, whole, _) = find(&other, &spec, &params, LONG).unwrap();
        assert_eq!((got, notes), (want, whole));
        assert_eq!(
            read.iter().filter(|&&n| n > 900).collect::<Vec<_>>(),
            [&3100]
        );
    }

    #[test]
    fn unlike_records_fail_as_in_the_whole() {
        let x = noise(8, 4000);
        let given = |dtype| {
            [
                (0, 0, RATE, x[..2000].to_vec(), 12),
                (0, 2000, RATE, x[2000..].to_vec(), dtype),
            ]
        };
        let (spec, params) = (spec(None), params(false, 10));
        assert!(find(&given(12), &spec, &params, 500).is_ok());
        for longest in [500, LONG] {
            let e = find(&given(5), &spec, &params, longest).unwrap_err();
            assert!(e.to_string().contains("differ in data type"), "{e}");
        }
        // Another rate: not one record, and no grid to share.
        let mut mixed = given(12);
        mixed[1].2 = 50.0;
        for longest in [500, LONG] {
            let e = find(&mixed, &spec, &params, longest).unwrap_err();
            assert!(e.to_string().contains("differ in sampling rate"), "{e}");
        }
    }

    /// How many of `a` are not in `b` at the same times, and the largest
    /// difference of the others' values.
    fn compare(a: &[Found], b: &[Found]) -> (usize, f32) {
        let times = |f: &Found| (f.rule, f.start, f.end, f.peak);
        let of: std::collections::HashMap<_, f32> =
            b.iter().map(|f| (times(f), f.peak_value)).collect();
        let (mut lost, mut most) = (0, 0.0_f32);
        for f in a {
            match of.get(&times(f)) {
                Some(v) => most = most.max((v - f.peak_value).abs()),
                None => lost += 1,
            }
        }
        (lost, most)
    }

    const BAND: Bandpass = Bandpass {
        freqmin: 1.0,
        freqmax: 45.0,
        corners: 2,
        zerophase: true,
    };

    #[test]
    fn filters_and_rates_need_margins() {
        // (rate, filter, tolerance, picks that differ): what the filters
        // leave beyond the margins is rounding. Fourier resampling to a
        // lower rate cuts the spectrum off, and that reaches further.
        for (rate, filter, tolerance, differ) in [
            (100.0, Some(BAND), 1e-4, 0),
            (200.0, None, 1e-6, 0),
            (500.0, Some(BAND), 1e-4, 0),
            (125.0, None, 2e-3, 3),
            (40.0, None, 1e-4, 0),
        ] {
            let given = [(0, 0, rate, noise(9, 60_000), 12)];
            let (spec, params) = (spec(filter), params(false, 10));
            let (want, notes, _) = find(&given, &spec, &params, LONG).unwrap();
            let (got, n, sizes) = find(&given, &spec, &params, 6_000).unwrap();
            assert!(want.len() > 50, "{}", want.len());
            assert!(sizes.len() > 10);
            assert_eq!(n, notes);
            // Fourier resampling joins the ends of a record, or of a piece.
            let ends = if rate == 125.0 || rate == 40.0 { NS } else { 0 };
            let last = span(&given[0]).end().unwrap() - ends;
            let inside = |found: Vec<Found>| -> Vec<Found> {
                (found.into_iter())
                    .filter(|f| f.start >= START + ends && f.end <= last)
                    .collect()
            };
            let (got, want) = (inside(got), inside(want));
            for (a, b) in [(&got, &want), (&want, &got)] {
                let (lost, off) = compare(a, b);
                assert!(
                    lost <= differ && off <= tolerance,
                    "{rate} Hz: {lost}, {off}"
                );
            }
        }
    }

    #[test]
    fn a_nan_stays_in_its_pieces() {
        let clean = vec![(0, 0, RATE, noise(11, 20_000), 12)];
        let mut broken = clean.clone();
        broken[0].3[5_000] = f64::NAN;
        let params = params(false, 10);
        let plain = spec(None);
        let (want, ..) = find(&broken, &plain, &params, LONG).unwrap();
        assert_eq!(find(&broken, &plain, &params, 2_000).unwrap().0, want);
        // A filter carries it to both ends of what it is given.
        let spec = spec(Some(BAND));
        assert!(find(&broken, &spec, &params, LONG).unwrap().0.is_empty());
        let far = |found: Vec<Found>| -> Vec<Found> {
            let at = |sample: i64| START + sample * 10_000_000;
            (found.into_iter())
                .filter(|f| f.end < at(2_000) || f.start > at(8_000))
                .collect()
        };
        let want = far(find(&clean, &spec, &params, LONG).unwrap().0);
        let got = far(find(&broken, &spec, &params, 2_000).unwrap().0);
        assert!(want.len() > 20, "{}", want.len());
        let (lost, off) = compare(&want, &got);
        assert!(lost == 0 && got.len() == want.len() && off <= 1e-4);
    }

    #[test]
    fn rates_as_ratios() {
        assert_eq!(ratio(100.0, 100.0), Some((1, 1)));
        assert_eq!(ratio(500.0, 100.0), Some((5, 1)));
        assert_eq!(ratio(125.0, 100.0), Some((5, 4)));
        assert_eq!(ratio(40.0, 100.0), Some((2, 5)));
        assert_eq!(ratio(99.98, 100.0), Some((4999, 5000)));
        assert_eq!(ratio(0.001, 100.0), None);
        assert_eq!(ratio(1.0 / f64::from(0.013_f32), 100.0), None);
        // such a rate leaves the instrument whole
        let given = [(0, 0, 100.000_001_3, noise(1, 3000), 12)];
        let (_, _, sizes) = find(&given, &spec(None), &params(false, 10), 500).unwrap();
        assert_eq!(sizes, [3000]);
    }

    #[test]
    fn small_instruments_go_together() {
        let sizes = |rate, longest| {
            let given: Vec<Given> = (0..2)
                .map(|k| (2 * k, 0, rate, noise(k as u64, 300), 12))
                .chain([(3, 0, RATE, Vec::new(), 12)])
                .collect();
            let (spec, params) = (spec(None), params(false, 10));
            find(&given, &spec, &params, longest).unwrap().2
        };
        assert_eq!(sizes(RATE, 600), [600]);
        assert_eq!(sizes(RATE, 599), [300, 300]);
        // Resampled, they are more.
        assert_eq!(sizes(RATE / 2.0, 1200), [600]);
        assert_eq!(sizes(RATE / 2.0, 1199), [300, 300]);
        assert!(
            find(&[], &spec(None), &params(false, 10), 9)
                .unwrap()
                .2
                .is_empty()
        );
        let bad = [(9, 0, RATE, vec![0.0], 12)];
        assert!(find(&bad, &spec(None), &params(false, 10), 9).is_err());
    }

    proptest::proptest! {
        /// Any records on the model's grid or beside it, with gaps and
        /// overlaps, give the same in pieces of any size.
        #[test]
        fn any_records(
            parts in proptest::collection::vec(
                (0_usize..4, 0_i64..1500, 0_usize..900, 0_u8..6, proptest::bool::ANY), 1..9),
            strict in proptest::bool::ANY,
            overlap in 0_usize..WINDOW,
            longest in 1_usize..3000,
        ) {
            let base: Vec<Vec<f64>> = (0..4).map(|k| noise(k, 2400)).collect();
            let given: Vec<Given> = parts
                .into_iter()
                .map(|(id, start, n, rate, same)| {
                    let a = start as usize;
                    let data = if same { base[id][a..a + n].to_vec() } else { noise(a as u64, n) };
                    let rate = [RATE, RATE, RATE, RATE, 200.0, 300.0][usize::from(rate)];
                    (id, start, rate, data, 12)
                })
                .collect();
            let (spec, params) = (spec(None), params(strict, overlap));
            let want = find(&given, &spec, &params, LONG);
            let got = find(&given, &spec, &params, longest);
            match (want, got) {
                (Ok((want, notes, _)), Ok((got, n, _))) => {
                    proptest::prop_assert_eq!(notes, n);
                    proptest::prop_assert_eq!(want.len(), got.len());
                    for (a, b) in want.iter().zip(&got) {
                        proptest::prop_assert_eq!(
                            (a.trace, a.rule, a.start, a.end, a.peak),
                            (b.trace, b.rule, b.start, b.end, b.peak)
                        );
                        proptest::prop_assert!((a.peak_value - b.peak_value).abs() < 2e-3);
                    }
                }
                (Err(a), Err(b)) => proptest::prop_assert_eq!(a.to_string(), b.to_string()),
                (a, b) => proptest::prop_assert!(false, "{a:?} {b:?}"),
            }
        }
    }
}
