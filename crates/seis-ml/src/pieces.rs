//! Picks of recordings of any length, read and annotated in pieces.
//!
//! [`Picker`] is given where the traces lie, not their samples. It says
//! which samples it needs next ([`Picker::next`]), and takes them
//! ([`Picker::give`]). Stations of at most `longest` samples go through
//! [`annotate`], several small ones together. A larger one goes through the
//! same steps, each done on where its traces lie:
//!
//! - Traces that follow each other, or share equal samples, are one
//!   [`Record`]. Only shared samples are read for this ([`Channel`]).
//! - The records at the model's rate are joined again, and those at odds
//!   dropped, as [`stream::sanitize`] does: [`group::stretches`] gives the
//!   arrays of the rest ([`Long`]), and [`one_at_a_time`] the parts of them
//!   that are read where a station has several instruments.
//! - An array is cut between windows into pieces of about `longest` samples
//!   ([`Piece`]). The next one starts with the first window that reaches past
//!   the samples this one completes, so every sample gets the sum of the same
//!   windows in the same order, and the stacked predictions are those of the
//!   whole, bit for bit.
//! - The filters of the model need samples before and after a piece:
//!   [`margin`] is where what lies beyond has no more effect than rounding.
//!   A record whose rate has no [`resample::ratio`] to the model's is
//!   resampled whole, and kept while pieces need it.
//! - A trigger that is on at the end of a piece goes on in the next
//!   ([`Trigger`]).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::Range;

use rayon::prelude::*;
use seis_waveform::merge::{Step, step};
use seis_waveform::time::{self, py_mod};

use crate::annotate::{self, Windows, annotate};
use crate::choice::{Instruments, one_at_a_time, over, seconds};
use crate::classify::{self, Found, Rule, Source, Trigger, classify};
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

/// Traces of one id that are one, as [`stream::cleanup`] makes them.
#[derive(Debug, Clone)]
struct Record {
    span: Span,
    /// [`Trace::dtype`].
    dtype: i32,
    /// The sample at which each trace takes over, and its samples from there
    /// on.
    members: Vec<(usize, Read)>,
}

impl Record {
    fn new(trace: usize, span: Span, dtype: i32) -> Self {
        let all = Read {
            trace,
            first: 0,
            count: span.npts,
        };
        Self {
            span,
            dtype,
            members: vec![(0, all)],
        }
    }

    /// Where the samples of `range` are, one after the other.
    fn reads(&self, range: Range<usize>) -> impl Iterator<Item = Read> {
        let from = self.members.partition_point(|(at, _)| *at <= range.start);
        self.members[from.saturating_sub(1)..]
            .iter()
            .take_while(move |(at, _)| *at < range.end)
            .filter_map(move |&(at, r)| {
                let (a, b) = (range.start.max(at), range.end.min(at + r.count));
                (a < b).then(|| Read {
                    trace: r.trace,
                    first: r.first + (a - at),
                    count: b - a,
                })
            })
    }

    /// Adds the trace `next`, which starts no earlier, and follows or shares
    /// equal samples (``Trace.__add__``).
    fn add(&mut self, next: &Self, ids: &[TraceId]) -> Result<()> {
        if self.span.sampling_rate != next.span.sampling_rate {
            return Err(stream::unlike(&ids[self.span.id], "sampling rate"));
        }
        if self.dtype != next.dtype {
            return Err(stream::unlike(&ids[self.span.id], "data type"));
        }
        let Some(at) = stream::takes_over(&self.span, &next.span)? else {
            return Ok(());
        };
        self.members.retain_mut(|(from, r)| {
            r.count = r.count.min(at.saturating_sub(*from));
            r.count > 0
        });
        self.members
            .extend(next.members.iter().map(|&(from, r)| (at + from, r)));
        self.span.npts = at + next.span.npts;
        Ok(())
    }
}

/// The traces of one id on their way into records.
#[derive(Debug)]
struct Channel {
    /// Those to come, by start and end.
    rest: std::vec::IntoIter<Record>,
    /// The sample interval of the first, for which alignment counts.
    delta: f64,
    records: Vec<Record>,
    current: Record,
    /// The next trace, if samples decide whether it belongs to `current`,
    /// and the shared samples of both that are still to compare.
    shares: Option<(Record, Range<usize>, Range<usize>)>,
}

impl Channel {
    /// Goes on to the next trace that shares samples with `current`.
    fn advance(&mut self, ids: &[TraceId]) -> Result<()> {
        while let Some(mut next) = self.rest.next() {
            let (current, trace) = (self.current.span.segment(), next.span.segment());
            let (start, how) = step(&current, &trace, self.delta, MISALIGNMENT)?;
            next.span.start = start;
            match how {
                Step::Shares { held, new } if held.len() == new.len() && !held.is_empty() => {
                    self.shares = Some((next, held, new));
                    return Ok(());
                }
                Step::Follows => self.current.add(&next, ids)?,
                Step::Shares { .. } | Step::Apart => self.part(next),
            }
        }
        Ok(())
    }

    /// `next` does not belong to the current record: it starts another.
    fn part(&mut self, next: Record) {
        let done = std::mem::replace(&mut self.current, next);
        self.records.push(done);
    }

    /// The samples to compare next, at most `most` of each side: those of
    /// the current record, and those of the next trace.
    fn asks(&self, most: usize) -> Option<(Vec<Read>, Vec<Read>)> {
        let (next, held, new) = self.shares.as_ref()?;
        let n = held.len().min(most);
        Some((
            self.current.reads(held.start..held.start + n).collect(),
            next.reads(new.start..new.start + n).collect(),
        ))
    }

    /// What became of those `n` samples.
    fn compared(&mut self, n: usize, equal: bool, ids: &[TraceId]) -> Result<()> {
        let Some((next, mut held, mut new)) = self.shares.take() else {
            return Ok(());
        };
        (held.start, new.start) = (held.start + n, new.start + n);
        if equal && !held.is_empty() {
            self.shares = Some((next, held, new));
            return Ok(());
        }
        if equal {
            self.current.add(&next, ids)?;
        } else {
            self.part(next);
        }
        self.advance(ids)
    }
}

/// The channels of `traces`, each up to the first samples to compare.
fn channels(traces: Vec<Record>, ids: &[TraceId]) -> Result<Vec<Channel>> {
    let spans: Vec<Span> = traces.iter().map(|r| r.span).collect();
    let mut traces: Vec<Option<Record>> = traces.into_iter().map(Some).collect();
    let mut out = Vec::new();
    for of in stream::by_id(&spans, ids)? {
        let mut rest = of
            .into_iter()
            .map(|i| traces[i].take().expect("each trace once"))
            .collect::<Vec<_>>()
            .into_iter();
        let current = rest.next().expect("a group is not empty");
        let mut channel = Channel {
            rest,
            delta: time::delta(current.span.sampling_rate),
            records: Vec::new(),
            current,
            shares: None,
        };
        channel.advance(ids)?;
        out.push(channel);
    }
    Ok(out)
}

/// The records of channels without samples left to compare.
fn records(channels: Vec<Channel>) -> Vec<Record> {
    let of = |mut c: Channel| {
        c.records.push(c.current);
        c.records
    };
    channels.into_iter().flat_map(of).collect()
}

/// How much of the instrument of a trace is annotated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Share {
    /// Whether samples of it are needed.
    pub read: bool,
    /// For how long (s) something would be predicted from it if it were alone
    /// at its station, and for how long something is.
    pub alone: f64,
    pub chosen: f64,
}

/// The [`Share`] of the instrument of each trace, as far as the times tell:
/// samples that two traces of one id share are taken to be equal, but as they
/// may not be, all instruments of their station are read. An instrument that
/// has its station for itself is not looked at: its share has no numbers.
/// `recorded` as for [`annotate`].
pub fn shares(
    traces: &[Span],
    dtypes: &[i32],
    ids: &[TraceId],
    recorded: &[(i64, i64)],
    spec: &ModelSpec,
    params: &AnnotateParams,
) -> Result<Vec<Share>> {
    spec.validate()?;
    annotate::check_traces(traces, ids)?;
    check_types(traces, dtypes)?;
    let instruments = Instruments::new(traces, ids, recorded, spec.sampling_rate);
    let mut stations: HashMap<String, Vec<Vec<usize>>> = HashMap::new();
    for of in group::instruments(traces, ids) {
        let site = ids[traces[of[0]].id].site();
        stations.entry(site).or_default().push(of);
    }
    let unknown = Share {
        read: true,
        alone: f64::NAN,
        chosen: f64::NAN,
    };
    let mut out = vec![unknown; traces.len()];
    for station in stations.into_values().filter(|s| s.len() > 1) {
        let (mut all, mut failed, mut shared) = (Vec::new(), Vec::new(), false);
        for of in &station {
            let records = (of.iter().filter(|&&i| traces[i].npts > 0))
                .map(|&i| Record::new(i, traces[i], dtypes[i]))
                .collect();
            match stretches(records, ids, spec, params) {
                Ok((found, some)) => {
                    all.extend(found);
                    shared |= some;
                    failed.push(None);
                }
                // (no matter, if the others are annotated all that time)
                Err(e) => {
                    all.push(over(of, traces, ids, spec.sampling_rate));
                    failed.push(Some(e));
                }
            }
        }
        let long = |stretches: &[Stretch], of: &[usize]| {
            let number = |id| instruments.number(id);
            let own = (stretches.iter()).filter(|s| number(s.id) == number(traces[of[0]].id));
            seconds(own, spec, params)
        };
        let alone: Vec<f64> = station.iter().map(|of| long(&all, of)).collect();
        let kept = one_at_a_time(all, ids, &instruments, spec, params)?;
        for ((of, alone), failed) in station.iter().zip(alone).zip(failed) {
            let chosen = long(&kept, of);
            let read = match failed {
                Some(e) if chosen > 0.0 => return Err(e),
                Some(_) => false,
                // (what is too short for a window is noted)
                None => shared || chosen > 0.0 || alone == 0.0,
            };
            for &i in of {
                out[i] = Share {
                    read,
                    alone,
                    chosen,
                };
            }
        }
    }
    Ok(out)
}

/// Where the instrument of `traces` is annotated alone, if the samples that two
/// of them share are equal, and whether there are any.
fn stretches(
    traces: Vec<Record>,
    ids: &[TraceId],
    spec: &ModelSpec,
    params: &AnnotateParams,
) -> Result<(Vec<Stretch>, bool)> {
    let (mut channels, mut shared) = (channels(traces, ids)?, false);
    for c in &mut channels {
        while let Some((_, held, _)) = &c.shares {
            shared = true;
            c.compared(held.len(), true, ids)?;
        }
    }
    let (records, notes) = (records(channels), &mut Notes::default());
    let long = Long::new(records, ids, spec, params, None, usize::MAX, notes)?;
    let stretches = long.stretches.into_iter().map(|(s, _)| s).collect();
    Ok((stretches, shared))
}

/// Checks that each trace has a type.
fn check_types(traces: &[Span], dtypes: &[i32]) -> Result<()> {
    if dtypes.len() == traces.len() {
        return Ok(());
    }
    Err(MlError::input(format!(
        "{} data types for {} traces",
        dtypes.len(),
        traces.len()
    )))
}

/// What a piece needs of a record.
#[derive(Debug)]
struct Block {
    record: usize,
    /// The samples of the record; none of one that is kept.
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

/// A station that is read in pieces.
#[derive(Debug)]
struct Long {
    /// At their own rates; at which numbers of samples in and out of the
    /// resampling a piece may start, if the rates have a ratio.
    records: Vec<(Record, Option<(usize, usize)>)>,
    /// At the model's rate: their traces are the `records`.
    joined: Vec<Record>,
    /// Of these, and the samples a piece may have.
    stretches: Vec<(Stretch, usize)>,
    /// Where the next piece starts: the stretch, its windows from the first
    /// to take up to those that a piece had, and its samples that are done.
    at: (usize, Range<usize>, usize),
    /// A piece that did not fit into `batch`.
    waiting: Option<Piece>,
    /// The pieces at hand, and the records they need whole.
    batch: Vec<Piece>,
    load: Vec<usize>,
    /// Records without a ratio, as preprocessing makes them, while pieces
    /// need them.
    kept: HashMap<usize, Vec<f64>>,
    /// By rule: the start of the annotation, and the trigger.
    triggers: Vec<(Option<i64>, Trigger)>,
}

impl Long {
    /// Of the records that the traces of a station make, one of `instruments`
    /// at each time, if given. What the preprocessing and the grouping of them
    /// say goes into `notes`.
    fn new(
        records: Vec<Record>,
        ids: &[TraceId],
        spec: &ModelSpec,
        params: &AnnotateParams,
        instruments: Option<&Instruments>,
        longest: usize,
        notes: &mut Notes,
    ) -> Result<Self> {
        let target = spec.sampling_rate;
        let records: Vec<_> = (records.into_iter())
            .map(|mut r| {
                let rate = r.span.sampling_rate;
                r.span.npts = resample::whole(r.span.npts, rate, target);
                // (ObsPy's window is half a step off for an odd number)
                let even = if py_mod(rate, target) == 0.0 { 1 } else { 2 };
                let of = resample::ratio(rate, target)
                    .map(|(i, o)| (even * i, even * o))
                    .filter(|(i, _)| *i <= r.span.npts);
                (r, of)
            })
            .collect();
        let mut resampled = Vec::with_capacity(records.len());
        for (k, (Record { span, dtype, .. }, _)) in records.iter().enumerate() {
            let rate = span.sampling_rate;
            notes.one_sample |= resample::check(span.npts, rate, target)?;
            let as_stored = rate == target && spec.filter.is_none();
            let span = Span {
                npts: resample::samples(span.npts, rate, target),
                sampling_rate: target,
                ..*span
            };
            resampled.push(Record::new(
                k,
                span,
                if as_stored { *dtype } else { FLOAT64 },
            ));
        }
        // [`stream::sanitize`]. Records that share samples here were at odds
        // before, so they are taken to be so still.
        let mut channels = channels(resampled, ids)?;
        for c in &mut channels {
            while c.shares.is_some() {
                c.compared(0, false, ids)?;
            }
        }
        let mut joined = self::records(channels);
        let spans: Vec<Span> = joined.iter().map(|r| r.span).collect();
        let mut drop = stream::mismatching(&spans, ids, notes)?.into_iter();
        joined.retain(|_| !drop.next().expect("one for each record"));
        let spans: Vec<Span> = joined.iter().map(|r| r.span).collect();
        let mut of = Notes::default();
        let mut stretches = group::stretches(
            &spans,
            ids,
            spec,
            params.strict,
            params.flexible_horizontal_components,
            &mut of,
        )?;
        notes.add(of);
        if let Some(instruments) = instruments {
            stretches = one_at_a_time(stretches, ids, instruments, spec, params)?;
        }
        let stretches = (stretches.into_iter())
            .map(|s| {
                // A sample of the stretch is one of each channel, at its rate.
                let mut faster: HashMap<usize, f64> = HashMap::new();
                for p in &s.parts {
                    for (_, r) in &joined[p.trace].members {
                        let span = records[r.trace].0.span;
                        let of = faster.entry(span.id).or_insert(1.0);
                        *of = of.max(span.sampling_rate / target);
                    }
                }
                let each = faster.values().sum::<f64>().max(spec.channels() as f64);
                let most = (longest as f64 / each) as usize;
                (s, most)
            })
            .collect();
        Ok(Self {
            records,
            joined,
            stretches,
            at: (0, 0..0, 0),
            waiting: None,
            batch: Vec::new(),
            load: Vec::new(),
            kept: HashMap::new(),
            triggers: Vec::new(),
        })
    }

    /// The next piece, if there is one left.
    fn piece(&mut self, spec: &ModelSpec, overlap: usize) -> Option<Piece> {
        let (stretch, Range { start: a, end: b }, done) = self.at.clone();
        let (s, most) = self.stretches.get(stretch)?;
        let n = spec.in_samples;
        let windows = Windows::new(s.samples, n, overlap);
        let start = windows.start(a);
        let b = windows.before(start.saturating_add(*most)).max(b + 1);
        let samples = windows.start(b - 1) + n - start;
        let (end, next) = if b < windows.count {
            let end = windows.start(b);
            (end, (stretch, windows.before(end).clamp(a, b)..b, end))
        } else {
            (s.samples, (stretch + 1, 0..0, 0))
        };
        let piece = Piece {
            stretch,
            start,
            samples,
            offsets: (a..b).map(|k| windows.start(k) - start).collect(),
            done: done..end,
            blocks: self.blocks(s, start..start + samples, spec),
        };
        self.at = next;
        Some(piece)
    }

    /// What the samples `range` of a stretch need of the records.
    fn blocks(&self, stretch: &Stretch, range: Range<usize>, spec: &ModelSpec) -> Vec<Block> {
        let mut out = Vec::new();
        for p in &stretch.parts {
            let (a, b) = (range.start.max(p.at), range.end.min(p.at + p.count));
            if a >= b {
                continue;
            }
            let mut at = a - range.start;
            let of = p.first + (a - p.at)..p.first + (b - p.at);
            for Read {
                trace: record,
                first,
                count,
            } in self.joined[p.trace].reads(of)
            {
                let (raw, first) = self.raw(record, first..first + count, spec);
                out.push(Block {
                    record,
                    raw,
                    part: Part {
                        trace: out.len(),
                        first,
                        row: p.row,
                        at,
                        count,
                    },
                });
                at += count;
            }
        }
        out
    }

    /// The samples of a record that its samples `range` at the model's rate
    /// need, and which of what becomes of them the first is.
    fn raw(&self, record: usize, range: Range<usize>, spec: &ModelSpec) -> (Range<usize>, usize) {
        let (r, Some((i, o))) = &self.records[record] else {
            return (0..0, range.start);
        };
        let rate = r.span.sampling_rate;
        let beyond = (margin(spec, rate) * rate).ceil() as usize;
        // Whole numbers of samples out start at multiples of `i`.
        let from = (range.start / o * i).saturating_sub(beyond) / i * i;
        let npts = r.span.npts;
        let to = match (range.end.div_ceil(*o) * i).saturating_add(beyond) {
            to if to < npts => to.next_multiple_of(*i).min(npts),
            _ => npts,
        };
        (from..to, range.start - from / i * o)
    }

    /// Fills the batch with as many pieces as fit into `longest` samples, at
    /// least one if there is one.
    fn fill(&mut self, spec: &ModelSpec, overlap: usize, longest: usize) {
        let mut samples = 0_usize;
        while let Some(piece) = self.waiting.take().or_else(|| self.piece(spec, overlap)) {
            let mut load: Vec<usize> = (piece.blocks.iter().map(|b| b.record))
                .filter(|r| self.records[*r].1.is_none())
                .filter(|r| !self.kept.contains_key(r) && !self.load.contains(r))
                .collect();
            load.sort_unstable();
            load.dedup();
            let read: usize = (piece.blocks.iter().map(|b| b.raw.len()))
                .chain(load.iter().map(|&r| self.records[r].0.span.npts))
                .sum();
            samples = samples.saturating_add(read.max(piece.samples * spec.channels()));
            if !self.batch.is_empty() && samples > longest {
                self.waiting = Some(piece);
                return;
            }
            self.load.append(&mut load);
            self.batch.push(piece);
        }
    }

    /// The samples that the batch needs.
    fn reads(&self) -> Vec<Read> {
        let load = (self.load.iter()).map(|&r| (r, 0..self.records[r].0.span.npts));
        load.flat_map(|(r, range)| self.records[r].0.reads(range))
            .chain(self.batch.iter().flat_map(|p| self.of(p)))
            .collect()
    }

    /// The samples that a piece needs, but for those of records it needs whole.
    fn of(&self, piece: &Piece) -> impl Iterator<Item = Read> {
        (piece.blocks.iter()).flat_map(|b| self.records[b.record].0.reads(b.raw.clone()))
    }
}

/// What is at hand.
#[derive(Debug)]
enum Stage {
    /// Traces to annotate.
    Whole(Vec<usize>),
    /// The traces of a long station become records.
    Records(Vec<Channel>),
    Pieces(Box<Long>),
}

/// Picks and detections of traces whose samples are asked for as they are
/// needed (see the module).
pub struct Picker<'a> {
    traces: Vec<Span>,
    dtypes: &'a [i32],
    ids: &'a [TraceId],
    recorded: &'a [(i64, i64)],
    instruments: Instruments,
    spec: &'a ModelSpec,
    params: &'a AnnotateParams,
    rules: &'a [Rule],
    net: &'a dyn Network,
    longest: usize,
    /// The traces of small stations that go together, or of a long one.
    waiting: VecDeque<(bool, Vec<usize>)>,
    stage: Option<Stage>,
    asked: Vec<Read>,
    found: Vec<Found>,
    notes: Notes,
}

impl<'a> Picker<'a> {
    /// Of `traces` (their ids indexing `ids`) with samples stored as `dtypes`
    /// ([`Trace::dtype`]) and `recorded` as for [`annotate`], reading about
    /// `longest` samples at a time.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        traces: Vec<Span>,
        dtypes: &'a [i32],
        ids: &'a [TraceId],
        recorded: &'a [(i64, i64)],
        spec: &'a ModelSpec,
        params: &'a AnnotateParams,
        rules: &'a [Rule],
        net: &'a dyn Network,
        longest: usize,
    ) -> Result<Self> {
        annotate::check_model(spec, params, net)?;
        annotate::check_traces(&traces, ids)?;
        classify::check_rules(rules)?;
        check_types(&traces, dtypes)?;
        let mut waiting = VecDeque::new();
        let mut together = Vec::new();
        let mut samples = 0_usize;
        for mut members in group::stations(&traces, ids) {
            members.retain(|&i| traces[i].npts > 0);
            // Their samples, or those that resampling makes of them.
            let n = members.iter().fold(0_usize, |sum, &i| {
                let more = (spec.sampling_rate / traces[i].sampling_rate).max(1.0);
                sum.saturating_add((traces[i].npts as f64 * more) as usize)
            });
            if n > longest {
                waiting.push_back((true, members));
                continue;
            }
            samples = samples.saturating_add(n);
            if samples > longest {
                waiting.push_back((false, std::mem::take(&mut together)));
                samples = n;
            }
            together.append(&mut members);
        }
        if !together.is_empty() {
            waiting.push_back((false, together));
        }
        Ok(Self {
            notes: Notes {
                became_highpass: stream::check_bandpass(&traces, spec)?,
                ..Notes::default()
            },
            instruments: Instruments::new(&traces, ids, recorded, spec.sampling_rate),
            traces,
            dtypes,
            ids,
            recorded,
            spec,
            params,
            rules,
            net,
            longest,
            waiting,
            stage: None,
            asked: Vec::new(),
            found: Vec::new(),
        })
    }

    /// The samples to give next; `None` at the end.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Result<Option<&[Read]>> {
        self.asked = loop {
            match &mut self.stage {
                None => {
                    let Some((long, traces)) = self.waiting.pop_front() else {
                        return Ok(None);
                    };
                    self.stage = Some(if long {
                        let of = |i: usize| Record::new(i, self.traces[i], self.dtypes[i]);
                        let traces = traces.into_iter().map(of).collect();
                        Stage::Records(channels(traces, self.ids)?)
                    } else {
                        Stage::Whole(traces)
                    });
                }
                Some(Stage::Whole(traces)) => {
                    break (traces.iter())
                        .map(|&trace| Read {
                            trace,
                            first: 0,
                            count: self.traces[trace].npts,
                        })
                        .collect();
                }
                Some(Stage::Records(channels)) => {
                    let most = at_once(channels, self.longest);
                    let reads: Vec<Read> = (channels.iter())
                        .filter_map(|c| c.asks(most))
                        .flat_map(|(held, new)| held.into_iter().chain(new))
                        .collect();
                    if !reads.is_empty() {
                        break reads;
                    }
                    self.stage = Some(Stage::Pieces(Box::new(Long::new(
                        records(std::mem::take(channels)),
                        self.ids,
                        self.spec,
                        self.params,
                        Some(&self.instruments),
                        self.longest,
                        &mut self.notes,
                    )?)));
                }
                Some(Stage::Pieces(long)) => {
                    if long.batch.is_empty() {
                        long.fill(self.spec, self.params.overlap, self.longest);
                    }
                    if !long.batch.is_empty() {
                        break long.reads();
                    }
                    self.stage = None;
                }
            }
        };
        Ok(Some(&self.asked))
    }

    /// Of the samples that [`Picker::next`] asked for, whether more of their
    /// traces may be needed for the next: what is made of a trace to read it is
    /// worth keeping until then.
    #[must_use]
    pub fn again(&self) -> Vec<bool> {
        let next: HashSet<usize> = match &self.stage {
            Some(Stage::Records(_)) => self.asked.iter().map(|r| r.trace).collect(),
            Some(Stage::Pieces(long)) => (long.waiting.iter())
                .flat_map(|p| long.of(p))
                .map(|r| r.trace)
                .collect(),
            _ => HashSet::new(),
        };
        self.asked.iter().map(|r| next.contains(&r.trace)).collect()
    }

    /// Takes the samples that [`Picker::next`] asked for, in its order.
    pub fn give(&mut self, samples: Vec<Cow<'_, [f64]>>) -> Result<()> {
        let asked = std::mem::take(&mut self.asked);
        if samples.len() != asked.len() {
            return Err(MlError::input(format!(
                "{} pieces of traces were asked for, not {}",
                asked.len(),
                samples.len()
            )));
        }
        if let Some((s, r)) = (samples.iter().zip(&asked)).find(|(s, r)| s.len() != r.count) {
            return Err(MlError::input(format!(
                "{} samples of trace {} were asked for, not {}",
                r.count,
                r.trace,
                s.len()
            )));
        }
        match &mut self.stage {
            Some(Stage::Whole(traces)) => {
                let traces = std::mem::take(traces);
                self.stage = None;
                self.whole(&traces, samples)
            }
            Some(Stage::Records(channels)) => {
                let most = at_once(channels, self.longest);
                let mut samples = samples.into_iter();
                for c in channels {
                    let Some((held, new)) = c.asks(most) else {
                        continue;
                    };
                    let mut next = |reads: &[Read]| join(samples.by_ref().take(reads.len()));
                    let (held, new) = (next(&held), next(&new));
                    c.compared(new.len(), held == new, self.ids)?;
                }
                Ok(())
            }
            Some(Stage::Pieces(long)) => long.annotate(
                samples,
                self.spec,
                self.params,
                self.rules,
                self.net,
                &mut self.found,
            ),
            None => Err(MlError::input("no samples were asked for")),
        }
    }

    /// What was found (by trace in [`Found::trace`] the position of its id),
    /// in no order, and the notes on the waveforms.
    #[must_use]
    pub fn finish(mut self) -> (Vec<Found>, Notes) {
        self.notes.both_horizontals.sort();
        self.notes.mismatching_records.sort();
        (self.found, self.notes)
    }

    fn whole(&mut self, traces: &[usize], samples: Vec<Cow<'_, [f64]>>) -> Result<()> {
        let input = (traces.iter().zip(samples))
            .map(|(&i, data)| Trace {
                id: self.traces[i].id,
                start: self.traces[i].start,
                sampling_rate: self.traces[i].sampling_rate,
                data,
                dtype: self.dtypes[i],
                calib: 1.0,
            })
            .collect();
        let recorded: Vec<_> = (traces.iter())
            .filter_map(|&i| self.recorded.get(i).copied())
            .collect();
        let out = annotate(input, self.ids, &recorded, self.spec, self.params, self.net)?;
        self.notes.add(out.notes);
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
}

/// How many samples each of the channels may compare at once.
fn at_once(channels: &[Channel], longest: usize) -> usize {
    let asking = channels.iter().filter(|c| c.shares.is_some()).count();
    (longest / 2 / asking.max(1)).max(1)
}

/// Samples one after the other.
fn join<'s>(mut reads: impl Iterator<Item = Cow<'s, [f64]>>) -> Cow<'s, [f64]> {
    let mut data = reads.next().unwrap_or_default();
    for s in reads {
        data.to_mut().extend_from_slice(&s);
    }
    data
}

impl Long {
    /// Annotates the batch with the samples of its [`Long::reads`].
    fn annotate(
        &mut self,
        samples: Vec<Cow<'_, [f64]>>,
        spec: &ModelSpec,
        params: &AnnotateParams,
        rules: &[Rule],
        net: &dyn Network,
        found: &mut Vec<Found>,
    ) -> Result<()> {
        let pieces = std::mem::take(&mut self.batch);
        let mut samples = samples.into_iter();
        let mut raw = |record: usize, range: Range<usize>| {
            let (r, _) = &self.records[record];
            let reads = r.reads(range).count();
            Trace {
                id: r.span.id,
                start: r.span.start,
                sampling_rate: r.span.sampling_rate,
                data: join(samples.by_ref().take(reads)),
                dtype: r.dtype,
                calib: 1.0,
            }
        };
        let load = std::mem::take(&mut self.load);
        let mut whole: Vec<Trace<'_>> = (load.iter())
            .map(|&r| raw(r, 0..self.records[r].0.span.npts))
            .collect();
        let mut blocks: Vec<(&Block, Trace<'_>)> = (pieces.iter().flat_map(|p| &p.blocks))
            .map(|b| (b, raw(b.record, b.raw.clone())))
            .collect();
        // (what they notice is known: [`Picker::new`], [`Long::new`])
        let zerophase = params.zerophase_resample;
        stream::preprocess(&mut whole, spec, zerophase, &mut Notes::default())?;
        let whole = whole.into_iter().map(|t| t.data.into_owned());
        self.kept.extend(load.into_iter().zip(whole));
        self.kept
            .retain(|r, _| blocks.iter().any(|(b, _)| b.record == *r));
        blocks.par_iter_mut().try_for_each(|(b, t)| {
            if let Some(kept) = self.kept.get(&b.record) {
                t.data = Cow::Borrowed(kept);
                return Ok(());
            }
            let t = std::slice::from_mut(t);
            stream::preprocess(t, spec, zerophase, &mut Notes::default())
        })?;
        let mut blocks = blocks.into_iter().map(|(_, t)| t);
        let arrays = pieces.iter().map(|p| {
            let filled = Stretch {
                id: 0,
                start: 0,
                samples: p.samples,
                parts: p.blocks.iter().map(|b| b.part).collect(),
                keep: 0..p.samples,
            };
            let traces: Vec<Trace<'_>> = blocks.by_ref().take(p.blocks.len()).collect();
            let data = annotate::fill(&filled, &traces, spec.channels());
            (data, p.offsets.clone())
        });
        let mut at = pieces.iter();
        let (triggers, stretches) = (&mut self.triggers, &self.stretches);
        annotate::run(arrays, spec, params, net, |stack| {
            let p = at.next().expect("a stack for each piece");
            let stretch = &stretches[p.stretch].0;
            if p.done.start == 0 {
                *triggers = vec![(None, Trigger::default()); rules.len()];
            }
            for (rule, (start, trigger)) in rules.iter().enumerate().zip(triggers.iter_mut()) {
                if rule.1.label >= net.classes() {
                    continue;
                }
                let (from, to) = (
                    p.done.start.max(stretch.keep.start),
                    p.done.end.min(stretch.keep.end),
                );
                let values = stack.class(rule.1.label);
                let mut values = &values[from.min(to) - p.start..to - p.start];
                if start.is_none() {
                    // SeisBench's annotations start with the first prediction.
                    let Some(b) = values.iter().position(|v| !v.is_nan()) else {
                        continue;
                    };
                    values = &values[b..];
                    let seconds = (from + b) as f64 / spec.sampling_rate;
                    *start = Some(time::add(stretch.start, seconds)?);
                }
                let source = Source {
                    trace: stretch.id,
                    start: start.expect("set above"),
                    sampling_rate: spec.sampling_rate,
                };
                trigger.push(values, rule, &source, found)?;
                if p.done.end == stretch.samples {
                    trigger.end(rule, &source, found)?;
                }
            }
            Ok(())
        })
    }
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
        let traces: Vec<_> = (given.iter())
            .map(|g| (span(g), g.4, g.3.as_slice()))
            .collect();
        run(&ids(), &traces, spec, params, &RULES, longest)
    }

    /// [`find`] of traces anywhere, with any rules.
    fn run(
        ids: &[TraceId],
        traces: &[(Span, i32, &[f64])],
        spec: &ModelSpec,
        params: &AnnotateParams,
        rules: &[Rule],
        longest: usize,
    ) -> Result<(Vec<Found>, Notes, Vec<usize>)> {
        let spans = traces.iter().map(|t| t.0).collect();
        let dtypes: Vec<i32> = traces.iter().map(|t| t.1).collect();
        let mut picker = Picker::new(
            spans,
            &dtypes,
            ids,
            &[],
            spec,
            params,
            rules,
            &Fake,
            longest,
        )?;
        let mut sizes = Vec::new();
        while let Some(reads) = picker.next()? {
            sizes.push(reads.iter().map(|r| r.count).sum());
            let samples = (reads.iter())
                .map(|r| Cow::Borrowed(&traces[r.trace].2[r.first..r.first + r.count]))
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
            assert!(notes.mismatching_records.is_empty());
            assert!(read.iter().all(|&n| n <= 900), "{read:?}");
        }
        assert!(sizes.len() > 6);
        // One that says otherwise: both are dropped, and neither is read.
        let mut other = vec![cut(0, 1500), cut(1400, 3000), cut(3900, 6000)];
        other[1].3[50] += 1.0;
        let (got, notes, read) = find(&other, &spec, &params, 900).unwrap();
        assert!(!notes.mismatching_records.is_empty());
        let (want, whole, _) = find(&other, &spec, &params, LONG).unwrap();
        assert_eq!((got, notes), (want, whole));
        assert!(read.iter().sum::<usize>() < 3000, "{read:?}");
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

    /// What [`run`] gives in pieces, which is what the whole gives.
    #[track_caller]
    fn same(
        traces: &[(Span, i32, &[f64])],
        (spec, params, rules): (&ModelSpec, &AnnotateParams, &[Rule]),
        longest: usize,
    ) -> Result<(Vec<Found>, Notes, Vec<usize>)> {
        let ids = ids();
        let want = run(&ids, traces, spec, params, rules, LONG);
        let got = run(&ids, traces, spec, params, rules, longest);
        match (&want, &got) {
            (Ok(want), Ok(got)) => assert_eq!((&got.0, &got.1), (&want.0, &want.1)),
            (Err(want), Err(got)) => assert_eq!(got.to_string(), want.to_string()),
            _ => panic!("{want:?}\n{got:?}"),
        }
        got
    }

    /// `n` samples at `rate`, `ns` after the first of all.
    fn at(id: usize, ns: i64, rate: f64, n: usize) -> Span {
        Span {
            id,
            start: START + ns,
            sampling_rate: rate,
            npts: n,
            t_offset: 0.0,
        }
    }

    #[test]
    fn shared_samples_align_as_in_the_whole() {
        let x = noise(21, 16_000);
        let (spec, params) = (spec(None), params(false, 10));
        for early in [0, 99_000, 100_000, 100_100, 2_000_000] {
            let start = 79_920_000_000 - early;
            let traces = [
                (at(0, 0, RATE, 8000), 12, &x[..8000]),
                (at(0, start, RATE, 8008), 12, &x[7992..]),
            ];
            let (found, notes, _) = same(&traces, (&spec, &params, &RULES), 900).unwrap();
            let odds = !notes.mismatching_records.is_empty();
            assert_eq!(
                (found.is_empty(), odds),
                (early >= 100_000, early >= 100_000),
                "{early}"
            );
        }
    }

    #[test]
    fn records_that_touch_at_the_rate_of_the_model_are_one() {
        // One sample at 200 Hz is missing between them.
        let x = noise(22, 16_002);
        let traces = [
            (at(0, 0, 200.0, 8001), 12, &x[..8001]),
            (at(0, 40_010_000_000, 200.0, 8000), 12, &x[8002..]),
        ];
        let (spec, params) = (spec(None), params(false, 10));
        let of = (&spec, &params, RULES.as_slice());
        let ids = ids();
        let (want, notes, _) = run(&ids, &traces, of.0, of.1, of.2, LONG).unwrap();
        let (got, n, sizes) = run(&ids, &traces, of.0, of.1, of.2, 2000).unwrap();
        assert_eq!((n, got.len()), (notes, want.len()));
        assert!(want.len() > 20 && compare(&want, &got).0 == 0);
        assert!(compare(&want, &got).1 < 1e-6);
        assert!(sizes.iter().all(|&n| n <= 2200), "{sizes:?}");
    }

    #[test]
    fn a_trigger_that_never_ends() {
        let x = noise(23, 9000);
        let rules = [(0, 0.0), (1, 0.45)].map(|(label, threshold)| Rule {
            label,
            threshold,
            kind: classify::Kind::Pick,
        });
        let (spec, params) = (spec(None), params(false, 10));
        let traces = [(at(0, 0, RATE, 9000), 12, x.as_slice())];
        let (found, ..) = same(&traces, (&spec, &params, &rules), 500).unwrap();
        assert_eq!(found.len(), 1);
        // (but for the blinding)
        assert_eq!(found[0].end - found[0].start, 89_930_000_000);
    }

    #[test]
    fn a_plan_of_no_size() {
        // Two thousand million windows, none of them written down.
        let spans = vec![at(0, 0, RATE, 2_000_000_000)];
        let (ids, spec, params) = (ids(), spec(None), params(false, WINDOW - 1));
        let mut picker =
            Picker::new(spans, &[12], &ids, &[], &spec, &params, &RULES, &Fake, 1000).unwrap();
        for k in 0..3 {
            let reads = picker.next().unwrap().unwrap().to_vec();
            assert_eq!(reads, picker.next().unwrap().unwrap());
            let [Read { first, count, .. }] = reads[..] else {
                panic!("one read")
            };
            assert!(count <= 500 && first >= k * 400, "{first} {count}");
            picker.give(vec![vec![0.0; count].into()]).unwrap();
        }
        assert!(picker.give(vec![Cow::Owned(vec![0.0])]).is_err());
        let n = picker.next().unwrap().unwrap()[0].count;
        let e = picker.give(vec![vec![0.0; n + 1].into()]).unwrap_err();
        assert!(e.to_string().contains("samples of trace 0"), "{e}");
    }

    #[test]
    fn what_is_not_annotated_is_checked_too() {
        let x = noise(24, 250_000);
        let z = (at(0, 0, RATE, 8000), 5, &x[..8000]);
        let (plain, band) = (spec(None), spec(Some(BAND)));
        let check = |other: (Span, i32, &[f64]), spec: &ModelSpec, strict: bool| {
            same(&[z, other], (spec, &params(strict, 10), &RULES), 3000)
        };
        // Equal samples of another type within the first, or after it.
        let error = |r: Result<_>| r.map(|_: (Vec<Found>, Notes, Vec<usize>)| ()).unwrap_err();
        let inside = (at(0, NS, RATE, 400), 11, &x[100..500]);
        let after = (at(0, 80 * NS, RATE, 400), 11, &x[..400]);
        for (other, strict) in [(inside, false), (after, true)] {
            let e = error(check(other, &plain, strict)).to_string();
            assert!(e.contains("data type"), "{e}");
        }
        // Too slow for the filter, or nearly, in a record shorter than a window.
        let e = error(check((at(1, 200 * NS, 1.0, 30), 5, &x[..30]), &band, false));
        assert!(e.to_string().starts_with("trace 1: "), "{e}");
        let slow = (at(1, 200 * NS, 40.0, 12), 5, &x[..12]);
        let got = run(&ids(), &[z, slow], &band, &params(false, 10), &RULES, 3000).unwrap();
        assert!(got.1.became_highpass);
        let one = check((at(1, 0, 125.0, 1), 5, &x[..1]), &plain, false).unwrap();
        assert!(one.1.one_sample);
        // Too long once it is resampled.
        let long = [(at(0, 0, 0.01, 250_000), 5, x.as_slice())];
        let e = error(same(&long, (&plain, &params(true, 10), &RULES), 3000));
        assert!(e.to_string().contains("as many"), "{e}");
    }

    #[test]
    fn every_channel_counts_for_a_read() {
        let x = noise(25, 4000);
        let ids: Vec<TraceId> = ["BH", "EH", "HH", "SH"]
            .iter()
            .flat_map(|band| ["Z", "N", "E"].map(|c| format!("{band}{c}")))
            .map(|channel| TraceId {
                channel,
                ..ids()[0].clone()
            })
            .collect();
        let traces: Vec<_> = (0..12).map(|k| (at(k, 0, RATE, 4000), 12, &*x)).collect();
        let (spec, params) = (spec(None), params(false, 10));
        let (want, ..) = run(&ids, &traces, &spec, &params, &RULES, LONG).unwrap();
        let (got, _, sizes) = run(&ids, &traces, &spec, &params, &RULES, 3000).unwrap();
        assert!(!want.is_empty());
        assert_eq!(got, want);
        assert!(sizes.iter().all(|&n| n <= 3000), "{sizes:?}");
    }

    /// Three instruments of one station.
    fn instruments() -> Vec<TraceId> {
        ["HHZ", "HHN", "HNZ", "HNN", "EHZ"]
            .map(|channel| TraceId {
                channel: channel.into(),
                ..ids()[0].clone()
            })
            .to_vec()
    }

    /// Of an annotation: the instrument, when it starts (samples), its values.
    type Annotated = (String, i64, Vec<f32>);

    /// The annotations of class 0 in order of time.
    fn annotated(
        traces: &[(Span, i32, &[f64])],
        recorded: &[(i64, i64)],
        params: &AnnotateParams,
    ) -> Vec<Annotated> {
        let (ids, spec) = (instruments(), spec(None));
        let given = (traces.iter())
            .map(|(s, dtype, data)| Trace {
                id: s.id,
                start: s.start,
                sampling_rate: s.sampling_rate,
                data: Cow::Borrowed(data),
                dtype: *dtype,
                calib: 1.0,
            })
            .collect();
        let out = annotate(given, &ids, recorded, &spec, params, &Fake).unwrap();
        let mut out: Vec<Annotated> = (out.annotations.into_iter())
            .filter(|a| a.label == 0)
            .map(|a| {
                let code = ids[a.id].channel[..2].to_string();
                (code, (a.start - START + 5_000_000) / 10_000_000, a.data)
            })
            .collect();
        out.sort_by_key(|a| a.1);
        out
    }

    /// Checks who of `traces` is annotated from which sample to which, each as
    /// if it were alone, and that pieces give the picks of the whole.
    #[track_caller]
    fn takes_turns(traces: &[(Span, i32, &[f64])], want: &[(&str, i64, i64)]) {
        let ids = instruments();
        let params = params(false, 10);
        let both = annotated(traces, &[], &params);
        let turns: Vec<_> = (both.iter())
            .map(|(code, start, x)| (code.as_str(), *start, start + x.len() as i64))
            .collect();
        assert_eq!(turns, want);
        for band in ["HH", "HN"] {
            let own: Vec<_> = (traces.iter().copied())
                .filter(|t| ids[t.0.id].channel.starts_with(band))
                .collect();
            let alone = annotated(&own, &[], &params);
            for (_, start, x) in both.iter().filter(|a| a.0 == band) {
                assert!((alone.iter()).any(|(_, first, all)| {
                    let k = start - first;
                    k >= 0 && all.get(k as usize..k as usize + x.len()) == Some(x)
                }));
            }
        }
        let spec = spec(None);
        let find = |longest| run(&ids, traces, &spec, &params, &RULES, longest).unwrap();
        let (whole, notes, _) = find(LONG);
        assert!(whole.len() > 20, "{}", whole.len());
        for longest in [1, 700, 3000] {
            let (got, n, _) = find(longest);
            assert_eq!((got, n), (whole.clone(), notes.clone()), "{longest}");
        }
    }

    /// The samples of `x` from `first` to `end`, where they are.
    fn on(x: &[f64], id: usize, first: usize, end: usize) -> (Span, i32, &[f64]) {
        let start = first as i64 * NS / 100;
        (at(id, start, RATE, end - first), 12, &x[first..end])
    }

    #[test]
    fn instruments_take_turns() {
        let x = noise(31, 6000);
        let beside = |hh: &[(usize, usize, usize)]| {
            let mut all = vec![on(&x, 2, 0, 6000), on(&x, 3, 0, 6000)];
            all.extend(hh.iter().map(|&(id, first, end)| on(&x, id, first, end)));
            all
        };
        // Gaps of 0.6 s and 0.3 s, and what windows leave out at their ends:
        // nobody takes over for less than half a second.
        let gaps = [(500, 2000), (2060, 3000), (3030, 4000)];
        let hh: Vec<_> = (gaps.iter())
            .flat_map(|&(a, b)| [(0, a, b), (1, a, b)])
            .collect();
        takes_turns(
            &beside(&hh),
            &[
                ("HN", 3, 503),
                ("HH", 503, 1997),
                ("HN", 1997, 2063),
                ("HH", 2063, 2997),
                ("HH", 3033, 3997),
                ("HN", 3997, 5997),
            ],
        );
        // One component is missing for a while: the other has both.
        takes_turns(
            &beside(&[(0, 0, 2000), (0, 2100, 6000), (1, 0, 6000)]),
            &[("HH", 3, 2000), ("HN", 2000, 2100), ("HH", 2100, 5997)],
        );
        // Shorter than a window, and nearly as long as the other.
        takes_turns(&beside(&[(0, 500, 539), (1, 500, 539)]), &[("HN", 3, 5997)]);
        takes_turns(&beside(&[(0, 2, 5990), (1, 0, 5995)]), &[("HH", 3, 5992)]);
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(400))]
        #[test]
        fn any_instruments_take_turns(
            parts in proptest::collection::vec(
                (0_usize..5, 0_usize..3000, 1_usize..1500, 0_u8..8), 1..10),
            strict in proptest::bool::ANY,
            blinding in (0_usize..8, 0_usize..8),
        ) {
            let (x, y) = (noise(41, 9000), noise(42, 9000));
            // Now and then a record that says something else, or is at half
            // the rate, but not in a channel with others.
            let traces: Vec<_> = (parts.iter())
                .map(|&(id, first, n, kind)| {
                    let (mut span, dtype, data) = on(
                        if kind == 0 { &y } else { &x }, id, first, first + n);
                    if kind == 1 && parts.iter().filter(|p| p.0 == id).count() == 1 {
                        span.sampling_rate = 50.0;
                    }
                    (span, dtype, data)
                })
                .collect();
            let (ids, spec, params) = (instruments(), spec(None), params(strict, 10));
            let params = AnnotateParams { blinding, ..params };
            let of = |band: &str| -> Vec<Annotated> {
                let own: Vec<_> = (traces.iter().copied())
                    .filter(|t| ids[t.0.id].channel.starts_with(band))
                    .collect();
                annotated(&own, &[], &params)
            };
            let alone = ["HH", "HN", "EH"].map(|band| (band, of(band)));
            let both = annotated(&traces, &[], &params);
            // Each value is one of the instrument alone (or none, where windows
            // leave out more than they overlap).
            let mut times = vec![0_usize; 20_000];
            for (code, start, x) in &both {
                let (_, own) = (alone.iter()).find(|a| a.0 == code).expect("one of them");
                let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                let as_alone = own.iter().any(|(_, first, all)| {
                    let k = (start - first) as usize;
                    start >= first && all.get(k..k + x.len()).map(bits) == Some(bits(x))
                });
                proptest::prop_assert!(as_alone);
                times[*start as usize..*start as usize + x.len()]
                    .iter_mut()
                    .for_each(|n| *n += 1);
            }
            let turns = || both.iter().map(|(c, a, x)| (c, *a, a + x.len() as i64));
            proptest::prop_assert!(
                times.iter().all(|&n| n <= 1),
                "{:?}",
                turns().collect::<Vec<_>>()
            );
            // What any annotates alone is annotated, but for where it would
            // take over for less than half a second.
            for (_, start, x) in alone.iter().flat_map(|a| &a.1) {
                let own = &times[*start as usize..*start as usize + x.len()];
                let longest = own.split(|&n| n > 0).map(<[usize]>::len).max();
                proptest::prop_assert!(longest <= Some(50), "{longest:?}");
            }
            // And pieces give what the whole gives.
            let find = |longest| {
                run(&ids, &traces, &spec, &params, &RULES, longest).map(|(f, n, _)| (f, n))
            };
            let plain = traces.iter().all(|t| t.0.sampling_rate == RATE);
            if plain {
                proptest::prop_assert_eq!(find(700).unwrap(), find(LONG).unwrap());
            }
        }
    }

    #[test]
    fn who_disagrees_leaves_it_to_the_other() {
        let (x, y) = (noise(32, 6000), noise(33, 6000));
        let traces = [
            on(&x, 2, 0, 6000),
            on(&x, 0, 0, 2000),
            on(&y, 0, 1900, 3900),
            on(&x, 0, 3950, 6000),
        ];
        takes_turns(&traces, &[("HN", 3, 3953), ("HH", 3953, 5997)]);
        // Only the samples tell, so all are read.
        let (ids, spec, params) = (instruments(), spec(None), params(false, 10));
        let spans = traces.map(|t| t.0);
        let got = shares(&spans, &[12; 4], &ids, &[], &spec, &params).unwrap();
        for (k, s) in got.into_iter().enumerate() {
            let (alone, chosen) = if k == 0 {
                (59.94, 0.56)
            } else {
                (59.38, 59.38)
            };
            assert!(s.read && (s.alone - alone).abs() < 1e-9, "{s:?}");
            assert!((s.chosen - chosen).abs() < 1e-9, "{s:?}");
        }
    }

    #[test]
    fn what_goes_on_is_told() {
        // Five files that follow each other, read in pieces of one and a half,
        // and an instrument that is needed in a gap of them only.
        let x = noise(35, 5000);
        let mut traces: Vec<_> = (0..5)
            .map(|k| on(&x, 0, 1000 * k, 1000 * (k + 1)))
            .collect();
        traces.remove(3);
        traces.extend((0..5).map(|k| on(&x, 2, 1000 * k, 1000 * (k + 1))));
        let spans = traces.iter().map(|t| t.0).collect();
        let (ids, spec, params) = (instruments(), spec(None), params(false, 10));
        let mut picker = Picker::new(
            spans,
            &[12; 9],
            &ids,
            &[],
            &spec,
            &params,
            &RULES,
            &Fake,
            1500,
        )
        .unwrap();
        let mut seen: Vec<(Vec<usize>, Vec<bool>)> = Vec::new();
        while let Some(reads) = picker.next().unwrap() {
            let reads = reads.to_vec();
            seen.push((reads.iter().map(|r| r.trace).collect(), picker.again()));
            let samples = (reads.iter())
                .map(|r| Cow::Borrowed(&traces[r.trace].2[r.first..r.first + r.count]))
                .collect();
            picker.give(samples).unwrap();
        }
        for (k, (of, again)) in seen.iter().enumerate() {
            let next = seen.get(k + 1).map_or(&[][..], |s| &s.0);
            let want: Vec<bool> = of.iter().map(|t| next.contains(t)).collect();
            assert_eq!(again, &want, "{seen:?}");
        }
        assert!(seen.len() > 3 && seen.iter().any(|s| s.1.contains(&true)));
        // (of HN the file in the gap, and the ends of those beside it)
        let hn = seen.iter().flat_map(|s| &s.0).filter(|&&t| t > 3).max();
        assert_eq!(hn, Some(&8));
    }

    #[test]
    fn who_is_not_needed_is_not_read() {
        let (ids, spec, params) = (instruments(), spec(None), params(false, 10));
        let shares = |spans: &[Span], dtypes: &[i32]| {
            shares(spans, dtypes, &ids, &[], &spec, &params).map(|all| {
                let read = |s: &Share| s.read;
                all.iter().map(read).collect::<Vec<_>>()
            })
        };
        let hh = at(0, 0, RATE, 6000);
        let hn = |s, n| at(2, s * NS, RATE, n);
        assert_eq!(shares(&[hh, hn(5, 5000)], &[12; 2]).unwrap(), [true, false]);
        assert_eq!(shares(&[hh, hn(5, 6000)], &[12; 2]).unwrap(), [true, true]);
        // Too short for a window: that is noted.
        assert_eq!(shares(&[hh, hn(5, 10)], &[12; 2]).unwrap(), [true, true]);
        // Records that cannot be one matter only where they would be read.
        let unlike = |s| [hh, hn(s, 2000), hn(s + 20, 2000)];
        assert_eq!(
            shares(&unlike(5), &[12, 12, 5]).unwrap(),
            [true, false, false]
        );
        assert!(shares(&unlike(30), &[12, 12, 5]).is_err());
        // Alone at its station.
        assert_eq!(shares(&unlike(30)[1..], &[12, 5]).unwrap(), [true, true]);
    }

    #[test]
    fn instruments_are_compared_by_when_they_were() {
        // The clock of HH counts a second in 100 more than there were.
        let x = noise(34, 20_000);
        let (n, late) = (10_100, 50 * NS);
        let traces = [
            (at(2, 0, RATE, 20_000), 12, &x[..]),
            (at(0, late, RATE, n), 12, &x[..n]),
        ];
        let when = [(0, 200), (50, 150)].map(|(a, b)| (START + a * NS, START + b * NS));
        let turns = |recorded: &[(i64, i64)]| -> Vec<(i64, i64)> {
            (annotated(&traces, recorded, &params(false, 10)).iter())
                .map(|(_, start, x)| (*start, start + x.len() as i64))
                .collect()
        };
        assert_eq!(turns(&[]), [(3, 5003), (5003, 15_097), (15_097, 19_997)]);
        assert_eq!(turns(&when), [(3, 5003), (5003, 15_097), (14_998, 19_997)]);
    }

    #[test]
    fn components_of_records_at_odds_do_not_count() {
        let mut ids = ids();
        ids[0].channel = "HH1".into();
        let x = noise(26, 5000);
        let traces = [
            (at(0, 0, RATE, 4000), 12, &x[..4000]),
            (at(0, NS, RATE, 4000), 12, &x[..4000]),
            (at(1, 0, RATE, 4000), 12, &x[1000..]),
        ];
        let (spec, params) = (spec(None), params(false, 10));
        for longest in [900, LONG] {
            let (.., notes, _) = run(&ids, &traces, &spec, &params, &RULES, longest).unwrap();
            assert!(!notes.mismatching_records.is_empty() && notes.both_horizontals.is_empty());
            let (.., notes, _) = run(&ids, &traces[1..], &spec, &params, &RULES, longest).unwrap();
            assert_eq!(notes.both_horizontals, ["XX.A..HH"]);
        }
    }

    #[test]
    fn up_to_the_last_time() {
        let x = noise(27, 8000);
        let last = i64::MAX - 79_993_000_000 - START;
        let traces = [0, 1].map(|id| (at(id, last, RATE, 8000), 12, x.as_slice()));
        let (spec, params) = (spec(None), params(false, 10));
        let found = same(&traces, (&spec, &params, &RULES), 900).unwrap().0;
        assert!(found.len() > 10);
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
        // (rate, samples, filter, tolerance, picks that differ): what the
        // filters leave beyond the margins is rounding. Fourier resampling to
        // a lower rate cuts the spectrum off, and that reaches further. (The
        // whole of an odd number at 50 Hz has ObsPy's window half a step off,
        // and at 40.96 and 99.98 Hz it loses amplitude but for whole numbers.)
        for (rate, n, filter, tolerance, differ) in [
            (100.0, 60_001, Some(BAND), 1e-4, 0),
            (200.0, 60_001, None, 1e-6, 0),
            (500.0, 60_001, Some(BAND), 1e-4, 0),
            (125.0, 60_001, None, 2e-3, 3),
            (40.0, 60_001, None, 1e-4, 0),
            (50.0, 60_000, None, 1e-4, 0),
            (40.96, 256 * 234, None, 1e-4, 0),
            (99.98, 4999 * 12, None, 1e-4, 0),
        ] {
            let given = [(0, 0, rate, noise(9, n), 12)];
            let (spec, params) = (spec(filter), params(false, 10));
            let (want, notes, _) = find(&given, &spec, &params, LONG).unwrap();
            let (got, n, sizes) = find(&given, &spec, &params, 6_000).unwrap();
            assert!(want.len() > 50, "{}", want.len());
            assert!(sizes.len() > 10);
            assert_eq!(n, notes);
            // Fourier resampling joins the ends of a record, or of a piece.
            let ends = if py_mod(rate, RATE) == 0.0 { 0 } else { NS };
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
    fn the_last_piece_alone_depends_on_the_length() {
        // 99.98 Hz, of which a whole number of samples is 50 s.
        let (spec, params) = (spec(None), params(false, 10));
        let found = |n| {
            let given = [(0, 0, 99.98, noise(9, n), 12)];
            let mut found = find(&given, &spec, &params, 6_000).unwrap().0;
            found.retain(|f| f.end < START + 400 * NS);
            found
        };
        let want = found(60_000);
        assert!(want.len() > 50, "{}", want.len());
        assert_eq!(found(60_001), want);
    }

    #[test]
    fn rates_without_a_ratio() {
        // A record of a rate without one is read whole, once, and resampled whole.
        let given = [
            (0, 0, 100.000_001_3, noise(1, 3000), 12),
            (1, 0, RATE, noise(2, 3000), 12),
        ];
        let (spec, params) = (spec(None), params(false, 10));
        let (got, _, sizes) = find(&given, &spec, &params, 500).unwrap();
        assert!(sizes[0] >= 3000 && sizes[1..].iter().all(|&n| n <= 500));
        assert!(sizes.iter().sum::<usize>() < 8000, "{sizes:?}");
        assert_eq!(got, find(&given, &spec, &params, LONG).unwrap().0);
        assert!(got.len() > 5);
    }

    #[test]
    fn where_a_model_can_annotate() {
        let found = |traces: &[(usize, i64, f64, usize)], strict: bool| {
            let traces: Vec<Record> = (traces.iter())
                .filter(|t| t.3 > 0)
                .map(|&(id, ms, sampling_rate, npts)| Span {
                    id,
                    start: START + ms * 1_000_000,
                    sampling_rate,
                    npts,
                    t_offset: 0.0,
                })
                .enumerate()
                .map(|(i, span)| Record::new(i, span, 12))
                .collect();
            let of = |s: Stretch| ((s.start - START) / 1_000_000, s.samples);
            let (spec, params) = (spec(None), params(strict, 10));
            let out = stretches(traces, &ids(), &spec, &params).unwrap().0;
            out.into_iter().map(of).collect::<Vec<_>>()
        };
        // A window has 40 samples at the model's rate, not at its own.
        assert_eq!(
            found(&[(0, 0, RATE, 39), (2, 0, RATE, 40)], false),
            [(0, 40)]
        );
        assert_eq!(found(&[(0, 0, 40.0, 16)], false), [(0, 40)]);
        assert_eq!(found(&[(0, 0, 125.0, 49)], false), []);
        assert_eq!(found(&[(0, 0, 200.0, 79)], false), [(0, 40)]);
        // Traces that follow each other or share samples are one, not others.
        assert_eq!(
            found(&[(0, 0, RATE, 30), (0, 300, RATE, 30)], false),
            [(0, 60)]
        );
        assert_eq!(found(&[(0, 0, RATE, 30), (0, 303, RATE, 30)], false), []);
        assert_eq!(
            found(&[(0, 0, RATE, 30), (0, 200, RATE, 30)], false),
            [(0, 50)]
        );
        // Any channel of an instrument will do, or it takes all.
        let channels = [(0, 0, RATE, 100), (1, 200, RATE, 50), (3, 0, RATE, 100)];
        assert_eq!(found(&channels, false), [(0, 100)]);
        assert_eq!(found(&channels, true), [(200, 50)]);
        assert_eq!(found(&[(0, 0, RATE, 0)], false), []);
        let (spec, params) = (spec(None), params(false, 10));
        let one = Span {
            npts: 1,
            ..span(&(0, 0, RATE, Vec::new(), 12))
        };
        assert!(shares(&[one], &[], &ids(), &[], &spec, &params).is_err());
        let spec = ModelSpec {
            in_samples: 0,
            ..spec
        };
        assert!(shares(&[one], &[12], &ids(), &[], &spec, &params).is_err());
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
            early in proptest::collection::vec(0_usize..12, 9),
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
            let mut traces: Vec<_> = (given.iter())
                .map(|g| (span(g), g.4, g.3.as_slice()))
                .collect();
            // Most on the grid, others beside it, or next to it: that only at one
            // rate, the first of which says what is aligned (PORTING.md, 10).
            let one_rate = traces.iter().all(|t| t.0.sampling_rate == RATE);
            let shifts = [6_000_000, 99_000, 100_100];
            let shifts = &shifts[..if one_rate { 3 } else { 1 }];
            for (t, &k) in traces.iter_mut().zip(&early) {
                t.0.start -= shifts.get(k).unwrap_or(&0);
            }
            let (spec, params, ids) = (spec(None), params(strict, overlap), ids());
            let want = run(&ids, &traces, &spec, &params, &RULES, LONG);
            let got = run(&ids, &traces, &spec, &params, &RULES, longest);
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
