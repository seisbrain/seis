//! One instrument of a station at each time.
//!
//! Each instrument is annotated as if it were alone. Of the predictions of
//! several at one network, station and location, those are kept at each time
//! that come from the most components there, then from the instrument sampled
//! fastest (from the model's rate on all are alike), then from a high-gain one
//! (``H``), then from the first by code. [`one_at_a_time`] cuts the stretches
//! of the others to the windows that what is kept of them needs.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

use seis_waveform::time;

use crate::annotate::Windows;
use crate::error::Result;
use crate::group::{self, Part, Span, Stretch};
use crate::spec::{AnnotateParams, ModelSpec};
use crate::stream::TraceId;

/// An instrument takes over for at least so long (ns). The records of the
/// instruments of one recorder begin and end up to a sample of the slowest
/// apart, and that is no reason to read another.
const SHORTEST: i64 = 500_000_000;

/// What a recorder's clock counted (ns) at some times, and by how much it was
/// ahead: straight lines between.
type Clock = Vec<(i64, i64)>;

/// How far a clock is ahead at the time `t` that it counted, or that it was.
fn ahead(clock: &Clock, t: i64, counted: bool) -> i64 {
    let at = |k: &(i64, i64)| i128::from(k.0) - i128::from(if counted { 0 } else { k.1 });
    let t = i128::from(t);
    let next = clock.partition_point(|k| at(k) <= t);
    match (next.checked_sub(1).map(|k| &clock[k]), clock.get(next)) {
        (Some(a), Some(b)) => {
            let part = (t - at(a)) as f64 / (at(b) - at(a)) as f64;
            a.1 + ((b.1 - a.1) as f64 * part.clamp(0.0, 1.0)).round() as i64
        }
        (Some(k), None) | (None, Some(k)) => k.1,
        (None, None) => 0,
    }
}

/// What the choice needs to know of the instruments, from all of their traces.
#[derive(Debug, Default)]
pub(crate) struct Instruments {
    /// Of each id: its instrument, by which comes first where they have as
    /// many components.
    of: HashMap<usize, usize>,
    clocks: Vec<Clock>,
}

impl Instruments {
    /// Of `traces` for a model at `rate`. `recorded` is when each began, and
    /// when the sample after its last one would be (ns), where their recorders'
    /// clocks counted other times; empty where they did not.
    pub(crate) fn new(
        traces: &[Span],
        ids: &[TraceId],
        recorded: &[(i64, i64)],
        rate: f64,
    ) -> Self {
        let mut all: Vec<_> = group::instruments(traces, ids)
            .into_iter()
            .map(|of| {
                let mut rates: Vec<f64> = of.iter().map(|&i| traces[i].sampling_rate).collect();
                rates.sort_unstable_by(f64::total_cmp);
                let id = &ids[traces[of[0]].id];
                let faster = Reverse(rates[rates.len() / 2].min(rate).to_bits());
                let high_gain = Reverse(id.channel.chars().nth(1) == Some('H'));
                (faster, high_gain, id.instrument(), of)
            })
            .collect();
        all.sort_unstable();
        let mut out = Self::default();
        for (k, (.., traces_of)) in all.into_iter().enumerate() {
            let mut clock = Clock::new();
            for i in traces_of {
                let t = &traces[i];
                out.of.insert(t.id, k);
                let Some(&(first, last)) = recorded.get(i) else {
                    continue;
                };
                let counted = (t.npts as f64 / t.sampling_rate * 1e9).round() as i64;
                for (counted, was) in [(t.start, first), (t.start.saturating_add(counted), last)] {
                    clock.push((counted, counted.saturating_sub(was)));
                }
            }
            clock.sort_unstable();
            out.clocks.push(clock);
        }
        out
    }

    /// The number of the instrument of `id`.
    pub(crate) fn number(&self, id: usize) -> usize {
        self.of[&id]
    }
}

/// The time of `traces` (positions in `spans`) of one instrument as if they were
/// one stretch, where why they are none matters only if nobody else is there.
pub(crate) fn over(traces: &[usize], spans: &[Span], ids: &[TraceId], rate: f64) -> Stretch {
    let start = traces.iter().map(|&i| spans[i].start).min().unwrap_or(0);
    let parts: Vec<Part> = (traces.iter())
        .map(|&i| {
            let t = &spans[i];
            Part {
                trace: i,
                first: 0,
                row: (ids[t.id].channel.chars().last()).map_or(0, |c| c as usize),
                at: (time::seconds(t.start, start) * rate) as usize,
                count: (t.npts as f64 / t.sampling_rate * rate) as usize,
            }
        })
        .collect();
    let samples = parts.iter().map(|p| p.at + p.count).max().unwrap_or(0);
    Stretch {
        id: spans[traces[0]].id,
        start,
        samples,
        parts,
        keep: 0..samples,
    }
}

/// The samples of a stretch of which something is predicted.
fn predicted(s: &Stretch, params: &AnnotateParams) -> Range<usize> {
    let (before, after) = params.blinding;
    before..s.samples.saturating_sub(after).max(before)
}

/// For how long (s) something is predicted of `stretches`.
pub(crate) fn seconds<'s>(
    stretches: impl Iterator<Item = &'s Stretch>,
    spec: &ModelSpec,
    params: &AnnotateParams,
) -> f64 {
    let of = |s: &Stretch| {
        let all = predicted(s, params);
        s.keep
            .end
            .min(all.end)
            .saturating_sub(s.keep.start.max(all.start))
    };
    stretches.map(of).sum::<usize>() as f64 / spec.sampling_rate
}

/// The parts of `within` with samples, by how many components have some, and
/// at last by whether any has (0).
fn components(s: &Stretch, within: &Range<usize>) -> Vec<(Range<usize>, usize)> {
    let ends = |p: &Part| [(p.at, true, p.row), (p.at + p.count, false, p.row)];
    let mut changes: Vec<(usize, bool, usize)> = (s.parts.iter())
        .filter(|p| p.count > 0)
        .flat_map(ends)
        .collect();
    changes.sort_unstable();
    let mut on: HashMap<usize, usize> = HashMap::new();
    let (mut out, mut at) = (Vec::new(), within.start);
    for (sample, begins, row) in changes {
        let sample = sample.clamp(within.start, within.end);
        if sample > at && !on.is_empty() {
            out.push((at..sample, on.len()));
        }
        at = at.max(sample);
        let records = on.entry(row).or_default();
        if begins {
            *records += 1;
        } else {
            *records -= 1;
        }
        on.retain(|_, records| *records > 0);
    }
    let mut any: Vec<(Range<usize>, usize)> = Vec::new();
    for (range, _) in &out {
        match any.last_mut() {
            Some((last, _)) if last.end == range.start => last.end = range.end,
            _ => any.push((range.clone(), 0)),
        }
    }
    out.append(&mut any);
    out
}

/// A time (ns) for which a stretch predicts something.
struct Claim {
    /// The most components come first ([`components`]), then the first
    /// instrument.
    rank: (Reverse<usize>, usize),
    from: i64,
    to: i64,
    stretch: usize,
}

/// Which stretch is kept from when to when, in order: each claim, from the
/// first by rank, gets what is left of its time, but not less than half a
/// second unless its stretch goes on there.
fn choose(mut claims: Vec<Claim>) -> Vec<(i64, i64, usize)> {
    claims.sort_unstable_by_key(|c| (c.rank, c.from, c.stretch));
    // By when it begins: when it ends, and the stretch.
    let mut kept: BTreeMap<i64, (i64, usize)> = BTreeMap::new();
    for c in claims {
        let mut left = Vec::new();
        let mut at = c.from;
        let before = kept.range(..at).next_back().map_or(at, |(&from, _)| from);
        for (&from, &(to, _)) in kept.range(before..c.to) {
            if at < from {
                left.push((at, from));
            }
            at = at.max(to);
        }
        if at < c.to {
            left.push((at, c.to));
        }
        for (from, to) in left {
            let own = |of: &(i64, usize)| of.1 == c.stretch;
            let before = (kept.range(..from).next_back())
                .filter(|(_, of)| own(of) && of.0 == from)
                .map(|(&first, _)| first);
            let after = kept.get(&to).copied().filter(own);
            if before.is_none() && after.is_none() && to.saturating_sub(from) < SHORTEST {
                continue;
            }
            if after.is_some() {
                kept.remove(&to);
            }
            let to = after.map_or(to, |of| of.0);
            kept.insert(before.unwrap_or(from), (to, c.stretch));
        }
    }
    let of = |(from, (to, stretch))| (from, to, stretch);
    kept.into_iter().map(of).collect()
}

/// The part of `s` whose windows predict something of its samples `keep`, if
/// any does.
fn part(
    s: &Stretch,
    keep: Range<usize>,
    spec: &ModelSpec,
    params: &AnnotateParams,
) -> Result<Option<Stretch>> {
    let (before, after) = params.blinding;
    let windows = Windows::new(s.samples, spec.in_samples, params.overlap);
    let first = windows.before(keep.start + after);
    let end = windows.before((keep.end + spec.in_samples).saturating_sub(before + 1));
    if keep.is_empty() || first >= end {
        return Ok(None);
    }
    let (from, to) = (
        windows.start(first),
        windows.start(end - 1) + spec.in_samples,
    );
    let parts = (s.parts.iter())
        .filter_map(|p| {
            let (a, b) = (p.at.max(from), (p.at + p.count).min(to));
            (a < b).then(|| Part {
                first: p.first + (a - p.at),
                at: a - from,
                count: b - a,
                ..*p
            })
        })
        .collect();
    Ok(Some(Stretch {
        id: s.id,
        start: time::add(s.start, from as f64 / spec.sampling_rate)?,
        samples: to - from,
        parts,
        keep: keep.start.max(from) - from..keep.end.min(to) - from,
    }))
}

/// `stretches` with one instrument of a station at each time: where several
/// predict something, the parts of each that are kept of it.
pub(crate) fn one_at_a_time(
    stretches: Vec<Stretch>,
    ids: &[TraceId],
    instruments: &Instruments,
    spec: &ModelSpec,
    params: &AnnotateParams,
) -> Result<Vec<Stretch>> {
    let mut stations: HashMap<String, Vec<usize>> = HashMap::new();
    for (k, s) in stretches.iter().enumerate() {
        stations.entry(ids[s.id].site()).or_default().push(k);
    }
    let of = |s: &Stretch| instruments.number(s.id);
    let mut kept: Vec<Option<Vec<Range<usize>>>> = vec![None; stretches.len()];
    let rate = spec.sampling_rate;
    for members in stations.into_values() {
        if (members.iter()).all(|&k| of(&stretches[k]) == of(&stretches[members[0]])) {
            continue;
        }
        let mut claims = Vec::new();
        for &k in &members {
            kept[k] = Some(Vec::new());
            let s = &stretches[k];
            let clock = &instruments.clocks[of(s)];
            let at = |sample: usize| {
                let t = (s.start).saturating_add((sample as f64 / rate * 1e9).round() as i64);
                t.saturating_sub(ahead(clock, t, true))
            };
            for (range, n) in components(s, &predicted(s, params)) {
                let (from, to) = (at(range.start), at(range.end));
                if from < to {
                    claims.push(Claim {
                        rank: (Reverse(n), of(s)),
                        from,
                        to,
                        stretch: k,
                    });
                }
            }
        }
        for (from, to, k) in choose(claims) {
            let s = &stretches[k];
            let clock = &instruments.clocks[of(s)];
            let all = predicted(s, params);
            // The first sample that is not before `t`, but for rounding.
            let first = |t: i64| {
                let since = time::seconds(t, s.start) + ahead(clock, t, false) as f64 / 1e9;
                ((since * rate - 1e-3).ceil().max(0.0) as usize).clamp(all.start, all.end)
            };
            (kept[k].as_mut().expect("set above")).push(first(from)..first(to));
        }
    }
    let mut out = Vec::with_capacity(stretches.len());
    for (s, kept) in stretches.into_iter().zip(kept) {
        let Some(kept) = kept else {
            out.push(s);
            continue;
        };
        for keep in kept {
            out.extend(part(&s, keep, spec, params)?);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: i64 = 1_000_000_000;

    /// [`choose`] of stretches: when each begins and ends (ms), and its rank.
    fn chosen(claims: &[(i64, i64, usize)]) -> Vec<(i64, i64, usize)> {
        let claims = (claims.iter().enumerate())
            .map(|(stretch, &(from, to, rank))| Claim {
                rank: (Reverse(3), rank),
                from: from * 1_000_000,
                to: to * 1_000_000,
                stretch,
            })
            .collect();
        let ms = |t: i64| t / 1_000_000;
        (choose(claims).into_iter())
            .map(|(from, to, s)| (ms(from), ms(to), s))
            .collect()
    }

    #[test]
    fn the_first_there_is_kept() {
        let first = [(1000, 5000, 0), (9000, 12_000, 0)];
        let mut all = first.to_vec();
        all.extend([(0, 10_000, 1), (2000, 20_000, 2)]);
        assert_eq!(
            chosen(&all),
            [
                (0, 1000, 2),
                (1000, 5000, 0),
                (5000, 9000, 2),
                (9000, 12_000, 1),
                (12_000, 20_000, 3)
            ]
        );
        assert_eq!(chosen(&first), [(1000, 5000, 0), (9000, 12_000, 1)]);
        assert_eq!(chosen(&[]), []);
    }

    #[test]
    fn nobody_takes_over_for_less_than_half_a_second() {
        // Of two complete recordings the second begins and ends later.
        let shifted = [(0, 10_000, 0), (20, 10_020, 1)];
        assert_eq!(chosen(&shifted), [(0, 10_000, 0)]);
        assert_eq!(
            chosen(&[(20, 10_000, 0), (0, 10_020, 1)]),
            [(20, 10_000, 0)]
        );
        // The first would for so little time beside the second.
        assert_eq!(chosen(&[(3000, 3400, 0), (0, 10_000, 1)]), [(0, 10_000, 1)]);
        assert_eq!(
            chosen(&[(3000, 3400, 0), (3400, 3800, 2), (3000, 3800, 3)]),
            [(3000, 3800, 2)]
        );
        assert_eq!(
            chosen(&[(3000, 3500, 0), (0, 10_000, 1)]),
            [(0, 3000, 1), (3000, 3500, 0), (3500, 10_000, 1)]
        );
        // Before a joint, where only the later one goes on.
        assert_eq!(
            chosen(&[(5000, 9000, 1), (4700, 5000, 0), (4700, 5000, 2)]),
            [(5000, 9000, 0)]
        );
    }

    #[test]
    fn a_stretch_is_split_by_its_components() {
        let part = |row, at, count| Part {
            trace: 0,
            first: 0,
            row,
            at,
            count,
        };
        let s = Stretch {
            id: 0,
            start: 0,
            samples: 100,
            parts: vec![
                part(0, 0, 40),
                part(1, 5, 25),
                part(1, 30, 10),
                part(0, 35, 5),
                part(0, 60, 40),
                part(1, 50, 0),
            ],
            keep: 0..100,
        };
        assert_eq!(
            components(&s, &(2..90)),
            [
                (2..5, 1),
                (5..30, 2),
                (30..35, 2),
                (35..40, 2),
                (60..90, 1),
                (2..40, 0),
                (60..90, 0)
            ]
        );
        // Each is short, but not all of them together.
        let claims = [(1, 0, 23), (2, 23, 52), (1, 52, 101), (0, 0, 101)];
        let claims = claims.map(|(n, from, to): (_, i64, i64)| Claim {
            rank: (Reverse(n), 0),
            from: from * 10_000_000,
            to: to * 10_000_000,
            stretch: 7,
        });
        assert_eq!(choose(claims.into()), [(0, 1_010_000_000, 7)]);
    }

    #[test]
    fn a_clock_goes_straight_between_its_records() {
        let clock = vec![(0, 0), (100 * S, S), (200 * S, S), (300 * S, 4 * S)];
        for (counted, by) in [
            (-S, 0),
            (0, 0),
            (50 * S, S / 2),
            (150 * S, S),
            (250 * S, 5 * S / 2),
            (900 * S, 4 * S),
        ] {
            assert_eq!(ahead(&clock, counted, true), by);
            assert_eq!(ahead(&clock, counted - by, false), by);
        }
        assert_eq!(ahead(&Clock::new(), 7, true), 0);
    }
}
