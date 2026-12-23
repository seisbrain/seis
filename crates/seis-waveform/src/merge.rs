//! How ObsPy's ``Stream._cleanup`` (``merge(-1)``) decides whether two traces
//! of one id are one: by where they lie, and by the samples they share. Where
//! a sample is too short for its microseconds, nanoseconds decide.

use std::ops::Range;

use crate::error::Result;
use crate::time;
use crate::trim::{Segment, slice_range};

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

/// What files round times to, and ObsPy differences of times (s).
const MICROSECOND: f64 = 1e-6;

/// Whether nanoseconds decide [`step`] for traces with the interval `delta`
/// (s): they come in the order of their exact starts then, and else in that of
/// [`time::key`], as ObsPy sorts them.
#[must_use]
pub fn is_exact(delta: f64, threshold: f64) -> bool {
    threshold * delta < MICROSECOND
}

/// The [`Step`] from `cur` to `trace`, which starts no earlier, and the start
/// of `trace`: on the samples of `cur` if it is within `threshold` intervals
/// `delta` (s) of one and follows without a gap.
pub fn step(cur: &Segment, trace: &Segment, delta: f64, threshold: f64) -> Result<(i64, Step)> {
    if is_exact(delta, threshold) {
        return exact_step(cur, trace);
    }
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

/// [`step`] where the threshold is less than a microsecond: `trace` is on the
/// samples of `cur` if it is within one of them, as each of two times from
/// files may be half of one off. ObsPy's floats of times since 1970 are a
/// quarter of one off themselves.
fn exact_step(cur: &Segment, trace: &Segment) -> Result<(i64, Step)> {
    let delta = time::delta(cur.sampling_rate);
    let steps = time::seconds(trace.start, cur.start) / delta;
    let on = steps.round_ties_even();
    if (steps - on).abs() * delta > MICROSECOND || on > cur.npts as f64 {
        return Ok((trace.start, Step::Apart));
    }
    let start = time::add(cur.start, on * delta)?;
    let first = on as usize;
    let shared = (cur.npts - first).min(trace.npts);
    let next = match shared {
        0 => Step::Follows,
        _ if cur.sampling_rate == trace.sampling_rate => Step::Shares {
            held: first..first + shared,
            new: 0..shared,
        },
        _ => Step::Apart,
    };
    Ok((start, next))
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: i64 = 1_000_000_000;

    /// From five samples at 1 Hz from 0 to `npts` from `start`.
    fn from_five(start: i64, npts: usize) -> (i64, Step) {
        let seg = |start, npts| Segment {
            start,
            npts,
            sampling_rate: 1.0,
        };
        step(&seg(0, 5), &seg(start, npts), 1.0, 0.01).unwrap()
    }

    #[test]
    fn traces_that_follow_share_or_neither() {
        let shares = |held, new| Step::Shares { held, new };
        assert_eq!(from_five(5 * S, 3), (5 * S, Step::Follows));
        assert_eq!(from_five(6 * S, 3), (6 * S, Step::Apart));
        assert_eq!(from_five(3 * S, 4), (3 * S, shares(3..5, 0..2)));
        assert_eq!(from_five(S, 2), (S, shares(1..3, 0..2)));
        assert_eq!(from_five(0, 1), (0, shares(0..1, 0..1)));
    }

    #[test]
    fn a_trace_within_a_hundredth_of_a_sample_is_aligned() {
        let ms = S / 1000;
        assert_eq!(from_five(5 * S + 3 * ms, 3), (5 * S, Step::Follows));
        assert_eq!(from_five(5 * S - 2 * ms, 3), (5 * S, Step::Follows));
        assert_eq!(from_five(3 * S + 9 * ms, 1).0, 3 * S);
        let off = 4 * S + 300 * ms;
        assert_eq!(from_five(off, 6), (off, Step::Apart));
        // Not after a gap.
        let late = 6 * S + 3 * ms;
        assert_eq!(from_five(late, 3), (late, Step::Apart));
    }

    /// The step from 100 samples at `rate` to as many that start `on` samples,
    /// and some `off` (ns), later, and how far the start is moved (ns).
    fn after_a_hundred(rate: f64, first: i64, on: usize, off: i64) -> (i64, Step) {
        let seg = |start| Segment {
            start,
            npts: 100,
            sampling_rate: rate,
        };
        let start = first + (on as f64 / rate * 1e9).round() as i64 + off;
        let (to, how) = step(&seg(first), &seg(start), 1.0 / rate, 0.01).unwrap();
        (to - start, how)
    }

    #[test]
    fn short_samples_are_told_apart_by_nanoseconds() {
        for rate in [11e3, 22e3, 48e3, 1e5, 5e5, 1e6, 3e6, 4e7] {
            for first in (0..40).map(|k| 1_700_000_000 * S + k * 123_457) {
                let shares = |on| Step::Shares {
                    held: on..100,
                    new: 0..100 - on,
                };
                let of = |on, off| after_a_hundred(rate, first, on, off);
                assert_eq!(of(100, 0), (0, Step::Follows), "{rate}");
                assert_eq!(of(99, 0), (0, shares(99)), "{rate}");
                assert_eq!(of(7, 0), (0, shares(7)), "{rate}");
                assert_eq!(of(101, 0), (0, Step::Apart), "{rate}");
                // A file rounds times to the microsecond.
                if rate < 5e5 {
                    assert_eq!(of(7, 990), (-990, shares(7)), "{rate}");
                    assert_eq!(of(100, -990), (990, Step::Follows), "{rate}");
                }
                // Between the samples it is another recording.
                if rate < 5e5 {
                    let between = (0.4e9 / rate) as i64;
                    assert_eq!(of(7, between), (0, Step::Apart), "{rate}");
                    assert_eq!(of(100, between), (0, Step::Apart), "{rate}");
                }
            }
        }
    }

    #[test]
    fn short_samples_of_two_rates() {
        let seg = |start, npts, sampling_rate| Segment {
            start,
            npts,
            sampling_rate,
        };
        let of = |start| {
            let (cur, trace) = (seg(0, 100, 1e5), seg(start, 100, 5e4));
            step(&cur, &trace, 1e-5, 0.01).unwrap().1
        };
        assert_eq!(of(500_000), Step::Apart);
        assert_eq!(of(1_000_000), Step::Follows);
    }
}
