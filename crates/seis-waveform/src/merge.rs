//! How ObsPy's ``Stream._cleanup`` (``merge(-1)``) decides whether two traces
//! of one id are one: by where they lie, and by the samples they share.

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
}
