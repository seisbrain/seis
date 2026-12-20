//! ``Trace.slice``: which samples are kept, as ObsPy's ``_ltrim`` and
//! ``_rtrim`` compute them, on integer nanoseconds ([`crate::time`]).

use std::ops::Range;

use crate::error::{Result, WaveformError};
use crate::{pyslice, time};

/// Largest trace length a merge may produce (samples); bounds the allocation
/// that a gap between far-away times would make.
pub const MAX_SAMPLES: usize = 1 << 31;

/// A trace's time axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment {
    /// ``stats.starttime`` (ns).
    pub start: i64,
    /// ``stats.npts``.
    pub npts: usize,
    /// ``stats.sampling_rate``.
    pub sampling_rate: f64,
}

impl Segment {
    /// ``stats.endtime`` (ns).
    pub fn end(&self) -> Result<i64> {
        time::endtime(self.start, self.npts, self.sampling_rate)
    }
}

/// The samples from `start` to `end`, to the nearest one, as a whole number.
fn samples(start: i64, end: i64, sampling_rate: f64) -> Result<i64> {
    let n = time::round_away(time::sub(end, start) * sampling_rate);
    if !n.is_finite() || n.abs() > 4.0e18 {
        return Err(WaveformError::invalid(
            "Time offset between starttime and trace.starttime too large",
        ));
    }
    Ok(n as i64)
}

/// ``Trace.slice(start, end)`` (the nearest samples, no padding): the start
/// of what is kept, and its samples.
pub fn slice_range(seg: &Segment, start: i64, end: i64) -> Result<(i64, Range<usize>)> {
    if time::key(start) > time::key(end) {
        return Err(WaveformError::invalid("startime is larger than endtime"));
    }
    let (rate, dt) = (seg.sampling_rate, time::delta(seg.sampling_rate));
    let (mut first, mut kept) = (seg.start, 0..seg.npts);
    let skipped = samples(first, start, rate)?;
    if skipped > 0 {
        first = time::add(first, skipped as f64 * dt)?;
        kept.start = if time::key(start) > time::key(time::endtime(first, seg.npts, rate)?) {
            seg.npts
        } else {
            usize::try_from(skipped).map_or(seg.npts, |n| n.min(seg.npts))
        };
    }
    let last = time::endtime(first, kept.len(), rate)?;
    let cut = kept.len() as i64 - 1 - samples(first, end, rate)?;
    if cut > 0 {
        if time::key(end) < time::key(first) {
            first = time::add(last, -(cut as f64) * dt)?;
            kept.end = kept.start;
        } else {
            let n = match time::key(end) == time::key(first) {
                true => 1,
                false => kept.len() as i64 - cut,
            };
            // (a Python slice: never more than there are)
            kept.end = kept.start + pyslice::range(kept.len(), None, Some(n)).end;
        }
    }
    Ok((first, if kept.is_empty() { 0..0 } else { kept }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: i64 = 1_000_000_000;

    fn seg(npts: usize) -> Segment {
        Segment {
            start: 0,
            npts,
            sampling_rate: 1.0,
        }
    }

    #[test]
    fn the_nearest_samples() {
        // ObsPy's doctests of _ltrim and _rtrim: 10 samples at 1 Hz.
        let cut = |a, b| slice_range(&seg(10), a, b).unwrap();
        assert_eq!(cut(8 * S, 9 * S), (8 * S, 8..10));
        assert_eq!(cut(0, 2 * S), (0, 0..3));
        // Bounds between samples, and beyond the data.
        assert_eq!(cut(1_200_000_000, 4_300_000_000), (S, 1..5));
        assert_eq!(cut(-2 * S, 60 * S), (0, 0..10));
        // The end at the start keeps one sample.
        assert_eq!(cut(0, 0), (0, 0..1));
    }

    #[test]
    fn nothing_left() {
        let cut = |npts, a, b| slice_range(&seg(npts), a, b).unwrap();
        assert_eq!(cut(5, 10 * S, 12 * S), (10 * S, 0..0));
        assert_eq!(cut(5, -4 * S, -3 * S), (-3 * S, 0..0));
        assert_eq!(cut(1, 10_200_000_000, 11 * S), (10 * S, 0..0));
        assert_eq!(cut(0, 0, S), (0, 0..0));
        // Times compare in whole microseconds: the end is at the new start
        // here, and no sample is left to keep there.
        let fast = Segment {
            start: 1075,
            npts: 2,
            sampling_rate: 1.6e6,
        };
        assert_eq!(slice_range(&fast, 1700, 1700).unwrap(), (2325, 0..0));
    }

    #[test]
    fn bounds_out_of_order_or_out_of_range_are_refused() {
        assert!(slice_range(&seg(5), 3 * S, S).is_err());
        let fast = Segment {
            sampling_rate: 1e12,
            ..seg(5)
        };
        assert!(slice_range(&fast, i64::MAX / 2, i64::MAX).is_err());
    }
}
