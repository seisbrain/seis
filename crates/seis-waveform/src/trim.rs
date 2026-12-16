//! ``Trace.trim`` and ``Trace.slice``: which samples are kept and how many
//! gap samples are padded, as ObsPy's ``_ltrim`` and ``_rtrim`` compute
//! them, on integer nanoseconds ([`crate::time`]).

use std::ops::Range;

use crate::error::{Result, WaveformError};
use crate::time;

/// Largest trace length a trim or merge may produce (samples); bounds the
/// allocation that padding to far-away times would make.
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

/// A trim bound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Bound {
    /// An absolute time (ns), a ``UTCDateTime``.
    At(i64),
    /// Seconds after the start (start bound) or before the end (end bound),
    /// as ObsPy reads a number.
    Offset(f64),
}

/// The parameters of ``Trace.trim``.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrimSpec {
    /// Start bound; ``None`` keeps the start.
    pub start: Option<Bound>,
    /// End bound; ``None`` keeps the end.
    pub end: Option<Bound>,
    /// Pad with gap samples beyond the data.
    pub pad: bool,
    /// Round bounds to the nearest sample (else to the inner one).
    pub nearest_sample: bool,
}

/// A run of output samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Piece {
    /// Input samples.
    Src(Range<usize>),
    /// This many gap samples (masked, or the fill value).
    Gap(usize),
}

/// The result of trimming one trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrimPlan {
    /// New ``stats.starttime`` (ns).
    pub start: i64,
    /// The output samples in order.
    pub pieces: Vec<Piece>,
    /// The data is a numpy masked array afterwards (it was one, or gaps
    /// were padded; replacing the data by an empty array resets it).
    pub masked_container: bool,
}

impl TrimPlan {
    /// Number of output samples.
    #[must_use]
    pub fn len(&self) -> usize {
        self.pieces
            .iter()
            .map(|p| match p {
                Piece::Src(r) => r.len(),
                Piece::Gap(n) => *n,
            })
            .sum()
    }

    /// No samples.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The pieces of ``data[range]`` (Python slice semantics already
    /// applied).
    fn slice(&mut self, keep: Range<usize>) {
        let mut out = Vec::new();
        let mut pos = 0;
        for p in self.pieces.drain(..) {
            let n = match &p {
                Piece::Src(r) => r.len(),
                Piece::Gap(n) => *n,
            };
            let (a, b) = (keep.start.max(pos), keep.end.min(pos + n));
            if a < b {
                out.push(match p {
                    Piece::Src(r) => Piece::Src(r.start + a - pos..r.start + b - pos),
                    Piece::Gap(_) => Piece::Gap(b - a),
                });
            }
            pos += n;
        }
        self.pieces = out;
    }
}

/// ``float`` to a Python ``int`` that must fit comfortably in ``i64``.
fn to_int(x: f64) -> Result<i64> {
    if !x.is_finite() || x.abs() > 4.0e18 {
        return Err(WaveformError::invalid(
            "Time offset between starttime and trace.starttime too large",
        ));
    }
    Ok(x as i64)
}

fn gap_len(delta: i64, current: usize) -> Result<usize> {
    let n = usize::try_from(delta.unsigned_abs()).unwrap_or(usize::MAX);
    if n.saturating_add(current) > MAX_SAMPLES {
        return Err(WaveformError::invalid(format!(
            "Time offset between starttime and trace.starttime too large (more than \
             {MAX_SAMPLES} samples)"
        )));
    }
    Ok(n)
}

/// The trim of one trace (ObsPy's ``Trace.trim`` without the final
/// ``filled()``, which the caller applies).
pub fn trim_plan(seg: &Segment, masked_container: bool, spec: &TrimSpec) -> Result<TrimPlan> {
    let sr = seg.sampling_rate;
    let dt = time::delta(sr);
    let mut plan = TrimPlan {
        start: seg.start,
        pieces: if seg.npts > 0 {
            vec![Piece::Src(0..seg.npts)]
        } else {
            Vec::new()
        },
        masked_container,
    };
    // Both bounds absolute and in the wrong order.
    if let (Some(Bound::At(a)), Some(Bound::At(b))) = (spec.start, spec.end)
        && time::key(a) > time::key(b)
    {
        return Err(WaveformError::invalid("startime is larger than endtime"));
    }
    if let Some(bound) = spec.start {
        let target = match bound {
            Bound::At(t) => t,
            Bound::Offset(s) => time::add(plan.start, s)?,
        };
        let delta = if spec.nearest_sample {
            let mut d = time::round_away(time::sub(target, plan.start) * sr);
            if d < 0.0 && spec.pad {
                let npts = d.abs() + 10.0;
                let newstart = time::add(plan.start, -(npts / sr))?;
                let newdelta = time::round_away(time::sub(target, newstart) * sr);
                d = newdelta - npts;
            }
            to_int(d)?
        } else {
            -to_int(time::py_round(time::sub(plan.start, target) * sr, 7).floor())?
        };
        if delta > 0 || spec.pad {
            plan.start = time::add(plan.start, delta as f64 * dt)?;
        }
        let len = plan.len();
        if delta == 0 || (delta < 0 && !spec.pad) {
        } else if delta < 0 {
            plan.pieces.insert(0, Piece::Gap(gap_len(delta, len)?));
            plan.masked_container = true;
        } else if time::key(target) > time::key(time::endtime(plan.start, len, sr)?) {
            plan.pieces.clear();
            plan.masked_container = false;
        } else {
            let d = usize::try_from(delta).unwrap_or(usize::MAX).min(len);
            plan.slice(d..len);
        }
    }
    if let Some(bound) = spec.end {
        let len = plan.len();
        let end = time::endtime(plan.start, len, sr)?;
        let target = match bound {
            Bound::At(t) => t,
            Bound::Offset(s) => time::add(end, -s)?,
        };
        let delta = if spec.nearest_sample {
            to_int(time::round_away(time::sub(target, plan.start) * sr))? - len as i64 + 1
        } else {
            to_int(time::py_round(time::sub(target, end) * sr, 7).floor())?
        };
        if delta == 0 || (delta > 0 && !spec.pad) {
        } else if delta > 0 {
            plan.pieces.push(Piece::Gap(gap_len(delta, len)?));
            plan.masked_container = true;
        } else if time::key(target) < time::key(plan.start) {
            plan.start = time::add(end, delta as f64 * dt)?;
            plan.pieces.clear();
            plan.masked_container = false;
        } else {
            let mut total = len as i64 - delta.abs();
            if time::key(target) == time::key(plan.start) {
                total = 1;
            }
            let keep = crate::pyslice::range(len, None, Some(total));
            plan.slice(keep);
        }
    }
    Ok(plan)
}

/// The kept input samples of ``Trace.slice(start, end)`` (nearest sample,
/// no padding).
pub fn slice_range(seg: &Segment, start: i64, end: i64) -> Result<(i64, Range<usize>)> {
    let spec = TrimSpec {
        start: Some(Bound::At(start)),
        end: Some(Bound::At(end)),
        pad: false,
        nearest_sample: true,
    };
    let plan = trim_plan(seg, false, &spec)?;
    debug_assert!(
        plan.pieces.len() <= 1 && plan.pieces.iter().all(|p| matches!(p, Piece::Src(_))),
        "trimming without padding keeps one run"
    );
    let range = match plan.pieces.first() {
        Some(Piece::Src(r)) => r.clone(),
        _ => 0..0,
    };
    Ok((plan.start, range))
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: i64 = 1_000_000_000;

    fn seg(n: usize) -> Segment {
        Segment {
            start: 0,
            npts: n,
            sampling_rate: 1.0,
        }
    }

    fn spec(start: Option<Bound>, end: Option<Bound>, pad: bool, nearest: bool) -> TrimSpec {
        TrimSpec {
            start,
            end,
            pad,
            nearest_sample: nearest,
        }
    }

    #[test]
    fn docstring_examples() {
        // ObsPy's _ltrim and _rtrim doctests: 10 samples at 1 Hz.
        let p = trim_plan(
            &seg(10),
            false,
            &spec(Some(Bound::At(8 * S)), None, false, true),
        )
        .unwrap();
        assert_eq!((p.start, p.pieces), (8 * S, vec![Piece::Src(8..10)]));
        let p = trim_plan(
            &seg(10),
            false,
            &spec(None, Some(Bound::At(2 * S)), false, true),
        )
        .unwrap();
        assert_eq!((p.start, p.pieces), (0, vec![Piece::Src(0..3)]));
        // Trim docstring: trim(starttime + 2, endtime - 2) as offsets.
        let p = trim_plan(
            &seg(11),
            false,
            &spec(
                Some(Bound::Offset(2.0)),
                Some(Bound::Offset(2.0)),
                false,
                true,
            ),
        )
        .unwrap();
        assert_eq!(p.pieces, vec![Piece::Src(2..9)]);
    }

    #[test]
    fn padding_and_emptying() {
        let p = trim_plan(
            &seg(5),
            false,
            &spec(Some(Bound::At(-2 * S)), Some(Bound::At(6 * S)), true, true),
        )
        .unwrap();
        assert_eq!(p.start, -2 * S);
        assert_eq!(
            p.pieces,
            vec![Piece::Gap(2), Piece::Src(0..5), Piece::Gap(2)]
        );
        assert!(p.masked_container);
        assert_eq!(p.len(), 9);
        // Start after the end: empty, start moved.
        let p = trim_plan(
            &seg(5),
            true,
            &spec(Some(Bound::At(10 * S)), None, false, true),
        )
        .unwrap();
        assert!(p.is_empty() && p.masked_container);
        assert_eq!(p.start, 10 * S);
        // End before the start: empty.
        let p = trim_plan(
            &seg(5),
            false,
            &spec(None, Some(Bound::At(-3 * S)), false, true),
        )
        .unwrap();
        assert!(p.is_empty());
        assert_eq!(p.start, -3 * S);
        // End exactly at the start keeps one sample.
        let p = trim_plan(&seg(5), false, &spec(None, Some(Bound::At(0)), false, true)).unwrap();
        assert_eq!(p.pieces, vec![Piece::Src(0..1)]);
        // Padding on the left then cutting into the gap from the right.
        let p = trim_plan(
            &seg(5),
            false,
            &spec(Some(Bound::At(-4 * S)), Some(Bound::At(-3 * S)), true, true),
        )
        .unwrap();
        assert_eq!(p.pieces, vec![Piece::Gap(2)]);
        assert!(
            trim_plan(
                &seg(5),
                false,
                &spec(Some(Bound::At(3 * S)), Some(Bound::At(S)), false, true)
            )
            .is_err()
        );
        assert!(
            trim_plan(
                &seg(5),
                false,
                &spec(Some(Bound::At(i64::MIN / 2)), None, true, true)
            )
            .is_err()
        );
    }

    #[test]
    fn inner_samples() {
        // 6 samples, A between samples 1 and 2 (0-based), B between 4 and 5.
        let s = Segment {
            start: 0,
            npts: 6,
            sampling_rate: 1.0,
        };
        let (a, b) = (Bound::At(1_200_000_000), Bound::At(4_300_000_000));
        let p = trim_plan(&s, false, &spec(Some(a), Some(b), false, true)).unwrap();
        assert_eq!(p.pieces, vec![Piece::Src(1..5)]);
        let p = trim_plan(&s, false, &spec(Some(a), Some(b), false, false)).unwrap();
        assert_eq!(p.pieces, vec![Piece::Src(2..5)]);
        let (start, r) = slice_range(&s, 1_200_000_000, 4_300_000_000).unwrap();
        assert_eq!((start, r), (S, 1..5));
        let (_, r) = slice_range(&seg(0), 0, S).unwrap();
        assert!(r.is_empty());
    }

    #[test]
    fn start_after_a_single_sample_empties_the_masked_container() {
        // ObsPy: Trace(masked [1.0])._ltrim(UTCDateTime(10.2)) leaves an
        // empty plain array starting at 10 s.
        let p = trim_plan(
            &seg(1),
            true,
            &spec(Some(Bound::At(10_200_000_000)), None, false, true),
        )
        .unwrap();
        assert!(p.pieces.is_empty() && !p.masked_container);
        assert_eq!(p.start, 10 * S);
    }

    #[test]
    fn huge_offsets_are_rejected() {
        let s = spec(Some(Bound::Offset(1e30)), None, false, true);
        assert!(trim_plan(&seg(3), false, &s).is_err());
    }
}
