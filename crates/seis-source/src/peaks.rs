//! Peak ground motion: the largest absolute value of each trace (PGD, PGV
//! or PGA in the trace's units), and the horizontal components combined
//! as the larger of the two, their geometric mean, the peak of the vector
//! sum, and RotD50 and RotD100 (Boore, 2010): the median and the largest,
//! over rotation angles 0 to 179 degrees in 1-degree steps, of the peak
//! of `a cos θ + b sin θ`. These are the definitions of USGS gmprocess
//! (`greater_of_two_horizontals`, `geometric_mean`, `rotd(50)`,
//! `rotd(100)`).

use ndarray::ArrayView1;
use rayon::prelude::*;
use seis_check::{positive, require_len};

use crate::error::{Result, SourceError};

/// The largest absolute value of `x` and its first index; `(NaN, -1)` for
/// an empty `x` or one with NaN samples.
#[must_use]
pub fn peak(x: &[f64]) -> (f64, i64) {
    let mut best = (f64::NAN, -1i64);
    for (i, &v) in x.iter().enumerate() {
        if v.is_nan() {
            return (f64::NAN, -1);
        }
        if best.1 < 0 || v.abs() > best.0 {
            best = (v.abs(), i as i64);
        }
    }
    best
}

/// [`peak`] of every trace, in parallel.
#[must_use]
pub fn peaks(traces: &[&[f64]]) -> (Vec<f64>, Vec<i64>) {
    traces.par_iter().map(|x| peak(x)).unzip()
}

/// The horizontal combinations of one pair of components.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Horizontal {
    /// The larger of the two peaks.
    pub larger: f64,
    /// The geometric mean of the two peaks.
    pub geometric_mean: f64,
    /// The peak of `sqrt(a² + b²)`.
    pub vector_sum: f64,
    /// The median over rotation angles of the rotated peak.
    pub rotd50: f64,
    /// The largest rotated peak.
    pub rotd100: f64,
}

/// The combinations of components `a` and `b` (equal lengths, the same
/// sample times); NaN for empty components or NaN samples.
#[must_use]
pub fn horizontal(a: &[f64], b: &[f64]) -> Horizontal {
    debug_assert_eq!(a.len(), b.len());
    let (pa, pb) = (peak(a).0, peak(b).0);
    let vector = a
        .iter()
        .zip(b)
        .map(|(x, y)| x.hypot(*y))
        .fold(f64::NAN, f64::max);
    let mut rotated: Vec<f64> = (0..180)
        .map(|deg| {
            let (s, c) = f64::from(deg).to_radians().sin_cos();
            a.iter()
                .zip(b)
                .map(|(x, y)| (x * c + y * s).abs())
                .fold(f64::NAN, f64::max)
        })
        .collect();
    let nan = |v: f64| {
        if pa.is_nan() || pb.is_nan() {
            f64::NAN
        } else {
            v
        }
    };
    rotated.sort_by(f64::total_cmp);
    Horizontal {
        larger: nan(pa.max(pb)),
        geometric_mean: nan((pa * pb).sqrt()),
        vector_sum: nan(vector),
        rotd50: nan(0.5 * (rotated[89] + rotated[90])),
        rotd100: nan(rotated[179]),
    }
}

/// [`horizontal`] of each pair `(a[i], b[i])`, in parallel.
///
/// # Errors
/// If a pair's components differ in length, or the lists do.
pub fn horizontals(a: &[&[f64]], b: &[&[f64]]) -> Result<Vec<Horizontal>> {
    if a.len() != b.len() {
        return Err(SourceError::invalid(format!(
            "{} first and {} second components",
            a.len(),
            b.len()
        )));
    }
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x.len() != y.len() {
            return Err(SourceError::invalid(format!(
                "pair {i}: the components have {} and {} samples",
                x.len(),
                y.len()
            )));
        }
    }
    Ok(a.par_iter().zip(b).map(|(x, y)| horizontal(x, y)).collect())
}

/// Index of the time `t` (s from a trace's start) at `rate` (Hz), or
/// `None` when not finite.
pub(crate) fn sample(t: f64, rate: f64) -> Option<i64> {
    let s = (t * rate).round();
    (s.is_finite() && s.abs() < 1e15).then_some(s as i64)
}

/// The peak of the samples of `x` from `start` to `end` (s from its
/// first sample, rate `rate`): `(value, index)` or a status (1: the
/// window more than a quarter outside the trace, or reversed; 2: NaN
/// samples in it).
pub(crate) fn peak_in(
    x: &[f64],
    rate: f64,
    start: f64,
    end: f64,
) -> std::result::Result<(f64, i64), i64> {
    let (Some(a), Some(b)) = (sample(start, rate), sample(end, rate)) else {
        return Err(1);
    };
    if b < a {
        return Err(1);
    }
    let n = b - a + 1;
    let (lo, hi) = (a.max(0), b.min(x.len() as i64 - 1));
    if hi < lo || (n - (hi - lo + 1)) * 4 > n {
        return Err(1);
    }
    match peak(&x[lo as usize..=hi as usize]) {
        (v, i) if i >= 0 => Ok((v, lo + i)),
        _ => Err(2),
    }
}

/// Validate per-row arrays of a windowed measurement.
pub(crate) fn check_rows(
    traces: usize,
    rates: ArrayView1<'_, f64>,
    trace: ArrayView1<'_, i64>,
) -> Result<()> {
    require_len("sampling_rate", rates.len(), traces)?;
    for (i, &r) in rates.iter().enumerate() {
        positive("sampling_rate", r).map_err(|e| e.at(i))?;
    }
    for (i, &t) in trace.iter().enumerate() {
        if t < 0 || t as usize >= traces {
            return Err(SourceError::invalid(format!(
                "trace[{i}] = {t} is not a trace index (there are {traces} traces)"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use proptest::prelude::*;

    #[test]
    fn peaks_of_traces() {
        assert_eq!(peak(&[1.0, -3.0, 2.0, 3.0]), (3.0, 1));
        assert!(peak(&[]).0.is_nan());
        assert_eq!(peak(&[1.0, f64::NAN]).1, -1);
        let (v, i) = peaks(&[&[0.0, -2.0], &[5.0]]);
        assert_eq!(v, vec![2.0, 5.0]);
        assert_eq!(i, vec![1, 0]);
    }

    #[test]
    fn horizontal_combinations() {
        // Circular motion of radius 1: every rotation peaks at 1.
        let t: Vec<f64> = (0..3600).map(|k| f64::from(k).to_radians() * 0.1).collect();
        let a: Vec<f64> = t.iter().map(|t| t.cos()).collect();
        let b: Vec<f64> = t.iter().map(|t| t.sin()).collect();
        let h = horizontal(&a, &b);
        assert_relative_eq!(h.larger, 1.0, epsilon = 1e-6);
        assert_relative_eq!(h.geometric_mean, 1.0, epsilon = 1e-6);
        assert_relative_eq!(h.vector_sum, 1.0, epsilon = 1e-12);
        assert_relative_eq!(h.rotd50, 1.0, epsilon = 1e-6);
        // Linear motion along 30 degrees with amplitude 2.
        let (s, c) = 30f64.to_radians().sin_cos();
        let a: Vec<f64> = t.iter().map(|t| 2.0 * c * t.sin()).collect();
        let b: Vec<f64> = t.iter().map(|t| 2.0 * s * t.sin()).collect();
        let h = horizontal(&a, &b);
        assert_relative_eq!(h.rotd100, 2.0, epsilon = 1e-4);
        assert_relative_eq!(h.vector_sum, 2.0, epsilon = 1e-4);
        assert_relative_eq!(h.larger, 2.0 * c, epsilon = 1e-4);
        assert!(h.rotd50 < h.rotd100);
        assert!(horizontal(&[], &[]).rotd50.is_nan());
        assert!(horizontals(&[&[1.0]], &[]).is_err());
        assert!(horizontals(&[&[1.0]], &[&[1.0, 2.0]]).is_err());
        assert_eq!(horizontals(&[&[1.0]], &[&[1.0]]).unwrap().len(), 1);
    }

    #[test]
    fn windows() {
        let x = [0.0, 1.0, -4.0, 2.0, f64::NAN];
        assert_eq!(peak_in(&x, 1.0, 0.0, 3.0), Ok((4.0, 2)));
        assert_eq!(peak_in(&x, 1.0, 3.0, 0.0), Err(1));
        assert_eq!(peak_in(&x, 1.0, 10.0, 12.0), Err(1));
        assert_eq!(peak_in(&x, 1.0, f64::NAN, 2.0), Err(1));
        assert_eq!(peak_in(&x, 1.0, 1.0, 4.0), Err(2));
        assert_eq!(peak_in(&x, 1.0, -1.0, 3.0), Ok((4.0, 2)));
    }

    proptest! {
        #[test]
        fn combinations_are_ordered(a in proptest::collection::vec(-10.0f64..10.0, 1..50),
                                    b in proptest::collection::vec(-10.0f64..10.0, 50)) {
            let b = &b[..a.len()];
            let h = horizontal(&a, b);
            prop_assert!(h.geometric_mean <= h.larger + 1e-12);
            prop_assert!(h.rotd50 <= h.rotd100 + 1e-12);
            prop_assert!(h.rotd100 <= h.vector_sum + 1e-9);
            prop_assert!(h.larger <= h.rotd100 + 1e-9);
        }
    }
}
