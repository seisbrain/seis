//! Event averages of station values with outlier rejection, as SourceSpec's
//! summary statistics (`ssp_summary_statistics.py`, `ssp_data_types.py`).
//!
//! * Outliers: values outside `[Q1 - k IQR, Q3 + k IQR]` (quartiles by
//!   linear interpolation, numpy's default), and NaN or infinite values.
//!   The test is skipped (only NaN and infinite values are outliers) when
//!   `k` is not given, or the values agree within 0.01% of their mean.
//! * The average is weighted by `1 / w²`, `w` the width of each value's
//!   interval (in log10 units for logarithmic quantities; a lower end at or
//!   below 0 is taken as a tenth of the value; zero widths take the
//!   smallest positive width), over the values with an interval; the
//!   plain mean when no value has one. The uncertainty is the weighted
//!   standard deviation (in log10 units for logarithmic quantities, then
//!   as an interval around `10^mean`), and none (NaN) for one value, whose
//!   deviation of 0 would say that it is exact.

use ndarray::ArrayView1;
use seis_check::{check_size, nonnegative, require_len};

use crate::error::{Result, SourceError};
use crate::spectrum::MAX_ROWS;

/// Default `k` of the outlier test, SourceSpec's ``nIQR``.
pub const N_IQR: f64 = 1.5;

/// The summary of one group.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    /// The (weighted) average.
    pub value: f64,
    /// Value minus the lower end of its interval (NaN for one value).
    pub lower: f64,
    /// Upper end of its interval minus the value.
    pub upper: f64,
    /// Values averaged: finite, not outliers, and with an interval where
    /// any value has one (those with a weight).
    pub n: i64,
}

/// numpy's ``percentile`` (linear) of sorted `x` (not empty).
fn percentile(x: &[f64], q: f64) -> f64 {
    let pos = q / 100.0 * (x.len() - 1) as f64;
    let (i, frac) = (pos.floor() as usize, pos - pos.floor());
    if i + 1 < x.len() {
        x[i] + frac * (x[i + 1] - x[i])
    } else {
        x[i]
    }
}

/// The outliers of `values` (see the module documentation).
#[must_use]
pub fn outliers(values: &[f64], k: Option<f64>) -> Vec<bool> {
    let bad: Vec<bool> = values.iter().map(|v| !v.is_finite()).collect();
    let mut fin: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    let Some(k) = k else { return bad };
    if fin.is_empty() {
        return bad;
    }
    fin.sort_by(f64::total_cmp);
    let mean = fin.iter().sum::<f64>() / fin.len() as f64;
    if fin[fin.len() - 1] - fin[0] < 1e-4 * mean {
        return bad;
    }
    let (q1, q3) = (percentile(&fin, 25.0), percentile(&fin, 75.0));
    let iqr = q3 - q1;
    values
        .iter()
        .zip(&bad)
        .map(|(&v, &b)| b || v < q1 - k * iqr || v > q3 + k * iqr)
        .collect()
}

/// The weighted average and standard deviation of `x` (weights `w`, or
/// equal), over the entries where both are not NaN.
fn average(x: &[f64], w: Option<&[f64]>) -> (f64, f64) {
    let (mut sw, mut sx) = (0.0, 0.0);
    let pairs: Vec<(f64, f64)> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, w.map_or(1.0, |w| w[i])))
        .filter(|(v, w)| !v.is_nan() && !w.is_nan())
        .collect();
    for &(v, w) in &pairs {
        sw += w;
        sx += w * v;
    }
    let mean = sx / sw;
    // (Each weight divided by the sum first: no overflow of the sum.)
    let var = pairs
        .iter()
        .map(|&(v, w)| w / sw * (v - mean).powi(2))
        .sum::<f64>();
    (mean, var.sqrt())
}

/// The summary of one group of values with their lower and upper
/// uncertainties (NaN: none), its outliers, and each value's weight in
/// the average (normalized to a sum of 1; 0 for an outlier or a value
/// left out).
#[must_use]
pub fn summarize(
    values: &[f64],
    lower: &[f64],
    upper: &[f64],
    logarithmic: bool,
    k: Option<f64>,
) -> (Summary, Vec<bool>, Vec<f64>) {
    let out = outliers(values, k);
    let keep: Vec<usize> = (0..values.len()).filter(|&i| !out[i]).collect();
    let mut v: Vec<f64> = keep.iter().map(|&i| values[i]).collect();
    // Negative uncertainties count as zero; NaN (none) stays NaN, so the
    // weighted average leaves that value out (`f64::max` would make it 0,
    // the largest weight).
    let clip = |e: f64| if e < 0.0 { 0.0 } else { e };
    let mut lo: Vec<f64> = keep.iter().map(|&i| clip(lower[i])).collect();
    let mut hi: Vec<f64> = keep.iter().map(|&i| clip(upper[i])).collect();
    for j in 0..v.len() {
        if lo[j].is_infinite() || hi[j].is_infinite() {
            v[j] = f64::NAN;
            lo[j] = f64::NAN;
            hi[j] = f64::NAN;
        }
    }
    if v.iter().all(|x| x.is_nan()) || (logarithmic && v.iter().any(|&x| x <= 0.0)) {
        let nan = Summary {
            value: f64::NAN,
            lower: f64::NAN,
            upper: f64::NAN,
            n: 0,
        };
        return (nan, out, vec![0.0; values.len()]);
    }
    let weights = if lo.iter().chain(&hi).all(|e| e.is_nan()) {
        None
    } else {
        let mut width: Vec<f64> = (0..v.len())
            .map(|j| {
                let (minus, plus) = (v[j] - lo[j], v[j] + hi[j]);
                if logarithmic {
                    let minus = if minus <= 0.0 { v[j] / 10.0 } else { minus };
                    plus.log10() - minus.log10()
                } else {
                    // (Not plus - minus: that cancels for narrow intervals.)
                    lo[j] + hi[j]
                }
            })
            .collect();
        let smallest = width
            .iter()
            .copied()
            .filter(|w| *w > 0.0)
            .fold(f64::INFINITY, f64::min);
        let scale = if smallest.is_finite() { smallest } else { 1.0 };
        for w in &mut width {
            if *w == 0.0 {
                *w = scale;
            }
        }
        // 1/W² relative to the narrowest interval's: the same average, and
        // no overflow for tiny widths.
        Some(
            width
                .iter()
                .map(|w| (scale / w).powi(2))
                .collect::<Vec<f64>>(),
        )
    };
    let x: Vec<f64> = if logarithmic {
        v.iter().map(|x| x.log10()).collect()
    } else {
        v
    };
    let (mean, mut std) = average(&x, weights.as_deref());
    // Each value's share of the average (as `average` takes them).
    let used: Vec<f64> = (0..x.len())
        .map(|j| {
            let w = weights.as_ref().map_or(1.0, |w| w[j]);
            if x[j].is_nan() || w.is_nan() { 0.0 } else { w }
        })
        .collect();
    let total: f64 = used.iter().sum();
    if !(total.is_finite() && total > 0.0) {
        let nan = Summary {
            value: f64::NAN,
            lower: f64::NAN,
            upper: f64::NAN,
            n: 0,
        };
        return (nan, out, vec![0.0; values.len()]);
    }
    let mut share = vec![0.0; values.len()];
    for (j, &i) in keep.iter().enumerate() {
        share[i] = used[j] / total;
    }
    // The values averaged: those with a share (a weight far below the
    // others' can round to none).
    let n = share.iter().filter(|&&w| w > 0.0).count();
    if n == 1 {
        std = f64::NAN;
    }
    let s = if logarithmic {
        let m = 10f64.powf(mean);
        Summary {
            value: m,
            lower: m - 10f64.powf(mean - std),
            upper: 10f64.powf(mean + std) - m,
            n: n as i64,
        }
    } else {
        Summary {
            value: mean,
            lower: std,
            upper: std,
            n: n as i64,
        }
    };
    (s, out, share)
}

/// [`summarize`] for each group `offsets[g] .. offsets[g + 1]` of the
/// rows; the outliers and weights of every row.
///
/// # Errors
/// For arrays of different lengths, offsets that do not cover the rows in
/// order, or a negative `k`.
pub fn summarize_groups(
    values: ArrayView1<'_, f64>,
    lower: ArrayView1<'_, f64>,
    upper: ArrayView1<'_, f64>,
    offsets: ArrayView1<'_, i64>,
    logarithmic: bool,
    k: Option<f64>,
) -> Result<(Vec<Summary>, Vec<bool>, Vec<f64>)> {
    let n = values.len();
    check_size("the number of values", n, MAX_ROWS)?;
    check_size("the number of offsets", offsets.len(), MAX_ROWS + 1)?;
    for (name, len) in [("lower", lower.len()), ("upper", upper.len())] {
        require_len(name, len, n)?;
    }
    if let Some(k) = k {
        nonnegative("n_iqr", k)?;
    }
    let ok = offsets.first() == Some(&0)
        && offsets.last().is_some_and(|&l| l as usize == n && l >= 0)
        && offsets.windows(2).into_iter().all(|w| w[0] <= w[1]);
    if !ok {
        return Err(SourceError::invalid(format!(
            "offsets must rise from 0 to the number of values ({n})"
        )));
    }
    let (values, lower, upper) = (values.to_vec(), lower.to_vec(), upper.to_vec());
    let mut sums = Vec::with_capacity(offsets.len() - 1);
    let mut flags = Vec::with_capacity(n);
    let mut shares = Vec::with_capacity(n);
    for w in offsets.windows(2) {
        let (a, b) = (w[0] as usize, w[1] as usize);
        let (s, o, w) = summarize(&values[a..b], &lower[a..b], &upper[a..b], logarithmic, k);
        sums.push(s);
        flags.extend(o);
        shares.extend(w);
    }
    Ok((sums, flags, shares))
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use ndarray::Array1;
    use proptest::prelude::*;

    #[test]
    fn weights_are_each_values_share() {
        // Uncertainty widths 0.2 and 0.4: weights 1/0.04 and 1/0.16.
        let (s, out, w) = summarize(
            &[2.0, 4.0, 9.0, 3.0],
            &[0.1, 0.2, 0.1, f64::NAN],
            &[0.1, 0.2, 0.1, f64::NAN],
            false,
            Some(1.0),
        );
        assert_eq!(out, vec![false, false, true, false]);
        assert_relative_eq!(w[0], 0.8, epsilon = 1e-12);
        assert_relative_eq!(w[1], 0.2, epsilon = 1e-12);
        assert_eq!((w[2], w[3]), (0.0, 0.0));
        assert_relative_eq!(s.value, 0.8 * 2.0 + 0.2 * 4.0, epsilon = 1e-12);
        let (_, _, w) = summarize(&[f64::NAN], &[0.1], &[0.1], false, None);
        assert_eq!(w, vec![0.0]);
    }

    #[test]
    fn missing_uncertainties_are_left_out_of_weighted_averages() {
        // As SourceSpec's `_avg_and_std`: a NaN weight drops the value.
        let nan = f64::NAN;
        let (s, ..) = summarize(&[2.0, 4.0], &[0.1, nan], &[0.1, nan], false, None);
        assert_eq!(s.value, 2.0);
        assert!(s.lower.is_nan() && s.upper.is_nan());
        let (s, ..) = summarize(&[2.0, 4.0], &[nan, nan], &[nan, nan], false, None);
        assert_eq!(s.value, 3.0);
    }

    #[test]
    fn one_value_has_no_spread() {
        for logarithmic in [false, true] {
            let (s, _, share) = summarize(&[5.0], &[0.1], &[0.1], logarithmic, Some(1.5));
            assert_relative_eq!(s.value, 5.0, max_relative = 1e-12);
            assert!(s.lower.is_nan() && s.upper.is_nan());
            assert_eq!((s.n, share), (1, vec![1.0]));
            // Two that agree do have one.
            let (s, ..) = summarize(&[5.0; 2], &[0.1; 2], &[0.1; 2], logarithmic, Some(1.5));
            assert_eq!((s.lower, s.upper, s.n), (0.0, 0.0, 2));
        }
    }

    #[test]
    fn outlier_rejection() {
        let v = [1.0, 1.1, 0.9, 1.05, 10.0, f64::NAN];
        assert_eq!(
            outliers(&v, Some(1.5)),
            vec![false, false, false, false, true, true]
        );
        assert_eq!(
            outliers(&v, None),
            vec![false, false, false, false, false, true]
        );
        assert_eq!(outliers(&[2.0, 2.0, 2.0], Some(1.5)), vec![false; 3]);
        assert_eq!(outliers(&[f64::NAN], Some(1.5)), vec![true]);
        assert_relative_eq!(percentile(&[1.0, 2.0, 3.0, 4.0], 25.0), 1.75);
    }

    #[test]
    fn weighted_and_plain_averages() {
        let nan = [f64::NAN; 3];
        let (s, ..) = summarize(&[1.0, 2.0, 3.0], &nan, &nan, false, None);
        assert_relative_eq!(s.value, 2.0);
        assert_relative_eq!(s.lower, (2.0f64 / 3.0).sqrt());
        assert_eq!(s.n, 3);
        // Weights 1/(2e)²: e = 0.1, 0.1, 0.2.
        let e = [0.1, 0.1, 0.2];
        let (s, ..) = summarize(&[1.0, 2.0, 3.0], &e, &e, false, None);
        assert_relative_eq!(
            s.value,
            (1.0 * 25.0 + 2.0 * 25.0 + 3.0 * 6.25) / 56.25,
            max_relative = 1e-12
        );
        // Logarithmic: the geometric mean.
        let (s, ..) = summarize(&[10.0, 1000.0], &[f64::NAN; 2], &[f64::NAN; 2], true, None);
        assert_relative_eq!(s.value, 100.0, max_relative = 1e-12);
        assert_relative_eq!(s.upper, 900.0, max_relative = 1e-12);
        assert_relative_eq!(s.lower, 90.0, max_relative = 1e-12);
        // Zero and too wide intervals, infinite uncertainties.
        let (s, ..) = summarize(
            &[10.0, 20.0, 30.0],
            &[0.0, 15.0, 1.0],
            &[0.0, 1.0, f64::INFINITY],
            true,
            None,
        );
        assert_eq!(s.n, 2);
        assert!(s.value > 10.0 && s.value < 20.0);
        // A value without an interval among values with one has no weight
        // and is not counted.
        let (s, _, share) = summarize(
            &[1.0, 2.0, 3.0],
            &[0.1, f64::NAN, 0.1],
            &[0.1, f64::NAN, 0.1],
            false,
            None,
        );
        assert_eq!(s.n, 2);
        assert_relative_eq!(s.value, 2.0, max_relative = 1e-12);
        assert_eq!(share[1], 0.0);
        assert_relative_eq!(share[0] + share[2], 1.0, max_relative = 1e-12);
        let (s, ..) = summarize(&[1.0, 2.0], &[0.0, 0.0], &[0.0, 0.0], false, None);
        assert_relative_eq!(s.value, 1.5);
        // Nothing to average, or a logarithmic value at or below 0.
        assert!(summarize(&[], &[], &[], false, Some(1.5)).0.value.is_nan());
        let (s, ..) = summarize(&[-1.0], &[0.1], &[0.1], true, None);
        assert!(s.value.is_nan());
        assert_eq!(s.n, 0);
        // Intervals given only in part leave no weight: nothing averaged.
        let (s, _, share) = summarize(
            &[1.0, 2.0],
            &[0.1, f64::NAN],
            &[f64::NAN, f64::NAN],
            false,
            None,
        );
        assert!(s.value.is_nan());
        assert_eq!((s.n, share), (0, vec![0.0, 0.0]));
        // Widths so small that 1/W² overflows weigh as their ratios say.
        let (s, _, share) = summarize(
            &[1e-200, 2e-200],
            &[1e-210, 3e-210],
            &[1e-210, 3e-210],
            false,
            None,
        );
        assert_relative_eq!(s.value, 1.1e-200, epsilon = 0.0, max_relative = 1e-9);
        assert_eq!(s.n, 2);
        assert_relative_eq!(share[0], 0.9, max_relative = 1e-12);
        // Narrow intervals around ordinary values keep their ratio.
        let (s, ..) = summarize(
            &[1.0, 2.0],
            &[1e-210, 3e-210],
            &[1e-210, 3e-210],
            false,
            None,
        );
        assert_relative_eq!(s.value, 1.1, max_relative = 1e-12);
        // A weight that rounds to no share is not counted.
        let (s, _, share) = summarize(
            &[1.0, 2.0, 3.0, 4.0],
            &[0.5, 0.5, 0.5, 2.25e161],
            &[0.5, 0.5, 0.5, 2.25e161],
            false,
            None,
        );
        assert_eq!(share[3], 0.0);
        assert_eq!(s.n, 3);
        // Values far apart: the spread does not overflow.
        let (s, ..) = summarize(&[-1e154, 1e154], &[1e142; 2], &[1e142; 2], false, None);
        assert_relative_eq!(s.lower, 1e154, max_relative = 1e-12);
    }

    #[test]
    fn groups() {
        let v = Array1::from(vec![1.0, 2.0, 3.0, 5.0]);
        let e = Array1::from(vec![f64::NAN; 4]);
        let o = Array1::from(vec![0i64, 2, 2, 4]);
        let (s, out, _) =
            summarize_groups(v.view(), e.view(), e.view(), o.view(), false, Some(1.5)).unwrap();
        assert_eq!(s.len(), 3);
        assert_relative_eq!(s[0].value, 1.5);
        assert!(s[1].value.is_nan());
        assert_relative_eq!(s[2].value, 4.0);
        assert_eq!(out, vec![false; 4]);
        let bad = Array1::from(vec![0i64, 3]);
        assert!(summarize_groups(v.view(), e.view(), e.view(), bad.view(), false, None).is_err());
        assert!(
            summarize_groups(v.view(), e.view(), e.view(), o.view(), false, Some(-1.0)).is_err()
        );
        let short = Array1::from(vec![0.0]);
        assert!(summarize_groups(v.view(), short.view(), e.view(), o.view(), false, None).is_err());
        let back = Array1::from(vec![0i64, 3, 2, 4]);
        assert!(summarize_groups(v.view(), e.view(), e.view(), back.view(), false, None).is_err());
    }

    proptest! {
        #[test]
        fn average_within_range(v in proptest::collection::vec(-5.0f64..5.0, 1..20),
                                e in proptest::collection::vec(0.01f64..1.0, 20)) {
            let lo = &e[..v.len()];
            let (s, ..) = summarize(&v, lo, lo, false, None);
            let (min, max) = v.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
            prop_assert!(s.value >= min - 1e-9 && s.value <= max + 1e-9);
            let spread = if v.len() == 1 { s.lower.is_nan() } else { s.lower >= 0.0 };
            prop_assert!(spread);
        }
    }
}
