//! Small numeric helpers.

use std::borrow::Cow;

use crate::error::PickError;

/// Sums of `src` over each window of `w` samples: `out[s]` is the sum of
/// `src[s .. s + w]`, for `s` in `0 ..= n - w` (empty when `w` is 0 or
/// longer than `src`). A running sum, recomputed exactly every `w`
/// windows, so that rounding does not accumulate over long data while the
/// cost stays linear.
pub(crate) fn window_sums(src: &[f64], w: usize) -> Vec<f64> {
    let n = src.len();
    if w == 0 || w > n {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n - w + 1);
    let mut s = 0.0;
    for start in 0..=n - w {
        if start % w == 0 {
            s = src[start..start + w].iter().sum();
        } else {
            s += src[start + w - 1] - src[start - 1];
        }
        out.push(s);
    }
    out
}

/// The largest |value| of `x` less `level` (0 for no data; NaN ignored, as
/// by `f64::max`) and whether every value is finite, in one pass of eight
/// lanes that the compiler vectorizes (`f64::max` alone is a chain of
/// dependent operations).
fn scan(x: &[f64], level: f64) -> (f64, bool) {
    let mut lanes = [0.0f64; 8];
    let mut finite = [true; 8];
    let (blocks, rest) = x.as_chunks::<8>();
    for block in blocks {
        for ((m, f), v) in lanes.iter_mut().zip(&mut finite).zip(block) {
            let a = (v - level).abs();
            // (false for NaN: NaN is ignored, as by f64::max)
            *m = if a > *m { a } else { *m };
            *f &= a <= f64::MAX;
        }
    }
    let mut max = lanes.iter().fold(0.0f64, |m, &v| m.max(v));
    let mut all_finite = finite.iter().all(|&f| f);
    for v in rest {
        max = max.max((v - level).abs());
        all_finite &= (v - level).is_finite();
    }
    (max, all_finite)
}

/// The largest |value| of `x` ([`scan`]).
pub(crate) fn largest(x: &[f64]) -> f64 {
    scan(x, 0.0).0
}

/// Power of two that brings `max` (a largest |value|) into `[1, 2)` (as
/// near as the exponent range allows for subnormal maxima), or 1 for 0 or
/// a non-finite `max`. Multiplying by it is exact.
fn unit_scale_of(max: f64) -> f64 {
    if max == 0.0 || !max.is_finite() {
        1.0
    } else {
        2f64.powi((-max.log2().floor() as i32).clamp(-1022, 1023))
    }
}

/// [`unit_scale_of`] the largest |value| of `x`, or 1 for all-zero or
/// non-finite data.
pub(crate) fn unit_scale(x: &[f64]) -> f64 {
    unit_scale_of(largest(x))
}

/// [`unit_scale_of`] `max` when it is outside `[2^-60, 2^60]`, else 1:
/// data in that range are used unchanged, and squares and sums of data
/// outside it neither overflow nor underflow.
fn safe_scale_of(max: f64) -> f64 {
    if max == 0.0 || (2f64.powi(-60)..=2f64.powi(60)).contains(&max) {
        1.0
    } else {
        unit_scale_of(max)
    }
}

/// [`safe_scale_of`] the largest |value| of `x`.
pub(crate) fn safe_scale(x: &[f64]) -> f64 {
    safe_scale_of(largest(x))
}

/// `x` times `k`, borrowed when that is 1.
fn scaled_by(x: &[f64], k: f64) -> Cow<'_, [f64]> {
    if k == 1.0 {
        Cow::Borrowed(x)
    } else {
        Cow::Owned(x.iter().map(|v| v * k).collect())
    }
}

/// [`safe_scale`] of `x` less `level`, checked finite, in one pass over
/// finite data. For functions that do not depend on the scale of the data.
pub(crate) fn finite_scale(name: &'static str, x: &[f64], level: f64) -> Result<f64, PickError> {
    let (max, finite) = scan(x, level);
    if !finite {
        let index = x.iter().position(|v| !(v - level).is_finite());
        let index = index.expect("scan found a value that is not finite");
        return Err(PickError::NonFinite { name, index });
    }
    Ok(safe_scale_of(max))
}

/// `x` multiplied by its [`finite_scale`] (borrowed when that is 1).
pub(crate) fn finite_safely_scaled<'a>(
    name: &'static str,
    x: &'a [f64],
) -> Result<Cow<'a, [f64]>, PickError> {
    Ok(scaled_by(x, finite_scale(name, x, 0.0)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::check_finite;

    #[test]
    fn scales() {
        assert_eq!(unit_scale(&[1e-310]), 2f64.powi(1023));
        assert!((1e-310 * unit_scale(&[1e-310])).is_finite());
        assert_eq!(safe_scale(&[3.0, -1e100]), 2f64.powi(-332));
        assert_eq!(safe_scale(&[0.0, 0.0]), 1.0);
        assert_eq!(safe_scale(&[2f64.powi(60)]), 1.0);
        assert_eq!(safe_scale(&[2f64.powi(61)]), 2f64.powi(-61));
        let scaled = |x| finite_safely_scaled("x", x).unwrap();
        assert!(matches!(scaled(&[1.0]), Cow::Borrowed(_)));
        assert_eq!(&*scaled(&[1e300]), &[1e300 * 2f64.powi(-996)]);
        assert_eq!(&*scaled(&[3.0; 11]), &[3.0; 11]);
        // Less a level, from which a finite value can be too far.
        assert_eq!(finite_scale("x", &[7.0, 7.5], 7.0), Ok(1.0));
        assert_eq!(finite_scale("x", &[1e300, 0.0], 1e300), Ok(2f64.powi(-996)));
        let e = finite_scale("x", &[0.0, 1e308], -1e308).unwrap_err();
        assert!(matches!(e, PickError::NonFinite { index: 1, .. }));
        // Non-finite data: the error of check_finite, wherever the value is.
        for n in [1, 7, 8, 9, 300, 1000] {
            for at in [0, n / 2, n - 1] {
                for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    let mut x = vec![1.0; n];
                    x[at] = bad;
                    let e = finite_safely_scaled("x", &x).unwrap_err();
                    assert_eq!(e, check_finite("x", &x).unwrap_err());
                    assert!(matches!(e, PickError::NonFinite { index, .. } if index == at));
                }
            }
        }
    }

    #[test]
    fn window_sums_are_exact() {
        let x: Vec<f64> = (0..100).map(|i| ((i * 37) % 11) as f64 - 5.0).collect();
        for w in [1, 3, 10, 100] {
            let s = window_sums(&x, w);
            assert_eq!(s.len(), 101 - w);
            for (k, v) in s.iter().enumerate() {
                assert_eq!(*v, x[k..k + w].iter().sum::<f64>());
            }
        }
        assert!(window_sums(&x, 0).is_empty());
        assert!(window_sums(&x, 101).is_empty());
    }

    #[test]
    fn unit_scales() {
        assert_eq!(unit_scale(&[]), 1.0);
        assert_eq!(unit_scale(&[0.0]), 1.0);
        assert_eq!(unit_scale(&[-3.0]), 0.5);
        assert_eq!(unit_scale(&[0.25, 1.0]), 1.0);
        assert!(unit_scale(&[1e-300]) * 1e-300 >= 1.0);
    }
}
