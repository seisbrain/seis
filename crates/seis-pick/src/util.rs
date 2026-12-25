//! Small numeric helpers.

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

/// Power of two that brings `max` (a largest |value|) into `[1, 2)` (as
/// near as the exponent range allows for subnormal maxima), or 1 for 0 or
/// a non-finite `max`. Multiplying by it is exact.
pub(crate) fn unit_scale(max: f64) -> f64 {
    if max == 0.0 || !max.is_finite() {
        1.0
    } else {
        2f64.powi((-max.log2().floor() as i32).clamp(-1022, 1023))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(unit_scale(0.0), 1.0);
        assert_eq!(unit_scale(3.0), 0.5);
        assert_eq!(unit_scale(1.0), 1.0);
        assert!(unit_scale(1e-300) * 1e-300 >= 1.0);
        assert_eq!(unit_scale(1e-310), 2f64.powi(1023));
        assert!((1e-310 * unit_scale(1e-310)).is_finite());
    }
}
