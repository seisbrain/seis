//! Polynomials in `exp(-i w)` (FIR filters): directly at any frequency, or
//! on a uniform grid with a chirp-z transform (Bluestein's algorithm) in
//! `O((m + n) log(m + n))` instead of `O(m n)`. Its chirp phases are
//! reduced to fractions of a turn in double-double arithmetic, so it is as
//! accurate as direct summation.

use std::f64::consts::PI;

use rustfft::FftPlanner;

use crate::model::C;

/// `sum_n taps[n] * exp(-i n w)` (Horner's scheme).
#[must_use]
pub fn at(taps: &[f64], w: f64) -> C {
    let zinv = C::new(w.cos(), -w.sin());
    taps.iter()
        .rev()
        .fold(C::new(0.0, 0.0), |acc, &t| acc * zinv + t)
}

/// Quotients `x / d` of [`frac_div`] stay below this, so that the
/// quotient's fractional part is still resolved to a fraction of its
/// rounding error.
pub const MAX_TURNS: f64 = (1u64 << 50) as f64;

/// The fractional part of `x / d` in [0, 1), for `x >= 0`, `d > 0` and a
/// quotient below [`MAX_TURNS`] (`x` an integer below 2^53), with the
/// rounding error of the quotient recovered exactly (an FMA gives the
/// exact remainder).
fn frac_div(x: f64, d: f64) -> f64 {
    let q = x / d;
    debug_assert!(q < MAX_TURNS, "{x} / {d} too large");
    let r = (-q).mul_add(d, x);
    // |r / d| is at most half a unit in the last place of q, so the sum
    // stays below 1; it is negative when q was rounded up to an integer.
    let f = (q - q.floor()) + r / d;
    if f < 0.0 { f + 1.0 } else { f }
}

/// Whether [`chirp`] evaluates `taps` taps at `m` frequencies of `period`
/// samples per turn exactly: its chirp phases stay below [`MAX_TURNS`],
/// and the period is below 2^53 samples (beyond, every frequency is 0 to
/// rounding, and doubling the period could overflow).
#[must_use]
pub fn chirp_exact(taps: usize, m: usize, period: f64) -> bool {
    let n = taps.max(m) as f64;
    period > 0.0
        && period < (1u64 << 53) as f64
        && n * n / (2.0 * period) < MAX_TURNS
        && (taps.max(m) as u64) < 1 << 26
}

/// `exp(-2 pi i t)`.
fn turns(t: f64) -> C {
    let (s, c) = (2.0 * PI * t).sin_cos();
    C::new(c, -s)
}

/// A length of at least `n` whose prime factors are 2, 3, 5 and 7 (fast
/// for rustfft).
fn fast_len(n: usize) -> usize {
    let mut best = n.next_power_of_two();
    let mut p7 = 1;
    while p7 < best {
        let mut p5 = p7;
        while p5 < best {
            let mut p3 = p5;
            while p3 < best {
                let mut p2 = p3;
                while p2 < n {
                    p2 *= 2;
                }
                best = best.min(p2);
                p3 *= 3;
            }
            p5 *= 5;
        }
        p7 *= 7;
    }
    best
}

/// `sum_n taps[n] * exp(-2 pi i n k / period)` for `k = 0..m`, by a
/// chirp-z transform; `period` (frequency samples per turn of `w`, any
/// positive real) is the input rate over the grid step.
#[must_use]
pub fn chirp(taps: &[f64], m: usize, period: f64) -> Vec<C> {
    let l = taps.len();
    if l == 0 || m == 0 {
        return vec![C::new(0.0, 0.0); m];
    }
    assert!(chirp_exact(l, m, period), "chirp phases beyond exact range");
    let d = 2.0 * period;
    // c[i] = exp(-pi i i^2 / period).
    let chirp_at = |i: usize| {
        let i = i as f64;
        turns(frac_div(i * i, d))
    };
    let c: Vec<C> = (0..l.max(m)).map(chirp_at).collect();
    let p = fast_len(l + m - 1);
    let mut planner = FftPlanner::<f64>::new();
    let forward = planner.plan_fft_forward(p);
    let inverse = planner.plan_fft_inverse(p);
    let mut a = vec![C::new(0.0, 0.0); p];
    for (n, (&t, cn)) in taps.iter().zip(&c).enumerate() {
        a[n] = cn * t;
    }
    let mut b = vec![C::new(0.0, 0.0); p];
    for i in 0..m {
        b[i] = c[i].conj();
    }
    for i in 1..l {
        b[p - i] = c[i].conj();
    }
    forward.process(&mut a);
    forward.process(&mut b);
    for (x, y) in a.iter_mut().zip(&b) {
        *x *= y;
    }
    inverse.process(&mut a);
    let scale = 1.0 / p as f64;
    (0..m).map(|k| c[k] * a[k] * scale).collect()
}

/// `exp(+2 pi i k s / period)` for `k = 0..m`: the rotation by
/// `exp(+i w_k s)` of a grid of `period` samples per turn, `2 s` an integer
/// (the centre of a symmetric filter).
#[must_use]
pub fn rotation(m: usize, twice_shift: usize, period: f64) -> Vec<C> {
    let d = 2.0 * period;
    (0..m)
        .map(|k| turns(frac_div((k * twice_shift) as f64, d)).conj())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct(taps: &[f64], m: usize, period: f64) -> Vec<C> {
        (0..m)
            .map(|k| at(taps, 2.0 * PI * k as f64 / period))
            .collect()
    }

    #[test]
    fn chirp_matches_direct() {
        let taps: Vec<f64> = (0..37)
            .map(|i| ((i * 7 % 11) as f64 - 5.0) / 13.0)
            .collect();
        for (m, period) in [
            (1, 10.0),
            (50, 98.0),
            (257, 512.0),
            (300, 1234.567),
            (40, 3.3),
        ] {
            let fast = chirp(&taps, m, period);
            let slow = direct(&taps, m, period);
            let scale: f64 = taps.iter().map(|t| t.abs()).sum();
            for (a, b) in fast.iter().zip(&slow) {
                assert!((a - b).norm() <= 1e-12 * scale, "{m} {period}: {a} {b}");
            }
        }
        assert!(chirp(&[], 3, 10.0).iter().all(|z| z.norm() == 0.0));
        assert!(chirp(&taps, 0, 10.0).is_empty());
    }

    #[test]
    fn rotation_is_exact() {
        let r = rotation(5, 3, 8.0);
        for (k, z) in r.iter().enumerate() {
            let w = 2.0 * PI * k as f64 / 8.0 * 1.5;
            assert!((z - C::new(w.cos(), w.sin())).norm() < 1e-15);
        }
    }

    #[test]
    fn exact_phase_reduction() {
        assert_eq!(frac_div(7.0, 2.0), 0.5);
        assert_eq!(frac_div(0.0, 3.0), 0.0);
        // A large quotient keeps the fraction exact: (2^50 + 1) / 4.
        let x = 2f64.powi(50) + 1.0;
        assert_eq!(frac_div(x, 4.0), 0.25);
        // 3 / 0.1 rounds up to 30: the remainder is negative.
        let f = frac_div(3.0, 0.1);
        assert!(f > 0.999_999_999_999_99 && f < 1.0, "{f}");
        assert!(chirp_exact(100, 1000, 10.0));
        assert!(!chirp_exact(100, 1 << 26, 1e9));
        assert!(!chirp_exact(100, 1 << 20, 1e-4));
        assert!(!chirp_exact(100, 1000, f64::NAN));
        assert!(!chirp_exact(100, 1000, f64::MAX));
        assert!(!chirp_exact(100, 1000, 0.0));
        let f = frac_div(1e15 + 3.0, 1e15 / 7.0);
        assert!((0.0..1.0).contains(&f));
        assert!(frac_div(3.0, 3.0) < 1.0);
    }

    #[test]
    fn fast_lengths() {
        assert_eq!(fast_len(1), 1);
        assert_eq!(fast_len(11), 12);
        assert_eq!(fast_len(1000), 1000);
        assert_eq!(fast_len(1001), 1008);
        assert_eq!(fast_len(360_400), 362_880);
        for n in 1..300 {
            let f = fast_len(n);
            assert!(f >= n);
            let mut r = f;
            for p in [2, 3, 5, 7] {
                while r.is_multiple_of(p) {
                    r /= p;
                }
            }
            assert_eq!(r, 1, "{n} -> {f}");
        }
    }
}
