//! Bessel functions J0 and J1 of a non-negative real argument, written from
//! their definitions (DLMF 10.2.2, the ascending series, below
//! [`SWITCH`], and DLMF 10.17.3, Hankel's asymptotic expansion, above it).
//! hspec96 uses the polynomial approximations of Abramowitz and Stegun
//! (9.4.1-9.4.6, about 1e-8); these are accurate to about 1e-11.

use std::f64::consts::PI;

/// The argument at which the series gives way to the asymptotic
/// expansion: the series loses about six digits to cancellation here and
/// the expansion's smallest term is about exp(-2x).
const SWITCH: f64 = 16.0;

/// J0(x) and J1(x) for x >= 0.
pub(crate) fn j0_j1(x: f64) -> (f64, f64) {
    assert!(x >= 0.0 && x.is_finite(), "Bessel argument {x}");
    if x < SWITCH {
        series(x)
    } else {
        (asymptotic(x, 0), asymptotic(x, 1))
    }
}

/// The ascending series sum_k (-1)^k (x/2)^(2k+n) / (k! (k+n)!).
fn series(x: f64) -> (f64, f64) {
    let y = -0.25 * x * x;
    let (mut t0, mut t1) = (1.0, 0.5 * x);
    let (mut s0, mut s1) = (t0, t1);
    let mut k = 1.0;
    loop {
        t0 *= y / (k * k);
        t1 *= y / (k * (k + 1.0));
        s0 += t0;
        s1 += t1;
        // |J| <= 1: stop on an absolute error (the terms fall factorially
        // once k > x/2).
        if t0.abs() < 1e-18 && t1.abs() < 1e-18 {
            return (s0, s1);
        }
        k += 1.0;
    }
}

/// Hankel's expansion sqrt(2/(pi x)) (P cos chi - Q sin chi), summed up to
/// its smallest term.
fn asymptotic(x: f64, n: u32) -> f64 {
    let mu = 4.0 * f64::from(n * n);
    let (mut p, mut q) = (1.0, 0.0);
    let mut term = 1.0;
    let mut prev = f64::INFINITY;
    // (the terms are smallest near k = 2x; for x >= SWITCH they reach 1e-17
    // or start to grow well before k = 64)
    for k in 1..64_u32 {
        let k = f64::from(k);
        let odd = 2.0 * k - 1.0;
        term *= (mu - odd * odd) / (k * 8.0 * x);
        if term.abs() >= prev || term == 0.0 {
            break;
        }
        prev = term.abs();
        // a_k(n)/x^k: k odd goes to Q, k even to P, with alternating signs.
        match k as u64 % 4 {
            1 => q += term,
            2 => p -= term,
            3 => q -= term,
            _ => p += term,
        }
        if prev < 1e-17 {
            break;
        }
    }
    let chi = x - (0.5 * f64::from(n) + 0.25) * PI;
    (2.0 / (PI * x)).sqrt() * (p * chi.cos() - q * chi.sin())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        // DLMF / Abramowitz and Stegun table 9.1 values.
        let cases = [
            (0.0, 1.0, 0.0),
            (1.0, 0.765_197_686_557_966_6, 0.440_050_585_744_933_5),
            (5.0, -0.177_596_771_314_338_3, -0.327_579_137_591_465_2),
            (10.0, -0.245_935_764_451_348_3, 0.043_472_746_168_861_44),
            (20.0, 0.167_024_664_340_583_1, 0.066_833_124_175_850_04),
            (100.0, 0.019_985_850_304_223_12, -0.077_145_352_014_112_16),
        ];
        for (x, e0, e1) in cases {
            let (j0, j1) = j0_j1(x);
            assert!((j0 - e0).abs() < 3e-11, "J0({x}) = {j0}, not {e0}");
            assert!((j1 - e1).abs() < 3e-11, "J1({x}) = {j1}, not {e1}");
        }
    }

    #[test]
    fn continuous_at_the_switch_and_wronskian_like_identity() {
        let below = series(SWITCH);
        let above = (asymptotic(SWITCH, 0), asymptotic(SWITCH, 1));
        // the series has lost about five digits to cancellation here
        assert!((below.0 - above.0).abs() < 3e-11);
        assert!((below.1 - above.1).abs() < 3e-11);
        assert!((above.0 - -0.174_899_073_983_629_2).abs() < 1e-13);
        assert!((above.1 - 0.090_397_175_661_304_23).abs() < 1e-13);
        // J0' = -J1, checked by central differences across both branches.
        for x in [3.0, 15.0, 17.0, 40.0] {
            let h = 1e-4;
            let d = (j0_j1(x + h).0 - j0_j1(x - h).0) / (2.0 * h);
            assert!((d + j0_j1(x).1).abs() < 1e-6);
        }
    }
}
