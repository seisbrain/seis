//! The STA/LTA functions (ObsPy ``obspy.signal.trigger``).
//!
//! Each function fills `out` (the length of the data) with one value per
//! sample. Window lengths are in samples. The data must be finite; any
//! sampling rate works, as nothing here depends on it.
//!
//! * [`classic`]: the classic STA/LTA of Allen (1978), the ratio of the
//!   mean squares over a short and a long window that both end at the
//!   sample (ObsPy ``classic_sta_lta``).
//! * [`recursive`]: the recursive STA/LTA (Withers et al., 1998), with
//!   exponentially decaying averages (ObsPy ``recursive_sta_lta``, C
//!   ``recstalta.c``).
//!
//! dasrust sums each window of [`classic`] from its own samples (`Stalta`),
//! so that a strong event leaves nothing behind.
//!
//! Neither depends on the scale of the data: data whose largest |value| is
//! outside `[2^-60, 2^60]` are first scaled by a power of two (exact), so
//! that the largest squares neither overflow nor underflow.

use crate::error::PickError;
use crate::util::{finite_safely_scaled, finite_scale};
use dasrust_core::kernels::detect::Stalta;
use std::borrow::Cow;

fn check_length(x: &[f64], out: &[f64]) -> Result<(), PickError> {
    if out.len() != x.len() {
        return Err(PickError::LengthMismatch {
            name: "out",
            got: out.len(),
            expected: x.len(),
        });
    }
    Ok(())
}

/// `x` checked, and safely scaled ([`crate::util::finite_safely_scaled`]),
/// in one pass over the data.
fn checked<'a>(x: &'a [f64], out: &[f64]) -> Result<Cow<'a, [f64]>, PickError> {
    check_length(x, out)?;
    finite_safely_scaled("data", x)
}

fn window(name: &'static str, n: usize) -> Result<usize, PickError> {
    if n == 0 {
        return Err(PickError::param(name, "must be at least 1 sample"));
    }
    Ok(n)
}

/// `num / den`, or 0 where `den` is not positive (all-zero data, where
/// ObsPy's C code divides 0 by 0).
fn ratio(num: f64, den: f64) -> f64 {
    if den > 0.0 { num / den } else { 0.0 }
}

/// Classic STA/LTA: `out[i]` is the mean of `x²` over the `nsta` samples
/// ending at `i` divided by its mean over the `nlta` samples ending at `i`,
/// for `i >= nlta - 1`, and 0 before. Each window is summed from its own
/// samples, so the ratios after a strong event are right, where ObsPy's
/// running sums keep the event's rounding (see `PORTING.md`). Data shorter
/// than `nlta` give zeros (ObsPy raises), and so does a long window that is
/// zero, or so small that the ratio overflows.
pub fn classic(x: &[f64], nsta: usize, nlta: usize, out: &mut [f64]) -> Result<(), PickError> {
    let x = &*checked(x, out)?;
    window("nsta", nsta)?;
    window("nlta", nlta)?;
    if nsta > nlta {
        return Err(PickError::param(
            "nsta",
            format!("must not exceed nlta ({nlta}), got {nsta}"),
        ));
    }
    let windows = Stalta {
        short: nsta,
        long: nlta,
        scale: None,
    };
    if windows.of_squares(x, out) {
        out.iter_mut()
            .for_each(|v| *v = if v.is_finite() { *v } else { 0.0 });
    } else {
        out.fill(0.0);
    }
    Ok(())
}

/// Recursive STA/LTA: `sta = x²/nsta + (1 - 1/nsta) sta` and likewise
/// `lta`, from sample 1 on (as ObsPy), `out[i] = sta / lta`; the first
/// `nlta` samples (all, for shorter data) are 0. Here `x` is the data less
/// `level`, without a copy of them.
pub fn recursive(
    x: &[f64],
    level: f64,
    nsta: usize,
    nlta: usize,
    out: &mut [f64],
) -> Result<(), PickError> {
    check_length(x, out)?;
    let k = finite_scale("data", x, level)?;
    window("nsta", nsta)?;
    window("nlta", nlta)?;
    let csta = 1.0 / nsta as f64;
    let clta = 1.0 / nlta as f64;
    let (mut sta, mut lta) = (0.0, 0.0);
    for i in 1..x.len() {
        let v = (x[i] - level) * k;
        let x2 = v * v;
        sta = csta * x2 + (1.0 - csta) * sta;
        lta = clta * x2 + (1.0 - clta) * lta;
        out[i] = ratio(sta, lta);
    }
    let zero = nlta.min(x.len());
    out[..zero].fill(0.0);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// [`recursive`] with a level of 0, as [`classic`] is called.
    fn recursive_of_all(x: &[f64], s: usize, l: usize, out: &mut [f64]) -> Result<(), PickError> {
        recursive(x, 0.0, s, l, out)
    }

    fn noise(n: usize, seed: u64) -> Vec<f64> {
        // A small deterministic generator (no dependency).
        let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
            })
            .collect()
    }

    fn run(f: impl Fn(&[f64], &mut [f64]) -> Result<(), PickError>, x: &[f64]) -> Vec<f64> {
        let mut out = vec![f64::NAN; x.len()];
        f(x, &mut out).unwrap();
        out
    }

    /// Mean of `x²` over `x[a..b]` (direct).
    fn ms(x: &[f64], a: usize, b: usize) -> f64 {
        x[a..b].iter().map(|v| v * v).sum::<f64>() / (b - a) as f64
    }

    #[test]
    fn classic_is_a_ratio_of_window_means() {
        let x = noise(500, 1);
        let out = run(|x, o| classic(x, 10, 100, o), &x);
        assert!(out[..99].iter().all(|&v| v == 0.0));
        for i in [99, 100, 250, 499] {
            let want = ms(&x, i + 1 - 10, i + 1) / ms(&x, i + 1 - 100, i + 1);
            assert!((out[i] - want).abs() < 1e-12 * want, "{i}");
        }
        // Zeros after data, such as a filled gap: 0, not the rounding left
        // in running sums (0.1 + 0.2 - 0.1 - 0.2 is not 0).
        let mut gap = x.clone();
        gap[200..].fill(0.0);
        assert!(
            run(|x, o| classic(x, 10, 100, o), &gap)[210..]
                .iter()
                .all(|&v| v == 0.0)
        );
        // Shorter than the long window: zeros; zero data: zeros, not NaN.
        assert!(
            run(|x, o| classic(x, 10, 100, o), &x[..50])
                .iter()
                .all(|&v| v == 0.0)
        );
        assert!(
            run(|x, o| classic(x, 2, 4, o), &[0.0; 9])
                .iter()
                .all(|&v| v == 0.0)
        );
    }

    #[test]
    fn recursive_matches_its_recursion() {
        let x = noise(300, 2);
        let out = run(|x, o| recursive(x, 0.0, 5, 50, o), &x);
        let (mut sta, mut lta) = (0.0, 0.0);
        for i in 1..300 {
            sta += (x[i] * x[i] - sta) / 5.0;
            lta += (x[i] * x[i] - lta) / 50.0;
            if i >= 50 {
                assert!((out[i] - sta / lta).abs() < 1e-12 * out[i]);
            }
        }
        assert!(out[..50].iter().all(|&v| v == 0.0));
        // A long window beyond the data: all zero (ObsPy leaves the first
        // sample unset).
        assert!(
            run(|x, o| recursive(x, 0.0, 5, 500, o), &x)
                .iter()
                .all(|&v| v == 0.0)
        );
        assert!(
            run(|x, o| recursive(x, 0.0, 5, 50, o), &[0.0; 80])
                .iter()
                .all(|&v| v == 0.0)
        );
    }

    #[test]
    fn recursive_takes_the_level_off_on_the_fly() {
        for (shift, scale) in [(0.3, 1.0), (-7.0, 1e-200), (2.5, 1e200)] {
            let x: Vec<f64> = noise(700, 9).iter().map(|v| (v + shift) * scale).collect();
            let level = seis_core::stats::median(&x);
            let less: Vec<f64> = x.iter().map(|v| v - level).collect();
            assert_eq!(
                run(|x, o| recursive(x, level, 5, 50, o), &x),
                run(|x, o| recursive(x, 0.0, 5, 50, o), &less)
            );
        }
        // The last value less the median is too large.
        let far = crate::Characteristic::Recursive { sta: 0.1, lta: 1.0 };
        let e = far.of(&[-1e308, -1e308, 1e308], 100.0).unwrap_err();
        assert!(matches!(e, PickError::NonFinite { index: 2, .. }));
    }

    #[test]
    fn huge_and_tiny_data_are_scaled() {
        let x: Vec<f64> = (0..400)
            .map(|i| ((i * 7919) % 211) as f64 - 105.0)
            .collect();
        type F = fn(&[f64], &mut [f64]) -> Result<(), PickError>;
        let fs: [F; 2] = [
            |x, o| classic(x, 5, 50, o),
            |x, o| recursive(x, 0.0, 5, 50, o),
        ];
        for f in fs {
            let mut want = vec![0.0; x.len()];
            f(&x, &mut want).unwrap();
            for k in [-1000, -900, 900, 1000] {
                let y: Vec<f64> = x.iter().map(|v| v * 2f64.powi(k)).collect();
                let mut got = vec![0.0; x.len()];
                f(&y, &mut got).unwrap();
                assert_eq!(got, want, "{k}");
            }
        }
    }

    /// The classic STA/LTA with each window summed on its own, for data
    /// that need no scaling.
    fn classic_by_window(x: &[f64], nsta: usize, nlta: usize) -> Vec<f64> {
        let at = |i: usize| match i + 1 < nlta {
            true => 0.0,
            false => ratio(ms(x, i + 1 - nsta, i + 1), ms(x, i + 1 - nlta, i + 1)),
        };
        (0..x.len()).map(at).collect()
    }

    /// Asserts that `got` is `want` within half an epsilon a sample of both
    /// windows, the rounding of sums of squares that only add up.
    fn assert_rounds_to(got: &[f64], want: &[f64], nsta: usize, nlta: usize) {
        let tolerance = (nsta + nlta + 8) as f64 * f64::EPSILON;
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= tolerance * w, "{i}: {g} {w}");
        }
    }

    #[test]
    fn ratios_are_those_of_their_windows_whatever_came_before() {
        // Noise, then an event 1e6 times as strong, then quieter noise,
        // whose ratios ObsPy's running sums lose altogether.
        let mut event = noise(12_000, 8);
        event[3000..5000].iter_mut().for_each(|v| *v *= 1e6);
        event[5000..].iter_mut().for_each(|v| *v *= 1e-3);
        for n in [
            0, 1, 49, 50, 51, 52, 53, 999, 1000, 1150, 1151, 4097, 12_000,
        ] {
            for x in [&noise(n, n as u64)[..], &event[..n]] {
                for (nsta, nlta) in [(1, 1), (5, 50), (50, 50), (100, 1000)] {
                    let got = run(|x, o| classic(x, nsta, nlta, o), x);
                    let want = classic_by_window(x, nsta, nlta);
                    assert_rounds_to(&got, &want, nsta, nlta);
                }
            }
        }
    }

    #[test]
    fn classic_finds_bad_data_anywhere() {
        for n in [3, 60, 5000, 9000] {
            for at in [0, 10.min(n - 1), n / 2, n - 1] {
                for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    let mut x = noise(n, 3);
                    x[at] = bad;
                    let mut o = vec![0.0; n];
                    let index = at;
                    let error = Err(PickError::NonFinite {
                        name: "data",
                        index,
                    });
                    assert_eq!(classic(&x, 5, 50, &mut o), error);
                    // (bad data are reported before bad windows)
                    assert_eq!(classic(&x, 0, 50, &mut o), error);
                }
            }
        }
        // A late value whose square overflows unscaled: finite ratios.
        let mut x = noise(9000, 5);
        x[8500] = 1e200;
        assert!(classic_by_window(&x, 5, 50)[8500].is_nan());
        let k = 2f64.powi(-(1e200f64.log2().floor() as i32));
        let scaled: Vec<f64> = x.iter().map(|v| v * k).collect();
        let got = run(|x, o| classic(x, 5, 50, o), &x);
        assert!(got.iter().all(|v| v.is_finite()) && got[8500] > 1.0);
        assert_rounds_to(&got, &classic_by_window(&scaled, 5, 50), 5, 50);
    }

    #[test]
    fn validation() {
        let x = [1.0, 2.0, f64::NAN];
        let mut o = [0.0; 3];
        assert!(matches!(
            classic(&x, 1, 2, &mut o),
            Err(PickError::NonFinite { index: 2, .. })
        ));
        let x = [1.0; 3];
        assert!(classic(&x, 0, 2, &mut o).is_err());
        assert!(classic(&x, 3, 2, &mut o).is_err());
        assert!(recursive(&x, 0.0, 1, 0, &mut o).is_err());
        assert!(classic(&x, 1, usize::MAX, &mut o).is_ok() && o == [0.0; 3]);
        assert!(classic(&x, usize::MAX, usize::MAX, &mut o).is_ok() && o == [0.0; 3]);
        assert!(matches!(
            classic(&x, 1, 2, &mut [0.0; 2]),
            Err(PickError::LengthMismatch { .. })
        ));
    }

    proptest! {
        #[test]
        fn ratios_are_finite_and_not_negative(
            x in prop::collection::vec(-1e6f64..1e6, 0..300),
            nsta in 1usize..20,
            extra in 0usize..40,
        ) {
            let nlta = nsta + extra;
            let mut o = vec![0.0; x.len()];
            for f in [classic, recursive_of_all] {
                f(&x, nsta, nlta, &mut o).unwrap();
                prop_assert!(o.iter().all(|v| v.is_finite() && *v >= 0.0));
            }
        }

        #[test]
        fn ratios_do_not_depend_on_the_scale(
            x in prop::collection::vec(-1e3f64..1e3, 50..200),
            k in -20i32..20,
        ) {
            let s = 2f64.powi(k);
            let y: Vec<f64> = x.iter().map(|v| v * s).collect();
            let (mut a, mut b) = (vec![0.0; x.len()], vec![0.0; x.len()]);
            for f in [classic, recursive_of_all] {
                f(&x, 3, 30, &mut a).unwrap();
                f(&y, 3, 30, &mut b).unwrap();
                prop_assert_eq!(&a, &b);
            }
        }
    }
}
