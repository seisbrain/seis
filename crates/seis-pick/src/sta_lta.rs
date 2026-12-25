//! Energy-ratio characteristic functions (ObsPy ``obspy.signal.trigger``).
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
//! * [`delayed`]: the delayed STA/LTA (Withers et al., 1998), whose long
//!   window ends just before the short one starts (not what ObsPy's
//!   ``delayed_sta_lta`` gives, which has a sign error; see
//!   ``PORTING.md``).
//! * [`carl`]: Earthworm's carlSTAtrig (Johnson et al., 1995), as ObsPy's
//!   ``carl_sta_trig``.
//! * [`z_detect`]: the Z-detector (Swindell & Snell, 1977), as ObsPy's
//!   ``z_detect``.
//!
//! dasrust sums each window of [`classic`] and [`delayed`] from its own
//! samples (`Stalta`), so that a strong event leaves nothing behind.
//!
//! All but [`carl`] do not depend on the scale of the data: data whose
//! largest |value| is outside `[2^-60, 2^60]` are first scaled by a power
//! of two (exact), so that the largest squares neither overflow nor
//! underflow.

use crate::error::{PickError, check_finite};
use crate::util::{finite_safely_scaled, finite_scale, window_sums};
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

fn check(x: &[f64], out: &[f64]) -> Result<(), PickError> {
    check_length(x, out)?;
    check_finite("data", x)
}

/// `x` checked as by [`check`], and safely scaled
/// ([`crate::util::finite_safely_scaled`]), in one pass over the data.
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

fn short_long(nsta: usize, nlta: usize) -> Result<(), PickError> {
    window("nsta", nsta)?;
    window("nlta", nlta)?;
    if nsta > nlta {
        return Err(PickError::param(
            "nsta",
            format!("must not exceed nlta ({nlta}), got {nsta}"),
        ));
    }
    Ok(())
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
/// than `nlta` give zeros (ObsPy raises).
pub fn classic(x: &[f64], nsta: usize, nlta: usize, out: &mut [f64]) -> Result<(), PickError> {
    let x = &*checked(x, out)?;
    short_long(nsta, nlta)?;
    mean_square_ratio(x, x, nsta, nlta, out);
    Ok(())
}

/// The ratio of the mean squares over the `nsta` samples of `short` and the
/// `nlta` of `long` that end at each sample, two slices as long as `out`; 0
/// before the windows are full, and where those of `long` are zero, or so
/// small that the ratio overflows.
fn mean_square_ratio(short: &[f64], long: &[f64], nsta: usize, nlta: usize, out: &mut [f64]) {
    let windows = Stalta {
        short: nsta,
        long: nlta,
        scale: None,
    };
    if windows.of_squares_apart(short, long, out) {
        out.iter_mut()
            .for_each(|v| *v = if v.is_finite() { *v } else { 0.0 });
    } else {
        out.fill(0.0);
    }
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

/// Delayed STA/LTA (Withers et al., 1998): `out[i]` is the mean of `x²` over
/// the `nsta` samples ending at `i` divided by its mean over the `nlta`
/// samples ending at `i - nsta - 1`; the first `nsta + nlta + 50` samples
/// are 0 (as ObsPy, whose ratios are others: it adds the sample that leaves
/// a window, see `PORTING.md`). Each window is summed from its own samples,
/// as in [`classic`].
pub fn delayed(x: &[f64], nsta: usize, nlta: usize, out: &mut [f64]) -> Result<(), PickError> {
    let x = &*checked(x, out)?;
    short_long(nsta, nlta)?;
    let delay = nsta.saturating_add(1).min(x.len());
    mean_square_ratio(
        &x[delay..],
        &x[..x.len() - delay],
        nsta,
        nlta,
        &mut out[delay..],
    );
    let warm = nsta.saturating_add(nlta).saturating_add(50);
    out[..warm.min(x.len())].fill(0.0);
    Ok(())
}

/// `out[t]` = the sum of `src[t - w .. t]` for `t >= w`, else 0
/// ([`window_sums`]).
fn lagged_sum(src: &[f64], w: usize, out: &mut [f64]) {
    let n = src.len();
    out[..w.min(n)].fill(0.0);
    for (t, s) in (w..n).zip(window_sums(src, w)) {
        out[t] = s;
    }
}

/// Earthworm's carlSTAtrig characteristic function as ObsPy defines it:
/// `eta = star - ratio * ltar - |sta - lta| - quiet`, where `sta` is the
/// mean of the `nsta` samples before each sample, `lta` the mean of `sta`
/// over the `nlta` samples before (delayed by one more sample, as ObsPy),
/// `star` the mean of `|x - lta|` over `nsta` samples and `ltar` the mean
/// of `star` over `nlta` samples. The first `nlta` samples (all, for data
/// not longer than `nlta`) are -1.
pub fn carl(
    x: &[f64],
    nsta: usize,
    nlta: usize,
    ratio: f64,
    quiet: f64,
    out: &mut [f64],
) -> Result<(), PickError> {
    check(x, out)?;
    short_long(nsta, nlta)?;
    crate::error::finite("ratio", ratio)?;
    crate::error::finite("quiet", quiet)?;
    let n = x.len();
    if n <= nlta {
        out.fill(-1.0);
        return Ok(());
    }
    let (fsta, flta) = (nsta as f64, nlta as f64);
    let mut sta = vec![0.0; n];
    lagged_sum(x, nsta, &mut sta);
    sta.iter_mut().for_each(|v| *v /= fsta);
    let mut lta = vec![0.0; n];
    lagged_sum(&sta, nlta, &mut lta);
    // ObsPy shifts the LTA by one more sample.
    lta.rotate_right(1);
    lta[0] = 0.0;
    lta.iter_mut().for_each(|v| *v /= flta);
    let dev: Vec<f64> = x.iter().zip(&lta).map(|(a, l)| (a - l).abs()).collect();
    let mut star = vec![0.0; n];
    lagged_sum(&dev, nsta, &mut star);
    star.iter_mut().for_each(|v| *v /= fsta);
    lagged_sum(&star, nlta, out);
    for t in 0..n {
        let ltar = out[t] / flta;
        out[t] = if t < nlta {
            -1.0
        } else {
            star[t] - ratio * ltar - (sta[t] - lta[t]).abs() - quiet
        };
    }
    Ok(())
}

/// Z-detector: the sum of `x²` over the `nsta` samples before each sample
/// (0 for the first `nsta`), standardized by its mean and (population)
/// standard deviation over the whole trace; all 0 when that deviation is 0
/// (ObsPy divides by it).
pub fn z_detect(x: &[f64], nsta: usize, out: &mut [f64]) -> Result<(), PickError> {
    let x = &*checked(x, out)?;
    window("nsta", nsta)?;
    let n = x.len();
    if n == 0 {
        return Ok(());
    }
    let sq: Vec<f64> = x.iter().map(|v| v * v).collect();
    lagged_sum(&sq, nsta, out);
    let mean = out.iter().sum::<f64>() / n as f64;
    let var = out.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n as f64;
    let std = var.sqrt();
    for v in out.iter_mut() {
        *v = if std > 0.0 { (*v - mean) / std } else { 0.0 };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    /// [`recursive`] with a level of 0, as the others are called.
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
    fn delayed_is_a_ratio_of_disjoint_window_means() {
        let x = noise(400, 3);
        let out = run(|x, o| delayed(x, 10, 100, o), &x);
        assert!(out[..160].iter().all(|&v| v == 0.0));
        for i in [160, 300, 399] {
            let want = ms(&x, i + 1 - 10, i + 1) / ms(&x, i - 10 - 100, i - 10);
            assert!(
                (out[i] - want).abs() < 1e-9 * want,
                "{i}: {} {want}",
                out[i]
            );
        }
        // Data that resume after a gap of zeros: 0 while the long window is
        // zero, not infinity.
        let mut gap = [0.0; 53];
        gap[52] = 1.0;
        assert_eq!(run(|x, o| delayed(x, 1, 1, o), &gap)[52], 0.0);
        // Stationary noise gives ratios near 1 (ObsPy's sign error gives
        // nlta / nsta, see PORTING.md).
        let x = noise(20000, 4);
        let out = run(|x, o| delayed(x, 50, 500, o), &x);
        let mean = out[600..].iter().sum::<f64>() / (out.len() - 600) as f64;
        assert!((mean - 1.0).abs() < 0.1, "{mean}");
        assert!(
            run(|x, o| delayed(x, 5, 50, o), &[0.0; 200])
                .iter()
                .all(|&v| v == 0.0)
        );
    }

    #[test]
    fn lagged_sums_are_exact_window_sums() {
        let x = noise(1000, 5);
        let mut out = vec![0.0; 1000];
        lagged_sum(&x, 7, &mut out);
        for t in 7..1000 {
            let want: f64 = x[t - 7..t].iter().sum();
            assert!((out[t] - want).abs() < 1e-12, "{t}");
        }
        assert!(out[..7].iter().all(|&v| v == 0.0));
        let mut short = vec![1.0; 3];
        lagged_sum(&x[..3], 7, &mut short);
        assert_eq!(short, [0.0; 3]);
    }

    #[test]
    fn carl_follows_its_definition() {
        let x = noise(300, 6);
        let (ns, nl) = (5, 20);
        let out = run(|x, o| carl(x, ns, nl, 0.8, 0.5, o), &x);
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let sta: Vec<f64> = (0..300)
            .map(|t| if t >= ns { mean(&x[t - ns..t]) } else { 0.0 })
            .collect();
        let pre: Vec<f64> = (0..300)
            .map(|t| if t >= nl { mean(&sta[t - nl..t]) } else { 0.0 })
            .collect();
        let lta: Vec<f64> = (0..300)
            .map(|t| if t > 0 { pre[t - 1] } else { 0.0 })
            .collect();
        let dev: Vec<f64> = (0..300).map(|t| (x[t] - lta[t]).abs()).collect();
        let star: Vec<f64> = (0..300)
            .map(|t| if t >= ns { mean(&dev[t - ns..t]) } else { 0.0 })
            .collect();
        for t in nl..300 {
            let ltar = mean(&star[t - nl..t]);
            let want = star[t] - 0.8 * ltar - (sta[t] - lta[t]).abs() - 0.5;
            assert!((out[t] - want).abs() < 1e-12, "{t}");
        }
        assert!(out[..nl].iter().all(|&v| v == -1.0));
        assert!(
            run(|x, o| carl(x, 2, 30, 1.0, 1.0, o), &x[..30])
                .iter()
                .all(|&v| v == -1.0)
        );
        let mut o = vec![0.0; 300];
        assert!(carl(&x, 5, 20, f64::NAN, 0.0, &mut o).is_err());
        assert!(carl(&x, 5, 20, 0.0, f64::INFINITY, &mut o).is_err());
    }

    #[test]
    fn z_detect_standardizes_the_short_term_energy() {
        let x = noise(200, 7);
        let out = run(|x, o| z_detect(x, 10, o), &x);
        let mean = out.iter().sum::<f64>() / 200.0;
        let var = out.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 200.0;
        assert!(mean.abs() < 1e-12 && (var - 1.0).abs() < 1e-12);
        assert!(
            run(|x, o| z_detect(x, 10, o), &[1.0; 5])
                .iter()
                .all(|&v| v == 0.0)
        );
        assert!(run(|x, o| z_detect(x, 10, o), &[]).is_empty());
    }

    #[test]
    fn huge_and_tiny_data_are_scaled() {
        let x: Vec<f64> = (0..400)
            .map(|i| ((i * 7919) % 211) as f64 - 105.0)
            .collect();
        type F = fn(&[f64], &mut [f64]) -> Result<(), PickError>;
        let fs: [F; 4] = [
            |x, o| classic(x, 5, 50, o),
            |x, o| recursive(x, 0.0, 5, 50, o),
            |x, o| delayed(x, 5, 50, o),
            |x, o| z_detect(x, 5, o),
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

    /// The delayed STA/LTA, likewise.
    fn delayed_by_window(x: &[f64], nsta: usize, nlta: usize) -> Vec<f64> {
        let at = |i: usize| match i < nsta + nlta + 50 {
            true => 0.0,
            false => ratio(ms(x, i + 1 - nsta, i + 1), ms(x, i - nsta - nlta, i - nsta)),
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
                    let got = run(|x, o| delayed(x, nsta, nlta, o), x);
                    let want = delayed_by_window(x, nsta, nlta);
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
        assert!(delayed(&x, 0, 1, &mut o).is_err());
        assert!(delayed(&x, 3, 2, &mut o).is_err());
        for f in [classic, delayed] {
            assert!(f(&x, 1, usize::MAX, &mut o).is_ok() && o == [0.0; 3]);
            assert!(f(&x, usize::MAX, usize::MAX, &mut o).is_ok() && o == [0.0; 3]);
        }
        assert!(z_detect(&x, 0, &mut o).is_err());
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
            for f in [classic, recursive_of_all, delayed] {
                f(&x, nsta, nlta, &mut o).unwrap();
                prop_assert!(o.iter().all(|v| v.is_finite() && *v >= 0.0));
            }
            carl(&x, nsta, nlta, 0.8, 0.8, &mut o).unwrap();
            prop_assert!(o.iter().all(|v| v.is_finite()));
            z_detect(&x, nsta, &mut o).unwrap();
            prop_assert!(o.iter().all(|v| v.is_finite()));
        }

        #[test]
        fn ratios_do_not_depend_on_the_scale(
            x in prop::collection::vec(-1e3f64..1e3, 50..200),
            k in -20i32..20,
        ) {
            let s = 2f64.powi(k);
            let y: Vec<f64> = x.iter().map(|v| v * s).collect();
            let (mut a, mut b) = (vec![0.0; x.len()], vec![0.0; x.len()]);
            for f in [classic, recursive_of_all, delayed] {
                f(&x, 3, 30, &mut a).unwrap();
                f(&y, 3, 30, &mut b).unwrap();
                prop_assert_eq!(&a, &b);
            }
        }
    }
}
