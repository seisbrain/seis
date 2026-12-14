//! Energy-ratio characteristic functions (ObsPy ``obspy.signal.trigger``).
//!
//! Each function fills `out` (the length of the data) with one value per
//! sample. Window lengths are in samples. The data must be finite; any
//! sampling rate works, as nothing here depends on it.
//!
//! * [`classic`]: the classic STA/LTA of Allen (1978), the ratio of the
//!   mean squares over a short and a long window that both end at the
//!   sample (ObsPy ``classic_sta_lta``, C ``stalta.c``).
//! * [`recursive`]: the recursive STA/LTA (Withers et al., 1998), with
//!   exponentially decaying averages (ObsPy ``recursive_sta_lta``, C
//!   ``recstalta.c``).
//! * [`delayed`]: the delayed STA/LTA (Withers et al., 1998), whose long
//!   window ends just before the short one starts (ObsPy
//!   ``delayed_sta_lta``, with its sign error fixed; see ``PORTING.md``).
//! * [`carl`]: Earthworm's carlSTAtrig (Johnson et al., 1995), as ObsPy's
//!   ``carl_sta_trig``.
//! * [`z_detect`]: the Z-detector (Swindell & Snell, 1977), as ObsPy's
//!   ``z_detect``.
//!
//! All but [`carl`] do not depend on the scale of the data: data whose
//! largest |value| is outside `[2^-60, 2^60]` are first scaled by a power
//! of two (exact), so that their squares neither overflow nor underflow.

use crate::error::{PickError, check_finite};
use crate::util::{safely_scaled, window_sums};

fn check(x: &[f64], out: &[f64]) -> Result<(), PickError> {
    if out.len() != x.len() {
        return Err(PickError::LengthMismatch {
            name: "out",
            got: out.len(),
            expected: x.len(),
        });
    }
    check_finite("data", x)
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
/// for `i >= nlta - 1`, and 0 before. Running sums, as ObsPy's C code (same
/// operations in the same order). Data shorter than `nlta` give zeros
/// (ObsPy raises).
pub fn classic(x: &[f64], nsta: usize, nlta: usize, out: &mut [f64]) -> Result<(), PickError> {
    check(x, out)?;
    let x = &*safely_scaled(x);
    short_long(nsta, nlta)?;
    let n = x.len();
    out.fill(0.0);
    if n < nlta {
        return Ok(());
    }
    let frac = nlta as f64 / nsta as f64;
    let mut sta = 0.0;
    for v in &x[..nsta] {
        sta += v * v;
    }
    let mut lta = sta;
    for i in nsta..nlta {
        let b = x[i] * x[i];
        lta += b;
        sta += b - x[i - nsta] * x[i - nsta];
    }
    out[nlta - 1] = ratio(sta, lta) * frac;
    for i in nlta..n {
        let b = x[i] * x[i];
        sta += b - x[i - nsta] * x[i - nsta];
        lta += b - x[i - nlta] * x[i - nlta];
        out[i] = ratio(sta, lta) * frac;
    }
    Ok(())
}

/// Recursive STA/LTA: `sta = x²/nsta + (1 - 1/nsta) sta` and likewise
/// `lta`, from sample 1 on (as ObsPy), `out[i] = sta / lta`; the first
/// `nlta` samples (all, for shorter data) are 0.
pub fn recursive(x: &[f64], nsta: usize, nlta: usize, out: &mut [f64]) -> Result<(), PickError> {
    check(x, out)?;
    let x = &*safely_scaled(x);
    window("nsta", nsta)?;
    window("nlta", nlta)?;
    let csta = 1.0 / nsta as f64;
    let clta = 1.0 / nlta as f64;
    let (mut sta, mut lta) = (0.0, 0.0);
    for i in 1..x.len() {
        let x2 = x[i] * x[i];
        sta = csta * x2 + (1.0 - csta) * sta;
        lta = clta * x2 + (1.0 - clta) * lta;
        out[i] = ratio(sta, lta);
    }
    let zero = nlta.min(x.len());
    out[..zero].fill(0.0);
    Ok(())
}

/// Delayed STA/LTA: `out[i]` is the mean of `x²` over the `nsta` samples
/// ending at `i` divided by its mean over the `nlta` samples ending at
/// `i - nsta - 1`; the first `nsta + nlta + 50` samples are 0 (as ObsPy).
pub fn delayed(x: &[f64], nsta: usize, nlta: usize, out: &mut [f64]) -> Result<(), PickError> {
    check(x, out)?;
    let x = &*safely_scaled(x);
    window("nsta", nsta)?;
    window("nlta", nlta)?;
    let sq = |i: usize, back: usize| match i.checked_sub(back) {
        Some(k) => x[k] * x[k],
        None => 0.0,
    };
    let (fsta, flta) = (nsta as f64, nlta as f64);
    let (mut sta, mut lta) = (0.0, 0.0);
    let warm = nsta.saturating_add(nlta).saturating_add(50);
    for (i, o) in out.iter_mut().enumerate() {
        sta += (sq(i, 0) - sq(i, nsta)) / fsta;
        lta += (sq(i, nsta + 1) - sq(i, nsta + nlta + 1)) / flta;
        *o = if i < warm { 0.0 } else { ratio(sta, lta) };
    }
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
    check(x, out)?;
    let x = &*safely_scaled(x);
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
        let out = run(|x, o| recursive(x, 5, 50, o), &x);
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
            run(|x, o| recursive(x, 5, 500, o), &x)
                .iter()
                .all(|&v| v == 0.0)
        );
        assert!(
            run(|x, o| recursive(x, 5, 50, o), &[0.0; 80])
                .iter()
                .all(|&v| v == 0.0)
        );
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
            |x, o| recursive(x, 5, 50, o),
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
        assert!(recursive(&x, 1, 0, &mut o).is_err());
        assert!(delayed(&x, 0, 1, &mut o).is_err());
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
            for f in [classic, recursive, delayed] {
                f(&x, nsta, nlta, &mut o).unwrap();
                prop_assert!(o.iter().all(|v| v.is_finite() && *v >= -1e-9));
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
            for f in [classic, recursive, delayed] {
                f(&x, 3, 30, &mut a).unwrap();
                f(&y, 3, 30, &mut b).unwrap();
                prop_assert_eq!(&a, &b);
            }
        }
    }
}
