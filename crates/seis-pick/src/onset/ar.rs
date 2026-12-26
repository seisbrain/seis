//! The AR-AIC P and S picker of ObsPy's ``ar_pick`` (``arpicker.c`` by
//! J. Wassermann, after Akazawa, 2004, and Leonard & Kennett, 1999),
//! translated in double precision.
//!
//! P: the vertical is band-passed (two-section zero-phase Butterworth,
//! ``spr_bp_fast_bworth``); the STA/LTA of an envelope narrows the search
//! to before the envelope maximum; then forward and backward
//! autoregressive models (Burg's method, ``spr_coef_paz``) are fitted at
//! both ends of the cubed trace and the onset is the extremum of the
//! joint prediction-error criterion, first on the filtered trace and then
//! on the unfiltered one around it. S: the same on the larger band-passed
//! horizontal, between the P pick and the maximum of its STA-LTA
//! difference.
//!
//! [`ArParams::legacy_obspy`] reproduces ObsPy's prediction error, which
//! includes the predicted sample in the prediction, and its acceptance
//! only of negative criterion values (see ``PORTING.md``).

use std::f64::consts::PI;

use seis_waveform::level::detrend;

use crate::error::{PickError, check_finite, positive, samples_truncated};
use crate::util::{unit_scale, window_sums};

/// AR-AIC parameters, as ObsPy's ``ar_pick`` (times in seconds).
#[derive(Clone, Debug, PartialEq)]
pub struct ArParams {
    /// ``f1``, ``f2``: band-pass corners (Hz).
    pub frequency_min: f64,
    pub frequency_max: f64,
    /// ``p_lta``, ``p_sta``: STA/LTA windows of the P search.
    pub p_lta: f64,
    pub p_sta: f64,
    /// ``s_lta``, ``s_sta``: STA/LTA windows of the S search.
    pub s_lta: f64,
    pub s_sta: f64,
    /// ``m_p``, ``m_s``: autoregressive orders.
    pub p_order: usize,
    pub s_order: usize,
    /// ``l_p``, ``l_s``: prediction-error windows.
    pub p_window: f64,
    pub s_window: f64,
    /// Reproduce ObsPy 1.5.2.
    pub legacy_obspy: bool,
}

impl Default for ArParams {
    /// The values of ObsPy's trigger tutorial, but for the band (to 20 Hz there) and
    /// the coefficients of S (8 there).
    fn default() -> Self {
        Self {
            frequency_min: 1.0,
            frequency_max: 15.0,
            p_lta: 1.0,
            p_sta: 0.1,
            s_lta: 4.0,
            s_sta: 1.0,
            p_order: 2,
            s_order: 6,
            p_window: 0.1,
            s_window: 0.2,
            legacy_obspy: false,
        }
    }
}

/// Picks of [`ar_aic`] (samples).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ArPicks {
    pub p: Option<usize>,
    pub s: Option<usize>,
    /// The horizontal the S pick comes from: 1 (`n`) or 2 (`e`).
    pub s_component: u8,
}

/// Windows in samples.
struct Windows {
    nsta: usize,
    nlta: usize,
    nl: usize,
    m: usize,
}

impl Windows {
    fn new(
        names: [&'static str; 4],
        sta: f64,
        lta: f64,
        l: f64,
        m: usize,
        rate: f64,
    ) -> Result<Self, PickError> {
        let nsta = samples_truncated(names[0], sta, rate, 1)?;
        let nlta = samples_truncated(names[1], lta, rate, 1)?;
        if nsta > nlta {
            return Err(PickError::param(
                names[0],
                format!("must not be longer than {}", names[1]),
            ));
        }
        if m == 0 {
            return Err(PickError::param(names[3], "must be at least 1"));
        }
        let nl = samples_truncated(names[2], l, rate, m + 1)?;
        Ok(Self { nsta, nlta, nl, m })
    }
}

/// Two-section Butterworth band-pass, forward then backward (the state
/// carries over, as ``spr_bp_fast_bworth`` with ``zph``).
fn bandpass(tr: &mut [f64], tsa: f64, flo: f64, fhi: f64) {
    const NS: usize = 2;
    let tan = |f: f64| (f * PI * tsa).sin() / (f * PI * tsa).cos();
    let (w1, w2) = (tan(flo), tan(fhi));
    let wc = w2 - w1;
    let q = wc * wc + 2.0 * w1 * w2;
    let s = w1 * w1 * w2 * w2;
    let mut c = [[0.0; 5]; NS + 1];
    for (k, ck) in c.iter_mut().enumerate().skip(1) {
        let c3 = (2.0 * (k + NS) as f64 - 1.0) * PI / (4 * NS) as f64;
        let p = -2.0 * wc * c3.cos();
        let r = p * w1 * w2;
        let x = 1.0 + p + q + r + s;
        *ck = [
            wc * wc / x,
            (-4.0 - 2.0 * p + 2.0 * r + 4.0 * s) / x,
            (6.0 - 2.0 * q + 6.0 * s) / x,
            (-4.0 + 2.0 * p - 2.0 * r + 4.0 * s) / x,
            (1.0 - p + q - r + s) / x,
        ];
    }
    let mut f = [[0.0f64; 6]; NS + 2];
    let mut step = |v: f64| {
        f[1][5] = v;
        for n in 1..=NS {
            let [a, b, cc, d, e] = c[n];
            let mut temp = a * (f[n][5] - 2.0 * f[n][3] + f[n][1]);
            temp = temp - b * f[n + 1][4] - cc * f[n + 1][3];
            f[n + 1][5] = temp - d * f[n + 1][2] - e * f[n + 1][1];
        }
        for row in f.iter_mut().take(NS + 2).skip(1) {
            row.copy_within(2..6, 1);
        }
        f[NS + 1][5]
    };
    for v in tr.iter_mut() {
        *v = step(*v);
    }
    for v in tr.iter_mut().rev() {
        *v = step(*v);
    }
}

/// Burg's autoregressive coefficients of order `m` of `tr` (``spr_coef_paz``,
/// Numerical Recipes ``memcof``): `tr[t] ≈ Σ coef[j] tr[t - 1 - j]`.
fn burg(tr: &[f64], m: usize) -> Vec<f64> {
    let n = tr.len();
    debug_assert!(n > m && m >= 1);
    // 1-based, as the original.
    let t = |j: usize| tr[j - 1];
    let mut wk1 = vec![0.0; n];
    let mut wk2 = vec![0.0; n];
    let mut wkm = vec![0.0; m + 1];
    let mut coef = vec![0.0; m + 1];
    wk1[1] = t(1);
    wk2[n - 1] = t(n);
    for j in 2..n {
        wk1[j] = t(j);
        wk2[j - 1] = t(j);
    }
    for k in 1..=m {
        let (mut num, mut denom) = (0.0, 0.0);
        for j in 1..=n - k {
            num += wk1[j] * wk2[j];
            denom += wk1[j] * wk1[j] + wk2[j] * wk2[j];
        }
        coef[k] = 2.0 * num / denom;
        for i in 1..k {
            coef[i] = wkm[i] - coef[k] * wkm[k - i];
        }
        if k == m {
            break;
        }
        wkm[1..=k].copy_from_slice(&coef[1..=k]);
        for j in 1..n - k {
            wk1[j] -= wkm[k] * wk2[j];
            wk2[j] = wk2[j + 1] - wkm[k] * wk1[j + 1];
        }
    }
    coef.remove(0);
    coef
}

/// Prediction errors of the AR model `coef` over `buf[..end]`: for `i` in
/// `m .. end - nl`, `err[i + nl]` is the mean squared error over
/// `buf[i .. i + nl]` (0 elsewhere). ObsPy's prediction of `buf[t]` uses
/// `buf[t - j]` for `j < m`, the sample itself included (`legacy`); the
/// autoregression uses `buf[t - 1 - j]`.
fn errors(buf: &[f64], end: i64, nl: usize, coef: &[f64], legacy: bool) -> Vec<f64> {
    let mut err = vec![0.0; buf.len()];
    let m = coef.len();
    let first_end = end - nl as i64;
    if first_end <= m as i64 {
        return err;
    }
    let lag = usize::from(!legacy);
    let last = first_end as usize - 1 + nl - 1;
    let r2: Vec<f64> = (m..=last)
        .map(|t| {
            let mut f = buf[t];
            for (j, a) in coef.iter().enumerate() {
                f -= buf[t - j - lag] * a;
            }
            f * f / nl as f64
        })
        .collect();
    for (k, s) in window_sums(&r2, nl).into_iter().enumerate() {
        err[m + k + nl] = s;
    }
    err
}

/// Joint forward-backward criterion: the `i` with the smallest
/// `-ln f[i]² - ln b[j]²` (`j = end - 1 - i`) over the overlap of both
/// error ranges, among positive errors; ObsPy only accepts values below 0.
fn criterion(f: &[f64], b: &[f64], end: i64, w: &Windows, legacy: bool) -> Option<usize> {
    let lo = (w.m + w.nl) as i64;
    let hi = end - 1 - lo;
    let mut best = if legacy { 0.0 } else { f64::INFINITY };
    let mut at = None;
    let (mut i, mut j) = (lo, hi);
    while i <= hi && j >= lo {
        let (fi, bj) = (f[i as usize], b[j as usize]);
        let aic = -(fi * fi).ln() - (bj * bj).ln();
        if aic < best && bj > 0.0 && fi > 0.0 {
            best = aic;
            at = Some(i as usize);
        }
        i += 1;
        j -= 1;
    }
    at
}

/// The AIC stage on `buf[..end]` (cubed before the call): `buf[..len]`
/// reversed into `flip`, models from the start of both, errors,
/// criterion.
fn aic_stage(
    buf: &[f64],
    flip: &mut [f64],
    len: i64,
    end: i64,
    w: &Windows,
    legacy: bool,
) -> Option<usize> {
    if len > 0 {
        let n = len as usize;
        for i in 0..n {
            flip[n - i - 1] = buf[i];
        }
    }
    if end <= 0 || w.nl > buf.len() {
        return None;
    }
    let fwd = burg(&buf[..w.nl], w.m);
    let bwd = burg(&flip[..w.nl], w.m);
    let f = errors(buf, end, w.nl, &fwd, legacy);
    let b = errors(flip, end, w.nl, &bwd, legacy);
    criterion(&f, &b, end, w, legacy)
}

/// The samples less their least-squares line (zeros where they are one).
fn detrended(x: &[f64]) -> Vec<f64> {
    let mut out = x.to_vec();
    detrend(&mut out);
    out
}

/// ObsPy's amplitude scaling (to 1e6 when the maximum is below 100), else
/// the exact power of two to unit amplitude.
fn scale(traces: &mut [&mut Vec<f64>], legacy: bool) {
    let max = traces
        .iter()
        .flat_map(|t| t.iter())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    if legacy {
        if max < 100.0 && max > 0.0 {
            for t in traces.iter_mut() {
                t.iter_mut().for_each(|v| *v = *v * 1e6 / max);
            }
        }
    } else {
        let k = unit_scale(max);
        for t in traces.iter_mut() {
            t.iter_mut().for_each(|v| *v *= k);
        }
    }
}

/// P and S picks of the components `z`, `n`, `e` (same length, sampling
/// rate `rate` Hz).
pub fn ar_aic(
    z: &[f64],
    n: &[f64],
    e: &[f64],
    rate: f64,
    p: &ArParams,
) -> Result<ArPicks, PickError> {
    let rate = positive("sampling_rate", rate)?;
    for (name, c) in [("n", n), ("e", e)] {
        if c.len() != z.len() {
            return Err(PickError::LengthMismatch {
                name,
                got: c.len(),
                expected: z.len(),
            });
        }
    }
    check_finite("z", z)?;
    check_finite("n", n)?;
    check_finite("e", e)?;
    let frequency_min = positive("frequency_min", p.frequency_min)?;
    let frequency_max = positive("frequency_max", p.frequency_max)?;
    if !(frequency_min < frequency_max && frequency_max < rate / 2.0) {
        return Err(PickError::param(
            "frequency_max",
            format!(
                "must be above frequency_min ({frequency_min}) and below the Nyquist \
                 frequency ({} Hz), got {frequency_max}",
                rate / 2.0
            ),
        ));
    }
    let wp = Windows::new(
        ["p_sta", "p_lta", "p_window", "p_order"],
        p.p_sta,
        p.p_lta,
        p.p_window,
        p.p_order,
        rate,
    )?;
    let ws = Windows::new(
        ["s_sta", "s_lta", "s_window", "s_order"],
        p.s_sta,
        p.s_lta,
        p.s_window,
        p.s_order,
        rate,
    )?;
    let ndat = z.len();
    let mut out = ArPicks::default();
    if ndat == 0 {
        return Ok(out);
    }
    let legacy = p.legacy_obspy;
    let mut tr = detrended(z);
    let mut h1 = detrended(n);
    let mut h2 = detrended(e);
    scale(&mut [&mut tr], legacy);
    scale(&mut [&mut h1, &mut h2], legacy);
    let tsa = 1.0 / rate;
    let mut buff1 = tr.clone();
    bandpass(&mut buff1, tsa, frequency_min, frequency_max);
    let buff4 = buff1.clone();
    bandpass(&mut h1, tsa, frequency_min, frequency_max);
    bandpass(&mut h2, tsa, frequency_min, frequency_max);
    let mut hmax = 0.0;
    out.s_component = 0;
    for i in 0..ndat {
        if h1[i].abs() > hmax {
            hmax = h1[i].abs();
            out.s_component = 1;
        }
        if h2[i].abs() > hmax {
            hmax = h2[i].abs();
            out.s_component = 2;
        }
    }
    let horizontal = if out.s_component == 2 { h2 } else { h1 };
    if out.s_component == 0 {
        out.s_component = 1;
    }
    let zmax = buff4.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if zmax == 0.0 {
        return Ok(out);
    }

    // Envelope and its STA/LTA, up to the envelope's maximum.
    let mut buff2: Vec<f64> = buff4
        .iter()
        .map(|v| v.abs() / zmax - v * v / (zmax * zmax))
        .collect();
    let mut buff3 = vec![0.0; ndat];
    let (mut env_max, mut i1) = (0.0, 0usize);
    for i in 0..ndat {
        buff3[i] = if i == 0 || buff2[i] > buff2[i - 1] {
            buff2[i]
        } else {
            buff2[i - 1]
        };
        if buff3[i] > env_max {
            env_max = buff3[i];
            i1 = i;
        }
    }
    let (nsta, nlta) = (wp.nsta, wp.nlta);
    let mut i2: i64 = 0;
    if i1 > nlta {
        let ssum = window_sums(&buff3, nsta);
        let lsum = window_sums(&buff3, nlta);
        let mut stlt = 0.0;
        for i in 0..i1 - nlta {
            let sta = ssum[i + nlta - nsta] / nsta as f64;
            let lta = lsum[i] / nlta as f64;
            if lta > 0.0 && sta / lta > stlt {
                stlt = sta / lta;
                i2 = (i + nlta) as i64;
            }
        }
    }
    let (m, nl) = (wp.m as i64, wp.nl as i64);
    i2 += m + nl;
    if i2 + nl + m > ndat as i64 {
        i2 = ndat as i64 - nl - m;
    }
    if i2 + nl <= 0 {
        return Ok(out);
    }

    // AIC on the filtered vertical.
    let end = (i2 + nl) as usize;
    buff1[..end].iter_mut().for_each(|v| *v = *v * *v * *v);
    let i3 = aic_stage(&buff1, &mut buff2, i2 + nl, i2, &wp, legacy).unwrap_or(0) as i64;

    // AIC on the unfiltered vertical around it.
    let n32 = (((i2 - i3) as f64 * 2.0 + (m + nl) as f64 + 0.5) as i64).min(ndat as i64);
    let i3 = (i2 - n32).max(0);
    let mut j = i3;
    let mut i = 0i64;
    while i < n32 && j < i2 {
        let v = tr[j as usize];
        buff1[i as usize] = v * v * v;
        i += 1;
        j += 1;
    }
    let i4 = aic_stage(&buff1, &mut buff2, n32, n32, &wp, legacy).map_or(0, |k| k as i64 + i3);
    if i4 > 0 {
        out.p = Some((i4 - nl) as usize);
    }

    // S: the maximum of the STA-LTA difference of the horizontal after P.
    let (nsta, nlta) = (ws.nsta, ws.nlta);
    let (m, nl) = (ws.m as i64, ws.nl as i64);
    let habs: Vec<f64> = horizontal.iter().map(|v| v.abs()).collect();
    let ssum = window_sums(&habs, nsta);
    let lsum = window_sums(&habs, nlta);
    let mut i5: i64 = 0;
    let mut best = 0.0;
    if ndat > nlta {
        for i in (i4 as usize)..ndat - nlta {
            let d = ssum[i + nlta - nsta] / nsta as f64 - lsum[i] / nlta as f64;
            if d > best {
                best = d;
                i5 = (i + nlta) as i64;
            }
        }
    }
    i5 = (i5 + m + nl).min(ndat as i64);
    // The STA-LTA difference over windows starting at each sample, from
    // the end back to P; its minimum before i5 starts the S window.
    let reverse = |k: i64| -> f64 {
        let k = k as usize;
        if k > nlta && k + nlta < ndat {
            ssum[k] / nsta as f64 - lsum[k] / nlta as f64
        } else {
            0.0
        }
    };
    let mut i6: i64 = 0;
    let mut least = 0.0;
    let mut i = i5 + nlta as i64;
    while i >= i4 {
        let k = i - nlta as i64;
        // ObsPy reads before the buffer when k < 0.
        if i < i5 && k >= 0 && reverse(k) < least {
            least = reverse(k);
            i6 = k;
        }
        i -= 1;
    }
    if i6 <= 0 {
        return Ok(out);
    }
    let n65 = i5 - i6;
    let mut buff1s = horizontal.clone();
    for k in 0..n65 {
        let v = horizontal[(i6 + k) as usize];
        buff1s[k as usize] = v * v * v;
    }
    let i7 = aic_stage(&buff1s, &mut buff2, n65, n65, &ws, legacy).map_or(0, |k| k as i64 + i6);
    if i7 > 0 && i7 >= nl {
        out.s = Some((i7 - nl) as usize);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect()
    }

    /// Three components at 100 Hz with a P onset at `p` (vertical) and an
    /// S onset at `s` (horizontals).
    fn event(p: usize, s: usize) -> [Vec<f64>; 3] {
        let n = 3000;
        let wavelet = |x: &mut Vec<f64>, at: usize, amp: f64, f: f64| {
            for (k, v) in x[at..].iter_mut().enumerate() {
                let t = k as f64 / 100.0;
                *v += amp * (2.0 * PI * f * t).sin() * (-t).exp();
            }
        };
        let mut z = noise(n, 1);
        let mut h1 = noise(n, 2);
        let mut h2 = noise(n, 3);
        wavelet(&mut z, p, 20.0, 8.0);
        wavelet(&mut h1, p, 4.0, 8.0);
        wavelet(&mut h2, p, 4.0, 8.0);
        wavelet(&mut z, s, 10.0, 4.0);
        wavelet(&mut h1, s, 60.0, 4.0);
        wavelet(&mut h2, s, 30.0, 4.0);
        [z, h1, h2]
    }

    #[test]
    fn picks_p_and_s() {
        let [z, n, e] = event(1000, 1800);
        for legacy in [false, true] {
            let p = ArParams {
                legacy_obspy: legacy,
                ..Default::default()
            };
            let picks = ar_aic(&z, &n, &e, 100.0, &p).unwrap();
            let (pp, ss) = (picks.p.unwrap(), picks.s.unwrap());
            assert!(pp.abs_diff(1000) <= 5, "{legacy} {picks:?}");
            assert!(ss.abs_diff(1800) <= 15, "{legacy} {picks:?}");
            assert_eq!(picks.s_component, 1);
        }
        let [z, n, e] = event(1000, 1800);
        let picks = ar_aic(&z, &e, &n, 100.0, &ArParams::default()).unwrap();
        assert_eq!(picks.s_component, 2);
    }

    #[test]
    fn degenerate_data() {
        let p = ArParams::default();
        let z = vec![0.0; 500];
        assert_eq!(ar_aic(&z, &z, &z, 100.0, &p).unwrap().p, None);
        assert_eq!(ar_aic(&[], &[], &[], 100.0, &p).unwrap().p, None);
        let x = noise(30, 4);
        let r = ar_aic(&x, &x, &x, 100.0, &p).unwrap();
        assert_eq!(r.s, None);
    }

    #[test]
    fn validation() {
        let x = noise(100, 5);
        let p = ArParams::default();
        assert!(ar_aic(&x, &x[..50], &x, 100.0, &p).is_err());
        assert!(ar_aic(&x, &x, &x[..50], 100.0, &p).is_err());
        assert!(ar_aic(&x, &x, &x, 0.0, &p).is_err());
        let mut bad = x.clone();
        bad[3] = f64::NAN;
        assert!(ar_aic(&x, &bad, &x, 100.0, &p).is_err());
        for q in [
            ArParams {
                frequency_max: 60.0,
                ..p.clone()
            },
            ArParams {
                frequency_min: 30.0,
                ..p.clone()
            },
            ArParams {
                frequency_min: -1.0,
                ..p.clone()
            },
            ArParams {
                p_sta: 2.0,
                ..p.clone()
            },
            ArParams {
                s_order: 0,
                ..p.clone()
            },
            ArParams {
                p_window: 0.01,
                ..p.clone()
            },
            ArParams {
                s_sta: f64::NAN,
                ..p.clone()
            },
        ] {
            assert!(ar_aic(&x, &x, &x, 100.0, &q).is_err(), "{q:?}");
        }
    }

    #[test]
    fn burg_recovers_an_ar_process() {
        // x[t] = 1.2 x[t-1] - 0.5 x[t-2] + e[t]
        let e = noise(4000, 6);
        let mut x = vec![0.0; 4000];
        for t in 2..4000 {
            x[t] = 1.2 * x[t - 1] - 0.5 * x[t - 2] + e[t];
        }
        let c = burg(&x, 2);
        assert!(
            (c[0] - 1.2).abs() < 0.05 && (c[1] + 0.5).abs() < 0.05,
            "{c:?}"
        );
        let c = burg(&x, 1);
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn prediction_error_is_the_innovation() {
        // With Burg's (memcof's) model x[t] = Σ a_j x[t-1-j], the
        // prediction error of an AR(2) process is its innovation variance;
        // ObsPy's indexing (x[t-j], the predicted sample included) is not.
        let e = noise(4000, 7);
        let mut x = vec![0.0; 4000];
        for t in 2..4000 {
            x[t] = 1.5 * x[t - 1] - 0.8 * x[t - 2] + e[t];
        }
        let var = e[100..].iter().map(|v| v * v).sum::<f64>() / 3900.0;
        let c = burg(&x, 2);
        let nl = 3000;
        let fixed = errors(&x, 3100, nl, &c, false)[3100 - 1];
        let legacy = errors(&x, 3100, nl, &c, true)[3100 - 1];
        assert!((fixed / var - 1.0).abs() < 0.1, "{fixed} {var}");
        assert!(legacy / var > 1.5, "{legacy} {var}");
    }

    #[test]
    fn bandpass_passes_the_band() {
        let tone = |f: f64| -> f64 {
            let mut x: Vec<f64> = (0..4000)
                .map(|i| (2.0 * PI * f * i as f64 / 100.0).sin())
                .collect();
            bandpass(&mut x, 0.01, 2.0, 10.0);
            x[1000..3000].iter().fold(0.0f64, |m, v| m.max(v.abs()))
        };
        assert!((tone(5.0) - 1.0).abs() < 0.05);
        assert!(tone(0.2) < 0.01 && tone(40.0) < 0.01);
    }

    #[test]
    fn a_line_has_no_picks() {
        let zeros = vec![0.0; 1000];
        for (offset, slope) in [
            (0.0, 0.9),
            (3.0, 0.5),
            (-1e6, 0.1),
            (7.3, -1e-4),
            (0.3, 0.0),
        ] {
            let x: Vec<f64> = (0..1000).map(|i| offset + slope * i as f64).collect();
            assert_eq!(detrended(&x), zeros);
            for legacy_obspy in [false, true] {
                let p = ArParams {
                    legacy_obspy,
                    ..ArParams::default()
                };
                let picks = ar_aic(&x, &x, &zeros, 100.0, &p).unwrap();
                assert_eq!((picks.p, picks.s), (None, None), "{offset} {slope}");
            }
        }
    }

    #[test]
    fn an_event_on_a_large_constant_keeps_its_picks() {
        // (the P wave is 1)
        let traces = event(1000, 1800);
        for constant in [0.0, 1e9, 1e11, 1e12] {
            let [z, n, e] = traces
                .each_ref()
                .map(|x| x.iter().map(|v| v / 20.0 + constant).collect::<Vec<_>>());
            let picks = ar_aic(&z, &n, &e, 100.0, &ArParams::default()).unwrap();
            let (p, s) = (picks.p.unwrap(), picks.s.unwrap());
            assert!(p.abs_diff(1000) <= 5, "{constant} {picks:?}");
            assert!(s.abs_diff(1800) <= 15, "{constant} {picks:?}");
        }
    }

    proptest! {
        #[test]
        fn never_panics(
            z in prop::collection::vec(-1e3f64..1e3, 0..400),
            seed in 0u64..100,
            legacy in any::<bool>(),
            s_order in 1usize..10,
            s_window in 0.05f64..0.5,
        ) {
            let n = noise(z.len(), seed);
            let e = noise(z.len(), seed + 7);
            let p = ArParams { legacy_obspy: legacy, s_order, s_window, ..Default::default() };
            if let Ok(r) = ar_aic(&z, &n, &e, 100.0, &p) {
                prop_assert!(r.p.is_none_or(|k| k < z.len()));
                prop_assert!(r.s.is_none_or(|k| k < z.len()));
            }
        }
    }
}
