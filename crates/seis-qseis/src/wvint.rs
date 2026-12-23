//! The wavenumber integration over all frequencies (`qswvint`, with the
//! Bessel-function table of `qsbsj` and the taper of `taper`).

use rayon::prelude::*;
use realfft::num_complex::Complex64 as C;
use seis_check::{check_size, checked_product};

use crate::kernel::{ICS, Kernel, MS, Medium, N_SOURCES, Solution};
use crate::model::{EARTH_RADIUS, Structure, VS_VP_MIN};
use crate::{
    MAX_BESSEL_VALUES, MAX_WAVENUMBER_SCAN, MAX_WAVENUMBERS, MAX_WORK, Params, QseisError, Result,
};

/// The frequency sampling of a run.
pub(crate) struct Frequencies {
    /// Number of frequencies computed, from 0: up to the top of the band
    /// (at most `nt`).
    pub nf: usize,
    /// Half the FFT length.
    pub nt: usize,
    pub df: f64,
    /// Imaginary part of the frequency (Hz, negative): the damping of the
    /// complex-frequency technique.
    pub fi: f64,
    /// The time (s after the origin time) before which no periodic image
    /// of the source may arrive, with the automatic wavenumber step.
    pub image_time: f64,
    /// No slowness window: the integration limits come from a scan.
    pub full_wave: bool,
}

/// The spectra of a run: `spectrum[(source * 3 + component) * nr + ir]`
/// holds the `nf` frequencies of the vertical (down), radial and
/// tangential displacement of one source type at one distance.
pub(crate) struct Spectra {
    pub nr: usize,
    pub spectrum: Vec<Vec<C>>,
}

/// QSEIS's `taper`: cosine tapers up from `c[0]` to `c[1]` and down from
/// `c[2]` to `c[3]`.
fn taper(k: f64, c: [f64; 4]) -> f64 {
    let pid2 = std::f64::consts::FRAC_PI_2;
    if k > c[0] && k < c[1] {
        (pid2 * (c[1] - k) / (c[1] - c[0])).cos()
    } else if k > c[2] && k < c[3] {
        (pid2 * (k - c[2]) / (c[3] - c[2])).cos()
    } else if k >= c[1] && k <= c[2] {
        1.0
    } else {
        0.0
    }
}

/// `J_n(x)` for n = -1..=3 (QSEIS's `qsbsj`, with libm's J0, J1 and Jn in
/// place of the Numerical Recipes routines).
fn bessel(x: f64) -> [f64; 5] {
    let j0 = libm::j0(x);
    let j1 = libm::j1(x);
    let j2 = if x > 2.0 {
        j1 * 2.0 / x - j0
    } else {
        libm::jn(2, x)
    };
    let j3 = if x > 3.0 {
        j2 * 4.0 / x - j1
    } else {
        libm::jn(3, x)
    };
    [-j1, j0, j1, j2, j3]
}

/// The size of the response used to find the integration limits: the
/// moment-tensor displacements at the receiver, times `k`.
fn response_size(y: &Solution, k: f64, r1: f64) -> f64 {
    // Summed in QSEIS's order.
    let sum: f64 = (0..4)
        .flat_map(|j| [0, 2, 4].map(|i| y[i][j]))
        .map(|v| v.norm_sqr())
        .sum();
    let mut yabs = sum.sqrt() * k;
    if k * r1 > 1.0 {
        yabs /= (k * r1).sqrt();
    }
    yabs
}

/// The largest `r0` of the Gaussian taper, as a part of the smallest
/// source-receiver distance: the taper smooths the near field over `r0 / 2`
/// (PORTING.md, deviation 15).
const SMOOTHING: f64 = 1.0 / 8.0;

/// The wavenumber, from `least` on, at which the damped response of `kernel`
/// falls below 1e-3 of its maximum.
fn scan(
    kernel: &Kernel,
    dk: f64,
    r1: f64,
    least: f64,
    damping: impl Fn(f64) -> f64,
) -> Result<f64> {
    let eps = 1.0e-3;
    let mut ymax: f64 = 0.0;
    for ik in 1..=MAX_WAVENUMBER_SCAN {
        let k = ik as f64 * dk;
        let yabs = response_size(&kernel.solve(k), k, r1) * damping(k);
        ymax = ymax.max(yabs);
        if k >= least && !(yabs > eps * ymax && yabs > 0.0) {
            return Ok(k);
        }
    }
    Err(QseisError::Failed(format!(
        "the wavenumber integrand did not decay within {MAX_WAVENUMBER_SCAN} samples"
    )))
}

/// Integrate over wavenumber at every frequency (`qswvint`).
pub(crate) fn integrate(
    s: &Structure,
    r: &[f64],
    freq: &Frequencies,
    params: &Params,
) -> Result<Spectra> {
    let pi = std::f64::consts::PI;
    let pi2 = std::f64::consts::TAU;
    let (nf, df, fi) = (freq.nf, freq.df, freq.fi);
    let nr = r.len();
    let ndtrans = params.sw_algorithm;
    let (ls, lzr) = (s.ls, s.lzr);
    let (lmin, lmax) = (ls.min(lzr), ls.max(lzr));
    // The fastest wave between source and receiver.
    let speed = |l: usize| {
        let n = s.nno[l];
        if s.sub.vs[n] <= VS_VP_MIN * s.sub.vp[n] || !(s.svup[l] || s.svdw[l]) {
            s.sub.vp[n]
        } else {
            s.sub.vs[n]
        }
    };
    let mut cmax = speed(lmin);
    for l in lmin + 1..lmax {
        cmax = cmax.max(speed(l));
    }
    // The slowest wave of the model sets how far the wavenumbers of the
    // propagating waves reach. QSEIS takes the fastest between source and
    // receiver, which cuts the slower ones (PORTING.md, deviation 17).
    let slowest = if params.legacy_qseis {
        cmax
    } else {
        (0..s.lp).map(speed).fold(cmax, f64::min)
    };
    let fcut = nf as f64 * df;
    let zdis = (s.zr - s.zs).abs();
    let thickness: f64 = s.hp[..s.lp - 1].iter().sum();
    // The wavenumber sum repeats the source on rings 2π/dk apart. QSEIS
    // sets that from the largest distance and its sampling factor; with a
    // factor the rewrite takes the largest source-receiver distance, which
    // keeps the repeated static field small when the depths differ by more
    // than the distances, and without one it keeps the first image's
    // arrival (at the fastest velocity, from 2π/dk - r away) after
    // `image_time` (PORTING.md).
    let span = if params.legacy_qseis {
        r[nr - 1]
    } else {
        r[nr - 1].hypot(zdis)
    };
    let sampling = match params.sample_rate {
        None if params.legacy_qseis => Some(crate::LEGACY_WAVENUMBER_SAMPLING),
        given => given,
    };
    let dk = match sampling {
        Some(sampling) => pi / (sampling * span).max(3.0 * thickness),
        None => {
            let vmax = (0..s.lp).fold(0.0, |v: f64, l| v.max(s.sub.vp[s.nno[l]]));
            let spacing = (r[nr - 1] + vmax * freq.image_time)
                .max(2.0 * span)
                .max(6.0 * thickness);
            pi2 / spacing
        }
    };
    // The Gaussian taper of the evanescent wavenumbers, exp(-(k r0 / 2)²),
    // smooths the near and static field over r0 / 2. QSEIS takes ten
    // wavelengths at the Nyquist frequency, made for a wavelet far below
    // it; one keeps the near field of a band that reaches half of it, and
    // a narrower band does not widen it, nor a low sampling rate beyond a
    // part of the distance (PORTING.md).
    let nyquist = freq.nt as f64 * df;
    // (QSEIS keeps it at least 1 / (200 dk), which with the automatic,
    // finer step would smooth the near field over kilometres.)
    let r0 = if params.legacy_qseis {
        (10.0 * cmax / nyquist).max(1.0 / (200.0 * dk))
    } else {
        (cmax / nyquist).min(SMOOTHING * r[0].hypot(zdis))
    };

    let (kcut1, kcut2, lf1) = if freq.full_wave {
        let m = Medium::new(s, 0.0, fi);
        let k1 = scan(&Kernel { s, m: &m }, dk, r[0], 0.0, |k| {
            (-0.25 * (k * r0).powi(2)).exp()
        })?;
        let m = Medium::new(s, fcut, fi);
        let kc = 1.15 * pi2 * fcut / slowest;
        let least = if params.legacy_qseis { 0.0 } else { kc };
        let k2 = scan(&Kernel { s, m: &m }, dk, r[0], least, |k| {
            if k > kc {
                (-0.25 * ((k - kc) * r0).powi(2)).exp()
            } else {
                1.0
            }
        })?;
        ([0.0, 0.0, 0.0, k1], [0.0, 0.0, k2.min(kc), k2], 0)
    } else {
        let w = params.slw;
        let kcut2 = [0, 1, 2, 3].map(|i| pi2 * fcut * w[i]);
        ([0.0; 4], kcut2, 1)
    };
    let nbsj = 2 + (kcut1[3].max(kcut2[3]) / dk).min(1e15) as usize;
    let name = "the wavenumber samples per frequency (lower the windows' end or max_frequency, \
                or give sample_rate)";
    check_size(name, nbsj, MAX_WAVENUMBERS)?;
    let name = "the work of a run, frequencies x wavenumbers x (sublayers + distances) (lower \
                the windows' end or max_frequency, or give sample_rate)";
    checked_product(name, &[nf, nbsj, s.lp + nr], MAX_WORK)?;
    let name = "the Bessel-function table (wavenumbers x distances x 5)";
    checked_product(name, &[nbsj, nr, 5], MAX_BESSEL_VALUES)?;
    // bsj[ik][ir] = J_n(k r) / (z^2 + r^2)^ndtrans, n = -1..=3, ik from 1.
    let geospr: Vec<f64> = r
        .iter()
        .map(|ri| 1.0 / (zdis * zdis + ri * ri).powi(ndtrans as i32))
        .collect();
    let bsj: Vec<Vec<[f64; 5]>> = (0..=nbsj)
        .into_par_iter()
        .map(|ik| {
            let k = ik as f64 * dk;
            (0..nr)
                .map(|ir| bessel(k * r[ir]).map(|v| v * geospr[ir]))
                .collect()
        })
        .collect();

    let cics: [C; N_SOURCES] = ICS.map(|v| C::new(v, 0.0));
    let cm2: [[C; N_SOURCES]; 4] = [
        MS.map(|m| C::new((m * m) as f64, 0.0)),
        MS.map(|m| C::new(((m - 1) * (m - 1)) as f64, 0.0)),
        MS.map(|m| C::new(((m + 1) * (m + 1)) as f64, 0.0)),
        MS.map(|m| C::new((m * m) as f64, 0.0)),
    ];
    let czdis2 = C::new(zdis * zdis, 0.0);
    let (cdk2, c2dk) = (C::new(dk * dk, 0.0), C::new(2.0 * dk, 0.0));
    let two = C::new(2.0, 0.0);

    // One frequency: grns[(source * 3 + component) * nr + ir].
    let one = |lf: usize| -> Vec<C> {
        let mut grns = vec![C::new(0.0, 0.0); N_SOURCES * 3 * nr];
        if lf < lf1 {
            return grns;
        }
        let f = lf as f64 * df;
        let m = Medium::new(s, f, fi);
        let kernel = Kernel { s, m: &m };
        let scale = (f * f + (pi * fi).powi(2)).sqrt() / fcut;
        let kcut: [f64; 4] = [0, 1, 2, 3].map(|i| kcut1[i] + (kcut2[i] - kcut1[i]) * scale);
        let nk2 = (2 + (kcut[3] / dk).min(1e15) as usize).min(nbsj);
        let nk1 = (1 + (kcut[0] / dk).min(1e15) as usize).min(nk2);
        let ik1 = 1.max(nk1.saturating_sub(ndtrans));
        let ik2 = nk2 + ndtrans;
        // y[ik][i][source], i: z, (r + t)/2, (-r + t)/2 (volume change is
        // not ported).
        let mut y = vec![[[C::new(0.0, 0.0); N_SOURCES]; 3]; ik2 + 2];
        for (ik, yk) in y.iter_mut().enumerate().take(ik2 + 1).skip(ik1) {
            let cy = kernel.solve(ik as f64 * dk);
            for j in 0..N_SOURCES {
                yk[0][j] = cy[0][j];
                yk[1][j] = (cy[2][j] + cics[j] * cy[4][j]) / two;
                yk[2][j] = (-cy[2][j] + cics[j] * cy[4][j]) / two;
            }
        }
        // Differential transforms.
        for idtrans in 1..=ndtrans {
            let lo = ik1 + idtrans;
            let hi = ik2 - idtrans;
            if lo > hi {
                continue;
            }
            let swap: Vec<[[C; N_SOURCES]; 3]> = y[lo - 1..=hi + 1].to_vec();
            for ik in lo..=hi {
                let ck = C::new(ik as f64 * dk, 0.0);
                let ck2 = ck * ck;
                let at = |o: usize| &swap[ik + o - lo];
                for i in 0..3 {
                    for j in 0..N_SOURCES {
                        let (sm, s0, sp) = (at(0)[i][j], at(1)[i][j], at(2)[i][j]);
                        y[ik][i][j] = s0 * (czdis2 + cm2[i][j] / ck2)
                            - (sp - sm) / c2dk / ck
                            - (sp - two * s0 + sm) / cdk2;
                    }
                }
            }
        }
        for ik in 1.max(nk1 + ndtrans)..=nk2 {
            let k = ik as f64 * dk;
            let mut fac = k * dk;
            if !freq.full_wave {
                fac *= taper(k, kcut);
            } else if k > kcut[2] {
                fac *= (-0.25 * ((k - kcut[2]) * r0).powi(2)).exp();
            }
            let cfac = C::new(fac, 0.0);
            for j in 0..N_SOURCES {
                let ms = (MS[j] + 1) as usize; // index of J_ms in the table
                let (y0, y1, y2) = (y[ik][0][j] * cfac, y[ik][1][j] * cfac, y[ik][2][j] * cfac);
                for ir in 0..nr {
                    let b = &bsj[ik][ir];
                    let yb0 = y0 * b[ms];
                    let yb1 = y1 * b[ms - 1];
                    let yb2 = y2 * b[ms + 1];
                    let base = j * 3 * nr;
                    grns[base + ir] += yb0;
                    grns[base + nr + ir] += yb1 + yb2;
                    grns[base + 2 * nr + ir] -= cics[j] * (yb1 - yb2);
                }
            }
        }
        grns
    };
    let per_frequency: Vec<Vec<C>> = (0..nf).into_par_iter().map(one).collect();

    // The amplitude correction of the flat-earth transformation (Müller,
    // 1977, for n = -2).
    let flat: Vec<f64> = r
        .iter()
        .map(|&ri| {
            if !s.sw_flat_earth_transform {
                return 1.0;
            }
            let rs = EARTH_RADIUS * (-s.zs / EARTH_RADIUS).exp();
            let rr = EARTH_RADIUS * (-s.zr / EARTH_RADIUS).exp();
            let delta = ri / EARTH_RADIUS;
            let fac = delta / delta.sin();
            ((EARTH_RADIUS / rr).powi(2) * (EARTH_RADIUS / rs).powi(4) * fac).sqrt()
        })
        .collect();
    let spectrum = (0..N_SOURCES * 3 * nr)
        .into_par_iter()
        .map(|t| {
            let ir = t % nr;
            per_frequency.iter().map(|g| g[t] * flat[ir]).collect()
        })
        .collect();
    Ok(Spectra { nr, spectrum })
}
