//! The wavenumber integration over all frequencies (`qswvint`, with the
//! Bessel-function table of `qsbsj` and the taper of `taper`).

use rayon::prelude::*;
use realfft::num_complex::Complex64 as C;
use seis_check::{check_size, checked_product};

use crate::kernel::{ICS, Kernel, MS, Medium, N_SOURCES, Solution};
use crate::model::{EARTH_RADIUS, Structure, VS_VP_MIN};
use crate::{MAX_BESSEL_VALUES, MAX_WAVENUMBERS, MAX_WORK, Params, Result};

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
    /// The full wave field's sum may end where a wave decays below this on
    /// the way from source to receiver ([`CROSSING`]).
    pub crossing: f64,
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
fn response_size(y: &Solution, k: f64) -> f64 {
    // Summed in QSEIS's order.
    let sum: f64 = (0..4)
        .flat_map(|j| [0, 2, 4].map(|i| y[i][j]))
        .map(|v| v.norm_sqr())
        .sum();
    sum.sqrt() * k
}

/// The largest `r0` of the Gaussian taper, as a part of the source-receiver
/// distance: the taper smooths the near field over `r0 / 2` (PORTING.md,
/// deviation 15).
const SMOOTHING: f64 = 1.0 / 8.0;

/// A wave that decays below this on the way from source to receiver does not
/// reach it (PORTING.md, deviation 17).
pub(crate) const CROSSING: f64 = 1e-4;

/// Refuse a run whose distances need `samples` wavenumbers each (the
/// largest first), before its tables are allocated.
fn check_samples(nf: usize, layers: usize, samples: impl Iterator<Item = usize>) -> Result<()> {
    let (mut most, mut total) = (0, 0usize);
    for n in samples {
        most = most.max(n);
        total = total.saturating_add(n);
    }
    let name = "the wavenumbers per frequency (leave out the smallest distances, end the \
                windows earlier, or raise max_frequency if they are shorter than 128 of its \
                periods)";
    check_size(name, most, MAX_WAVENUMBERS)?;
    let name = "the work of a run, frequencies x wavenumbers x (sublayers + distances) (leave \
                out the smallest distances, end the windows earlier, or lower max_frequency if \
                they are longer than 128 of its periods)";
    let work = most.saturating_mul(layers).saturating_add(total);
    checked_product(name, &[nf, work], MAX_WORK)?;
    let name = "the Bessel-function table (wavenumbers x distances x 5)";
    checked_product(name, &[total, 5], MAX_BESSEL_VALUES)?;
    Ok(())
}

/// The first wavenumber of each distance `r` that `may_end` its sum and at
/// which its response, damped by `damping(k, i)`, is below 1e-3 of its
/// maximum; at least that of the larger distances. `check` refuses too many
/// wavenumbers (the samples of each distance).
fn scan(
    kernel: &Kernel,
    dk: f64,
    r: &[f64],
    may_end: impl Fn(f64) -> bool,
    damping: impl Fn(f64, usize) -> f64,
    check: impl Fn(&[usize]) -> Result<()>,
) -> Result<Vec<f64>> {
    let eps = 1.0e-3;
    let mut ymax = vec![0.0f64; r.len()];
    // (0: not yet found)
    let mut ends = vec![0usize; r.len()];
    let mut ik = 0;
    while ends.contains(&0) {
        ik += 1;
        let k = ik as f64 * dk;
        let size = response_size(&kernel.solve(k), k);
        let may_end = may_end(k);
        for (i, end) in ends.iter_mut().enumerate().filter(|(_, end)| **end == 0) {
            let spread = if k * r[i] > 1.0 {
                (k * r[i]).sqrt()
            } else {
                1.0
            };
            let yabs = size / spread * damping(k, i);
            ymax[i] = ymax[i].max(yabs);
            if may_end && !(yabs > eps * ymax[i] && yabs > 0.0) {
                *end = ik;
            }
        }
        if ik % 1024 == 0 {
            let so_far = ends.iter().map(|&end| if end == 0 { ik } else { end });
            check(&so_far.collect::<Vec<_>>())?;
        }
    }
    for i in (1..r.len()).rev() {
        ends[i - 1] = ends[i - 1].max(ends[i]);
    }
    Ok(ends.iter().map(|&end| end as f64 * dk).collect())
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
    // part of the distance, each distance its own (PORTING.md).
    let nyquist = freq.nt as f64 * df;
    // (QSEIS keeps it at least 1 / (200 dk), which with the automatic,
    // finer step would smooth the near field over kilometres.)
    let r0: Vec<f64> = r
        .iter()
        .map(|ri| {
            if params.legacy_qseis {
                (10.0 * cmax / nyquist).max(1.0 / (200.0 * dk))
            } else {
                (cmax / nyquist).min(SMOOTHING * ri.hypot(zdis))
            }
        })
        .collect();
    let gauss = |k: f64, r0: f64| (-0.25 * (k * r0).powi(2)).exp();

    let check =
        |samples: &[usize]| check_samples(nf, s.lp, samples.iter().map(|n| n.saturating_add(2)));
    // The cut-offs of each distance at zero frequency and at fcut.
    let (kcut1, kcut2, lf1) = if freq.full_wave {
        // QSEIS ends every sum as that of the nearest distance.
        let near = if params.legacy_qseis { &r[..1] } else { r };
        let m = Medium::new(s, 0.0, fi);
        let kernel = Kernel { s, m: &m };
        let k1 = scan(&kernel, dk, near, |_| true, |k, i| gauss(k, r0[i]), check)?;
        let m = Medium::new(s, fcut, fi);
        let kc = 1.15 * pi2 * fcut / slowest;
        // The slowest wave of each layer on the way decays with
        // exp(-sqrt(k² - (ω / c)²) h).
        let crossing = |k: f64| {
            let decay = |l: usize| {
                let evanescent = (k * k - (pi2 * fcut / speed(l)).powi(2)).max(0.0);
                s.hp[l] * evanescent.sqrt()
            };
            (-(lmin..lmax).map(decay).sum::<f64>()).exp()
        };
        let may_end = |k: f64| params.legacy_qseis || k >= kc || crossing(k) < freq.crossing;
        let damping = |k: f64, i: usize| if k > kc { gauss(k - kc, r0[i]) } else { 1.0 };
        let k2 = scan(&Kernel { s, m: &m }, dk, near, may_end, damping, check)?;
        // (A sum that ends before kc is not tapered from its end: at lower
        // frequencies it goes on past kc, in proportion.)
        let from = if params.legacy_qseis {
            k2[0].min(kc)
        } else {
            kc
        };
        let at = |k: &[f64], i: usize| k[i.min(k.len() - 1)];
        (
            (0..nr).map(|i| [0.0, 0.0, 0.0, at(&k1, i)]).collect(),
            (0..nr).map(|i| [0.0, 0.0, from, at(&k2, i)]).collect(),
            0,
        )
    } else {
        let w = params.slw;
        let kcut2 = [0, 1, 2, 3].map(|i| pi2 * fcut * w[i]);
        (vec![[0.0; 4]; nr], vec![kcut2; nr], 1)
    };
    // The wavenumbers of each distance, never fewer than those of a larger.
    let nbsj: Vec<usize> = (0..nr)
        .map(|i| 2 + (kcut1[i][3].max(kcut2[i][3]) / dk).min(1e15) as usize)
        .collect();
    check_samples(nf, s.lp, nbsj.iter().copied())?;
    // bsj[ik][ir] = J_n(k r) / (z^2 + r^2)^ndtrans, n = -1..=3, ik from 1, for
    // the distances that have the wavenumber.
    let geospr: Vec<f64> = r
        .iter()
        .map(|ri| 1.0 / (zdis * zdis + ri * ri).powi(ndtrans as i32))
        .collect();
    let bsj: Vec<Vec<[f64; 5]>> = (0..=nbsj[0])
        .into_par_iter()
        .map(|ik| {
            let k = ik as f64 * dk;
            (0..nbsj.partition_point(|&n| n >= ik))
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
        let kcut: Vec<[f64; 4]> = (0..nr)
            .map(|ir| [0, 1, 2, 3].map(|i| kcut1[ir][i] + (kcut2[ir][i] - kcut1[ir][i]) * scale))
            .collect();
        let nk2: Vec<usize> = (0..nr)
            .map(|ir| (2 + (kcut[ir][3] / dk).min(1e15) as usize).min(nbsj[ir]))
            .collect();
        let nk1 = (1 + (kcut[0][0] / dk).min(1e15) as usize).min(nk2[0]);
        let ik1 = 1.max(nk1.saturating_sub(ndtrans));
        let ik2 = nk2[0] + ndtrans;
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
        let mut fac = vec![0.0; nr];
        for ik in 1.max(nk1 + ndtrans)..=nk2[0] {
            let k = ik as f64 * dk;
            let near = nk2.partition_point(|&n| n >= ik);
            for ir in 0..near {
                fac[ir] = k * dk;
                if !freq.full_wave {
                    fac[ir] *= taper(k, kcut[ir]);
                } else if k > kcut[ir][2] {
                    fac[ir] *= gauss(k - kcut[ir][2], r0[ir]);
                }
            }
            for j in 0..N_SOURCES {
                let ms = (MS[j] + 1) as usize; // index of J_ms in the table
                let weighted = |fac: f64| y[ik].map(|v| v[j] * C::new(fac, 0.0));
                let mut last = fac[0];
                let [mut y0, mut y1, mut y2] = weighted(last);
                for ir in 0..near {
                    if fac[ir] != last {
                        last = fac[ir];
                        [y0, y1, y2] = weighted(last);
                    }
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
