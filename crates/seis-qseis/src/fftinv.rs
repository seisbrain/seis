//! From spectra to step-response traces (`qsfftinv` and `qswavelet` of
//! QSEIS with the default wavelet, integrated in time as QSEIS's tapered
//! Heaviside wavelet), and the basis components of the crate's
//! convention.

use rayon::prelude::*;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex64 as C;

use crate::COMPONENTS;
use crate::wvint::{Frequencies, Spectra};

/// The time window of a run.
pub(crate) struct Window {
    pub dt: f64,
    pub n: usize,
    /// Start of the window at distance zero, in s.
    pub t_start: f64,
    /// Reduction slowness in s/m.
    pub slw0: f64,
    /// Wavelet duration in s.
    pub tau: f64,
    /// Evaluate the wavelet at real frequencies, as QSEIS does.
    pub legacy: bool,
}

/// The spectrum of the wavelet, the normalised squared half-sine
/// `(2/tau) sin²(pi t/tau)` on `[0, tau]`, at the complex frequencies
/// `l df + i fi` of the spectra. After the damping `exp(2 pi fi t)` of
/// the complex frequencies is undone, the traces are convolved with
/// exactly this wavelet. (QSEIS evaluates it at the real frequencies,
/// [`legacy_wavelet`], which weights the wavelet by `exp(-2 pi fi s)` at
/// its time `s`.)
fn wavelet(nf: usize, df: f64, fi: f64, tau: f64) -> Vec<C> {
    let pi = std::f64::consts::PI;
    // sin(pi y) / (pi y), with its limit at 0.
    let sinc = |y: C| {
        if y.norm() < 1e-6 {
            C::new(1.0, 0.0) - (y * pi).powi(2) / 6.0
        } else {
            (y * pi).sin() / (y * pi)
        }
    };
    let one = C::new(1.0, 0.0);
    (0..nf)
        .map(|l| {
            // The spectrum is exp(-i pi x) sinc(x) / (1 - x²), x = f tau;
            // near x = 1 sinc(x) / (1 - x) is sinc(1 - x) / x.
            let x = C::new(df * l as f64, fi) * tau;
            let s = if (x - one).norm() < 0.5 {
                sinc(one - x) / (x * (one + x))
            } else {
                sinc(x) / (one - x * x)
            };
            (C::new(0.0, -pi) * x).exp() * s
        })
        .collect()
}

/// The spectrum of QSEIS's default wavelet at the real frequencies
/// `l df` (`qswavelet`).
fn legacy_wavelet(nf: usize, df: f64, tau: f64) -> Vec<C> {
    let pi2 = std::f64::consts::TAU;
    let eps = 1.0e-4;
    (0..nf)
        .map(|l| {
            let x = df * l as f64 * tau;
            if x == 0.0 {
                C::new(1.0, 0.0)
            } else if (1.0 - eps..=1.0 + eps).contains(&x) {
                C::new(-1.0 / x / (1.0 + x), 0.0)
            } else {
                C::new(0.0, 1.0 / (pi2 * x * (1.0 + x) * (1.0 - x)))
                    * (C::new(0.0, -pi2 * x).exp() - C::new(1.0, 0.0))
            }
        })
        .collect()
}

/// How each basis component is made from QSEIS's source types (explosion,
/// strike-slip, dip-slip, CLVD, vertical force down, horizontal force
/// north) and components (down, radial, tangential): `(source, component,
/// factor)`, in the order of [`COMPONENTS`].
pub(crate) const BASIS: [(usize, usize, f64); 15] = [
    (1, 0, -1.0), // ZSS: Mxx = -Myy = 1 at azimuth 0, QSEIS's z is down
    (1, 1, 1.0),  // RSS
    (1, 2, -1.0), // TSS: Mxy = -1
    (2, 0, -1.0), // ZDS: Mxz = 1
    (2, 1, 1.0),  // RDS
    (2, 2, 1.0),  // TDS: Myz = -1, the sine term of Mxz
    (3, 0, -2.0), // ZDD: Mzz = 2, Mxx = Myy = -1, twice QSEIS's CLVD
    (3, 1, 2.0),  // RDD
    (0, 0, -1.0), // ZEX
    (0, 1, 1.0),  // REX
    (4, 0, 1.0),  // ZVF: an upward force, QSEIS's is down
    (4, 1, -1.0), // RVF
    (5, 0, -1.0), // ZHF: a north force at azimuth 0
    (5, 1, 1.0),  // RHF
    (5, 2, -1.0), // THF: an east force at azimuth 0
];

/// The basis traces `components` (indices into [`COMPONENTS`]) of
/// `spectra`, `traces[component][distance]`.
pub(crate) fn traces(
    spectra: &Spectra,
    freq: &Frequencies,
    r: &[f64],
    w: &Window,
    components: &[usize],
) -> Vec<Vec<Vec<f64>>> {
    let (nf, df, fi) = (freq.nf, freq.df, freq.fi);
    let nr = spectra.nr;
    let pi2 = std::f64::consts::TAU;
    let wvf = if w.legacy {
        legacy_wavelet(nf, df, w.tau)
    } else {
        wavelet(nf, df, fi, w.tau)
    };
    let mut planner = RealFftPlanner::<f64>::new();
    let fft = planner.plan_fft_inverse(2 * nf);
    let omi = pi2 * fi;
    let one = |c: usize, ir: usize| -> Vec<f64> {
        let (source, component, factor) = BASIS[c];
        let spectrum = &spectra.spectrum[(source * 3 + component) * nr + ir];
        let shift = w.t_start + r[ir] * w.slw0;
        let mut cy: Vec<C> = Vec::with_capacity(nf + 1);
        for (lf, (&g, &wv)) in spectrum.iter().zip(&wvf).enumerate() {
            let f = lf as f64 * df;
            let mut v = g;
            if shift != 0.0 {
                // Time reduction.
                v *= (C::new(-fi, f) * C::new(pi2 * shift, 0.0)).exp();
            }
            cy.push(v * wv);
        }
        // The Nyquist frequency is zero, and the zero-frequency value
        // counts with its real part (QSEIS's complex transform keeps only
        // the real part of the result).
        cy[0].im = 0.0;
        cy.push(C::new(0.0, 0.0));
        let mut out = fft.make_output_vec();
        let mut scratch = fft.make_scratch_vec();
        fft.process_with_scratch(&mut cy, &mut out, &mut scratch)
            .expect("an inverse FFT of the right lengths");
        // The impulse response, undamped and integrated: the step
        // response.
        let mut sum = 0.0;
        (0..w.n)
            .map(|it| {
                let t = it as f64 * w.dt;
                sum += df * out[it] * (-omi * t).exp() * w.dt;
                factor * sum
            })
            .collect()
    };
    debug_assert!(components.iter().all(|&c| c < COMPONENTS.len()));
    components
        .par_iter()
        .map(|&c| (0..nr).map(|ir| one(c, ir)).collect())
        .collect()
}
