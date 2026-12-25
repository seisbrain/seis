//! From spectra to step-response traces: band-limited by the taper of
//! [`crate::band`] (or `qsfftinv` and `qswavelet` of QSEIS with its default
//! wavelet), integrated in time, and the basis components of the crate's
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
    /// Start of each distance's window (QSEIS's time reduction), in s.
    pub starts: Vec<f64>,
    pub filter: Filter,
}

/// How the traces are band-limited.
pub(crate) enum Filter {
    /// Flat to this frequency (Hz), tapered to zero at twice it
    /// ([`crate::band`]), and integrated exactly.
    Band(f64),
    /// QSEIS's wavelet of this duration (s) at real frequencies, and its
    /// running sum (`legacy_qseis`).
    Wavelet(f64),
}

/// `sin(pi y) / (pi y)` at complex `y`, with its limit at 0.
fn sinc(y: C) -> C {
    let pi = std::f64::consts::PI;
    if y.norm() < 1e-6 {
        C::new(1.0, 0.0) - (y * pi).powi(2) / 6.0
    } else {
        (y * pi).sin() / (y * pi)
    }
}

/// The band limit and the sample integration of [`Filter::Band`] at the
/// complex frequencies `l df + i fi`: the taper [`crate::band`] at the real
/// frequencies, as `seis.synthetic.hspec96` applies it, times the spectrum of
/// the mean over the preceding sample interval, `exp(-i pi x) sinc(x)` with
/// `x = (l df + i fi) dt`. That mean is exact at the complex frequencies, so
/// once the damping is undone, the running sum of the samples times `dt` is
/// the integral of the band-limited impulse response up to each sample:
/// point samples of the step response.
fn band(nf: usize, df: f64, fi: f64, dt: f64, max_frequency: f64) -> Vec<C> {
    (0..nf)
        .map(|l| {
            let x = C::new(df * l as f64, fi) * dt;
            let mean = (C::new(0.0, -std::f64::consts::PI) * x).exp() * sinc(x);
            mean * crate::band(df * l as f64, max_frequency)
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
    w: &Window,
    components: &[usize],
) -> Vec<Vec<Vec<f64>>> {
    let (nf, df, fi) = (freq.nf, freq.df, freq.fi);
    let nr = spectra.nr;
    let pi2 = std::f64::consts::TAU;
    let wvf = match w.filter {
        Filter::Wavelet(tau) => legacy_wavelet(nf, df, tau),
        Filter::Band(fmax) => band(nf, df, fi, w.dt, fmax),
    };
    let nt = freq.nt;
    let mut planner = RealFftPlanner::<f64>::new();
    let fft = planner.plan_fft_inverse(2 * nt);
    let omi = pi2 * fi;
    let one = |c: usize, ir: usize| -> Vec<f64> {
        let (source, component, factor) = BASIS[c];
        let spectrum = &spectra.spectrum[(source * 3 + component) * nr + ir];
        let shift = w.starts[ir];
        let mut cy: Vec<C> = Vec::with_capacity(nt + 1);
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
        cy.resize(nt + 1, C::new(0.0, 0.0));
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
