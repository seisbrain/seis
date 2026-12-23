//! The windowed cross-correlation (WCC) method (Snieder et al., 2002;
//! SeisDvv.jl's ``wcc``).
//!
//! The lag window is cut into windows of `window_length`, `window_step`
//! apart. Each window of the reference and of the current trace is
//! detrended and Hann tapered; the delay of the current window is the lag
//! of the largest positive value of their cross-correlation within the
//! search bound, refined between samples by a cosine through the peak and
//! its two neighbours (`seis_xcorr::correlate::interpolate`; SeisDvv.jl
//! keeps whole samples and searches every lag). The peak, divided by the
//! windows' tapered energies, is the window's correlation coefficient.
//! dv/v is minus the slope of the delays against the windows' central lags
//! (least squares).
//!
//! The search bound of a window is `max_dvv` times its central lag, the
//! largest delay a change of `max_dvv` gives there (MWCS selects its
//! windows by the same `|delay| <= max_dvv * |lag|`). Integer lags are
//! searched one sample beyond it, so that a delay at the bound can be told
//! from one inside: a window whose refined delay exceeds the bound is
//! `at_bound` and not fitted. Bounding the search keeps a window from
//! jumping to a correlation peak a whole period away (cycle skipping) when
//! the real delays are smaller than half a period.
//!
//! The cross-correlation of two windows oscillates at about their
//! dominant frequency `f_k`, so its other peaks lie about whole periods
//! `1 / f_k` from the main one. Bounds below half a period, `max_dvv *
//! |t_k| < 1 / (2 f_k)` in every window, keep those peaks out of the
//! search. The default `max_dvv` (`None`) is the largest such value,
//! [`default_max_dvv`], with `f_k` the mean frequency of the power
//! spectrum of the reference's tapered window `k`. This is a rule of
//! thumb, not a guarantee: a change beyond it, or a correlation whose
//! peaks are not a period apart, can still skip a cycle.

use std::sync::Arc;

use ndarray::Array2;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use seis_waveform::level::detrend;
use seis_xcorr::correlate::interpolate;

use crate::error::{DvvError, Result};
use crate::fit::{Taper, line};
use crate::input::{
    Geometry, Input, Side, Status, check_row, check_spectra, lag_window, per_row, row_slice,
    window_samples, window_seconds, windows,
};

/// Parameters of [`wcc`].
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    /// `(min_lag, max_lag)`, s, required.
    pub lag_window: Option<(f64, f64)>,
    /// The side(s) of zero lag measured.
    pub side: Side,
    /// Window length (s), required.
    pub window_length: Option<f64>,
    /// Step between windows (s); `None`: half the window length.
    pub window_step: Option<f64>,
    /// Largest `|dv/v|` searched: each window's delay is sought within
    /// `max_dvv` times its central lag (inf: every lag of the window);
    /// `None`: [`default_max_dvv`] of the reference's frequency content.
    pub max_dvv: Option<f64>,
    /// Fit delay against lag with an intercept (else through the origin).
    pub fit_intercept: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            lag_window: None,
            side: Side::Causal,
            window_length: None,
            window_step: None,
            max_dvv: None,
            fit_intercept: true,
        }
    }
}

impl Params {
    /// Checks the parameters on their own.
    pub fn validate(&self) -> Result<()> {
        lag_window(self.lag_window)?;
        window_seconds(self.window_length, self.window_step)?;
        if let Some(v) = self.max_dvv
            && (v.is_nan() || v <= 0.0)
        {
            return Err(DvvError::invalid(format!(
                "max_dvv: must be positive (inf: no limit), got {v}"
            )));
        }
        Ok(())
    }
}

/// The largest `max_dvv` that keeps the search of every window within half
/// a period of its frequency: the smallest `1 / (2 f_k |t_k|)` over the
/// windows of frequency `window_frequency` (Hz) and central lag
/// `window_lag` (s); a window with a frequency or lag that is not positive
/// (NaN: no energy) sets no limit, and with none left the result is
/// infinite.
#[must_use]
pub fn default_max_dvv(window_frequency: &[f64], window_lag: &[f64]) -> f64 {
    window_frequency
        .iter()
        .zip(window_lag)
        .map(|(&f, &t)| f * t.abs())
        .filter(|&ft| ft > 0.0)
        .fold(f64::INFINITY, |m, ft| m.min(0.5 / ft))
}

/// The mean frequency (Hz) of the power of `spectrum`, bins `df` Hz apart
/// from 0 Hz, scaled by its largest magnitude first so that no power
/// overflows; NaN for a spectrum without energy (or with non-finite
/// values).
fn mean_frequency(spectrum: &[Complex<f64>], df: f64) -> f64 {
    let scale = spectrum.iter().fold(0.0_f64, |m, c| m.max(c.norm()));
    if !(scale.is_finite() && scale > 0.0) {
        return f64::NAN;
    }
    let (mut total, mut moment) = (0.0, 0.0);
    for (k, c) in spectrum.iter().enumerate() {
        let p = (c / scale).norm_sqr();
        total += p;
        moment += k as f64 * p;
    }
    moment / total * df
}

/// The length windows are transformed at: the least from `n` of no prime
/// factor past 5. The mean frequency of a window, and so the default of
/// `max_dvv`, is a sum over its bins, hence not dasrust's `transform_length`,
/// which skips the odd ones.
fn fft_len(n: usize) -> usize {
    let smooth = |m: &usize| {
        let divided = |mut m: usize, p: usize| {
            while m.is_multiple_of(p) {
                m /= p;
            }
            m
        };
        [2, 3, 5].into_iter().fold(*m, divided) == 1
    };
    (n.max(1)..).find(smooth).expect("a power of two")
}

/// The results of [`wcc`]: one value per current trace (NaN where
/// `status` is not 0), and per window.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// dv/v (a fraction), minus the slope of delay against lag.
    pub dvv: Vec<f64>,
    /// Its standard error.
    pub dvv_error: Vec<f64>,
    /// The intercept of the fit (s): the delay at zero lag.
    pub intercept: Vec<f64>,
    /// The mean correlation coefficient of the windows fitted.
    pub cc: Vec<f64>,
    /// The windows fitted.
    pub n_windows: Vec<i64>,
    /// [`Status`] code.
    pub status: Vec<i64>,
    /// The central lag of each window (s).
    pub window_lag: Vec<f64>,
    /// The delay of each window (s): positive when the current trace
    /// arrives later; NaN for a window without a positive correlation.
    pub delay: Array2<f64>,
    /// The correlation coefficient of each window at its delay.
    pub window_cc: Array2<f64>,
    /// The window's delay lies beyond its search bound (`max_dvv` times
    /// its central lag): the correlation peak within the bound sits at the
    /// bound, and the window is not fitted.
    pub at_bound: Array2<bool>,
    /// The window's delay was fitted (finite and not `at_bound`, of a
    /// measured trace).
    pub used: Array2<bool>,
    /// The mean frequency (Hz) of the power spectrum of each tapered
    /// window of the reference (NaN for a window without energy).
    pub window_frequency: Vec<f64>,
    /// The `max_dvv` searched: the parameter, or `default_max_dvv`.
    pub max_dvv: f64,
    /// [`default_max_dvv`] of `window_frequency` and `window_lag`.
    pub default_max_dvv: f64,
}

/// What is shared by every current trace.
struct Setup {
    forward: Arc<dyn RealToComplex<f64>>,
    inverse: Arc<dyn ComplexToReal<f64>>,
    taper: Taper,
    len: usize,
    starts: Vec<usize>,
    /// The conjugate spectrum of each reference window and its energy.
    reference: Vec<(Vec<Complex<f64>>, f64)>,
    /// The mean frequency of each reference window (Hz).
    frequency: Vec<f64>,
}

/// Buffers of one thread.
struct Work {
    input: Vec<f64>,
    spectrum: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
    inverse_scratch: Vec<Complex<f64>>,
    row: Vec<f64>,
}

impl Setup {
    fn new(reference: &[f64], g: &Geometry, len: usize, step: usize) -> Result<Self> {
        let fs = g.sampling_rate;
        let size = fft_len(2 * len - 1);
        let starts = windows(g, len, step);
        check_spectra(starts.len(), size / 2 + 1)?;
        let mut planner = RealFftPlanner::<f64>::new();
        let mut s = Self {
            forward: planner.plan_fft_forward(size),
            inverse: planner.plan_fft_inverse(size),
            taper: Taper::new(len, 0.5),
            len,
            starts,
            reference: Vec::new(),
            frequency: Vec::new(),
        };
        let mut w = s.work();
        let df = fs / size as f64;
        let (reference, frequency) = s
            .starts
            .iter()
            .map(|&start| {
                let energy = s.spectrum(reference, start, &mut w);
                let f = mean_frequency(&w.spectrum, df);
                ((w.spectrum.iter().map(|c| c.conj()).collect(), energy), f)
            })
            .unzip();
        (s.reference, s.frequency) = (reference, frequency);
        Ok(s)
    }

    fn work(&self) -> Work {
        Work {
            input: self.forward.make_input_vec(),
            spectrum: self.forward.make_output_vec(),
            scratch: self.forward.make_scratch_vec(),
            inverse_scratch: self.inverse.make_scratch_vec(),
            row: Vec::new(),
        }
    }

    /// The spectrum of the window at `start` of `x`, detrended and
    /// tapered, into `w.spectrum`; returns the window's energy.
    fn spectrum(&self, x: &[f64], start: usize, w: &mut Work) -> f64 {
        let n = self.len;
        let window = &mut w.input[..n];
        window.copy_from_slice(&x[start..start + n]);
        detrend(window);
        self.taper.apply(window);
        let energy = window.iter().map(|v| v * v).sum();
        w.input[n..].fill(0.0);
        let done = self
            .forward
            .process_with_scratch(&mut w.input, &mut w.spectrum, &mut w.scratch);
        debug_assert!(done.is_ok(), "buffers made by the plan");
        energy
    }

    /// The delay (s) and coefficient of the current window `k` of `x`,
    /// the peak searched over integer lags up to `bound` (s) and one sample
    /// beyond it.
    fn delay(&self, x: &[f64], k: usize, fs: f64, bound: f64, w: &mut Work) -> (f64, f64) {
        let energy = self.spectrum(x, self.starts[k], w);
        let (conj_ref, ref_energy) = &self.reference[k];
        let norm = (energy * ref_energy).sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            return (f64::NAN, f64::NAN);
        }
        for (c, r) in w.spectrum.iter_mut().zip(conj_ref) {
            *c *= r;
        }
        // The DC and (even lengths) Nyquist bins of a real signal's
        // spectrum are real; clear their rounding.
        w.spectrum[0].im = 0.0;
        if w.input.len().is_multiple_of(2)
            && let Some(last) = w.spectrum.last_mut()
        {
            last.im = 0.0;
        }
        let done = self.inverse.process_with_scratch(
            &mut w.spectrum,
            &mut w.input,
            &mut w.inverse_scratch,
        );
        debug_assert!(done.is_ok(), "buffers made by the plan");
        // w.input[t] (t >= 0) and w.input[size + t] (t < 0): the sum of
        // current[n + t] * reference[n].
        let size = w.input.len();
        let n = self.len as isize;
        let at = |t: isize| w.input[t.rem_euclid(size as isize) as usize];
        // The lags searched: those within the bound and the first sample
        // beyond it, within the window (an infinite or very large bound
        // searches every lag).
        let reach = (bound * fs).floor() + 1.0;
        let reach = if reach < (n - 1) as f64 {
            reach as isize
        } else {
            n - 1
        };
        let (mut best, mut value) = (-reach, f64::NEG_INFINITY);
        for t in -reach..=reach {
            if at(t) > value {
                (best, value) = (t, at(t));
            }
        }
        if value <= 0.0 {
            return (f64::NAN, f64::NAN);
        }
        let (offset, peak) = if best > -reach && best < reach {
            interpolate(at(best - 1), value, at(best + 1))
        } else {
            (0.0, value)
        };
        // realfft's inverse is unnormalized: the sums are `size` times.
        let cc = (peak / (size as f64 * norm)).clamp(-1.0, 1.0);
        ((best as f64 + offset) / fs, cc)
    }
}

/// dv/v of each current trace against the reference by WCC.
///
/// # Errors
///
/// [`crate::DvvError::Invalid`] for invalid parameters or inputs (see
/// [`Params::validate`] and [`Input`]): also a window longer than the lag
/// window (or than a side of it).
pub fn wcc(input: &Input<'_>, params: &Params) -> Result<Output> {
    params.validate()?;
    let g = input.geometry(lag_window(params.lag_window)?, params.side)?;
    let fs = g.sampling_rate;
    let (len, step) = window_samples(&g, params.window_length, params.window_step, 3)?;
    let mut buf = Vec::new();
    let setup = Setup::new(row_slice(input.reference, &mut buf), &g, len, step)?;
    let nw = setup.starts.len();
    let window_lag: Vec<f64> = setup
        .starts
        .iter()
        .map(|&s| g.lag(s) + (len - 1) as f64 / (2.0 * fs))
        .collect();
    let default = default_max_dvv(&setup.frequency, &window_lag);
    let max_dvv = params.max_dvv.unwrap_or(default);
    let bounds: Vec<f64> = window_lag.iter().map(|t| max_dvv * t.abs()).collect();
    let rows = per_row(
        input.current.nrows(),
        || setup.work(),
        |w, r| {
            let mut row = std::mem::take(&mut w.row);
            let x = row_slice(input.current.row(r), &mut row);
            let delays = check_row(x, &g).map(|()| {
                (0..nw)
                    .map(|k| setup.delay(x, k, fs, bounds[k], w))
                    .collect::<Vec<_>>()
            });
            w.row = row;
            delays
        },
    );
    let n = rows.len();
    let mut out = Output {
        dvv: Vec::with_capacity(n),
        dvv_error: Vec::with_capacity(n),
        intercept: Vec::with_capacity(n),
        cc: Vec::with_capacity(n),
        n_windows: Vec::with_capacity(n),
        status: Vec::with_capacity(n),
        delay: Array2::from_elem((n, nw), f64::NAN),
        window_cc: Array2::from_elem((n, nw), f64::NAN),
        at_bound: Array2::from_elem((n, nw), false),
        used: Array2::from_elem((n, nw), false),
        window_lag,
        window_frequency: setup.frequency.clone(),
        max_dvv,
        default_max_dvv: default,
    };
    for (r, row) in rows.into_iter().enumerate() {
        let fitted = row.and_then(|delays| {
            let (mut x, mut y, mut cc) = (vec![], vec![], 0.0);
            for (k, &(d, c)) in delays.iter().enumerate() {
                out.delay[[r, k]] = d;
                out.window_cc[[r, k]] = c;
                let beyond = d.abs() > bounds[k];
                out.at_bound[[r, k]] = beyond;
                if d.is_finite() && !beyond {
                    out.used[[r, k]] = true;
                    x.push(out.window_lag[k]);
                    y.push(d);
                    cc += c;
                }
            }
            line(&x, &y, None, params.fit_intercept)
                .map(|f| (f, cc / x.len() as f64, x.len()))
                .ok_or(Status::TooFewWindows)
        });
        match fitted {
            Ok((f, cc, used)) => {
                out.dvv.push(-f.slope);
                out.dvv_error.push(f.slope_error);
                out.intercept.push(f.intercept);
                out.cc.push(cc);
                out.n_windows.push(used as i64);
                out.status.push(Status::Measured as i64);
            }
            Err(status) => {
                out.used.row_mut(r).fill(false);
                out.dvv.push(f64::NAN);
                out.dvv_error.push(f64::NAN);
                out.intercept.push(f64::NAN);
                out.cc.push(f64::NAN);
                out.n_windows.push(0);
                out.status.push(status as i64);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testdata::{coda, pair};
    use approx::assert_relative_eq;
    use ndarray::Array1;
    use proptest::prelude::*;

    fn params(window: (f64, f64), side: Side) -> Params {
        Params {
            lag_window: Some(window),
            side,
            window_length: Some(6.0),
            window_step: Some(6.0),
            ..Params::default()
        }
    }

    #[test]
    fn recovers_known_dvv() {
        let truth = [-0.004, 0.0, 0.002, 0.004];
        let (r, c) = pair(&truth, 20.0, 0.0, 1601);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 20.0,
            start_lag: 0.0,
        };
        let out = wcc(&inp, &params((5.0, 75.0), Side::Causal)).unwrap();
        for (k, &d) in truth.iter().enumerate() {
            assert_eq!(out.status[k], 0);
            assert_relative_eq!(out.dvv[k], d, epsilon = 5e-4);
            assert!(out.cc[k] > 0.9 && out.cc[k] <= 1.0);
        }
        assert!(out.delay.row(1).iter().all(|d| d.abs() < 1e-9));
        assert!(out.window_cc.row(1).iter().all(|c| (c - 1.0).abs() < 1e-9));
    }

    #[test]
    fn shift_of_whole_samples() {
        // A pure shift of 3 samples: every delay is 3 samples.
        let fs = 10.0;
        let r = Array1::from_shape_fn(600, |i| coda(i as f64 / fs));
        let c = Array2::from_shape_fn((1, 600), |(_, i)| coda((i as f64 - 3.0) / fs));
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: fs,
            start_lag: 0.0,
        };
        // A shift, not a velocity change: search every lag.
        let mut p = params((5.0, 55.0), Side::Causal);
        p.fit_intercept = false;
        p.max_dvv = Some(f64::INFINITY);
        let out = wcc(&inp, &p).unwrap();
        for d in &out.delay {
            assert_relative_eq!(*d, 0.3, epsilon = 1e-3);
        }
    }

    #[test]
    fn delays_beyond_the_bound_are_left_out() {
        // A pure shift of 0.3 s: the windows whose bound, max_dvv times
        // the central lag, is below 0.3 s are at the bound and not fitted;
        // the others find the shift.
        let fs = 10.0;
        let r = Array1::from_shape_fn(600, |i| coda(i as f64 / fs));
        let c = Array2::from_shape_fn((1, 600), |(_, i)| coda((i as f64 - 3.0) / fs));
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: fs,
            start_lag: 0.0,
        };
        let mut p = params((5.0, 55.0), Side::Causal);
        p.max_dvv = Some(0.02);
        let out = wcc(&inp, &p).unwrap();
        let beyond: Vec<bool> = out.window_lag.iter().map(|t| 0.02 * t < 0.3).collect();
        assert!(beyond.iter().any(|&b| b) && beyond.iter().any(|&b| !b));
        for (k, &b) in beyond.iter().enumerate() {
            assert_eq!(out.at_bound[[0, k]], b, "window {k}");
            assert_eq!(out.used[[0, k]], !b, "window {k}");
            if !b {
                assert_relative_eq!(out.delay[[0, k]], 0.3, epsilon = 1e-3);
            }
        }
        assert_eq!(out.status[0], 0);
        assert_eq!(
            out.n_windows[0],
            beyond.iter().filter(|&&b| !b).count() as i64
        );
    }

    #[test]
    fn the_bound_limits_the_search() {
        // The current window holds the reference shifted by 1 sample and,
        // stronger, by 10 samples (0.5 s): the full search takes the far
        // peak in most windows; with a bound of 0.005 times the lag (0.04
        // to 0.26 s) no window reaches it, and the used delays lie within
        // their bounds.
        let fs = 20.0;
        let r = Array1::from_shape_fn(1200, |i| coda(i as f64 / fs));
        let c = Array2::from_shape_fn((1, 1200), |(_, i)| {
            0.5 * coda((i as f64 - 1.0) / fs) + coda((i as f64 - 10.0) / fs)
        });
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: fs,
            start_lag: 0.0,
        };
        let far = |out: &Output| out.delay.iter().filter(|d| (*d - 0.5).abs() < 0.05).count();
        let mut p = params((5.0, 55.0), Side::Causal);
        p.max_dvv = Some(f64::INFINITY);
        let full = wcc(&inp, &p).unwrap();
        assert!(far(&full) >= 5, "{:?}", full.delay);
        assert!(full.at_bound.iter().all(|&b| !b));
        p.max_dvv = Some(0.005);
        let bounded = wcc(&inp, &p).unwrap();
        assert_eq!(far(&bounded), 0, "{:?}", bounded.delay);
        for (k, &t) in bounded.window_lag.iter().enumerate() {
            let d = bounded.delay[[0, k]];
            assert_eq!(bounded.used[[0, k]], d.abs() <= 0.005 * t);
            assert_eq!(bounded.at_bound[[0, k]], d.abs() > 0.005 * t);
        }
    }

    #[test]
    fn a_stronger_peak_two_samples_out_does_not_win() {
        // White noise and the same noise with a stronger echo two samples
        // later: with a bound under one sample, the search stops at the
        // first sample beyond it and finds the direct peak at zero.
        let fs = 10.0;
        // splitmix64: white noise without correlation between samples.
        let noise = |i: usize| {
            let mut z = (i as u64)
                .wrapping_add(1)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (z ^ (z >> 31)) as f64 / u64::MAX as f64 - 0.5
        };
        let r = Array1::from_shape_fn(600, noise);
        let c = Array2::from_shape_fn((1, 600), |(_, i)| {
            noise(i) + if i >= 2 { 1.5 * noise(i - 2) } else { 0.0 }
        });
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: fs,
            start_lag: 0.0,
        };
        let mut p = params((30.0, 55.0), Side::Causal);
        p.max_dvv = Some(0.0017); // bounds of 0.56 to 0.88 samples
        let out = wcc(&inp, &p).unwrap();
        assert!(
            out.used.iter().all(|&u| u),
            "{:?} {:?}",
            out.at_bound,
            out.delay
        );
        assert!(out.delay.iter().all(|d| d.abs() < 0.5 / fs));
        assert_eq!(out.status[0], 0);
    }

    #[test]
    fn transform_lengths_keep_the_odd_ones() {
        for (n, length) in [(5, 5), (45, 45), (47, 48), (121, 125), (1021, 1024)] {
            assert_eq!(fft_len(n), length);
        }
    }

    #[test]
    fn default_bound_follows_the_frequency_content() {
        // Tones of 1, 2 and 4 Hz under a decaying envelope: every window's
        // frequency is the tone's, and the default bound is half its period
        // at the latest window; an explicit max_dvv is searched as given.
        let fs = 20.0;
        for f in [1.0, 2.0, 4.0] {
            let tone = |i: usize| {
                let t = i as f64 / fs;
                (2.0 * std::f64::consts::PI * f * t).sin() * (-t / 40.0).exp()
            };
            let r = Array1::from_shape_fn(1200, tone);
            let c = Array2::from_shape_fn((1, 1200), |(_, i)| tone(i));
            let inp = Input {
                reference: r.view(),
                current: c.view(),
                sampling_rate: fs,
                start_lag: 0.0,
            };
            let mut p = params((5.0, 55.0), Side::Causal);
            let out = wcc(&inp, &p).unwrap();
            for &fk in &out.window_frequency {
                assert_relative_eq!(fk, f, max_relative = 0.05);
            }
            let k = out.window_lag.len() - 1;
            let latest = 0.5 / (out.window_frequency[k] * out.window_lag[k]);
            assert_relative_eq!(out.default_max_dvv, latest, max_relative = 1e-3);
            assert_eq!(out.max_dvv, out.default_max_dvv);
            assert_eq!(out.status[0], 0);
            p.max_dvv = Some(0.3);
            let wide = wcc(&inp, &p).unwrap();
            assert_eq!(wide.max_dvv, 0.3);
            assert_eq!(wide.default_max_dvv, out.default_max_dvv);
        }
    }

    #[test]
    fn default_bound_takes_the_tightest_window() {
        // 1 Hz (amplitude 3) up to 30 s and 8 Hz after: the late windows
        // set the bound, far below what the 1 Hz windows, or the mean
        // frequency of all windows together, would allow. A change of
        // -0.0008 lies within it and is measured with its sign.
        let fs = 20.0;
        let x = |t: f64| {
            let tau = 2.0 * std::f64::consts::PI;
            if t < 30.0 {
                3.0 * (tau * t).sin()
            } else {
                (tau * 8.0 * t + 0.3 * (tau * 0.37 * t).sin()).sin()
            }
        };
        let r = Array1::from_shape_fn(1200, |i| x(i as f64 / fs));
        let c = Array2::from_shape_fn((1, 1200), |(_, i)| x(i as f64 / fs * (1.0 - 0.0008)));
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: fs,
            start_lag: 0.0,
        };
        let p = Params {
            window_length: Some(5.0),
            window_step: Some(5.0),
            ..params((5.0, 55.0), Side::Causal)
        };
        let out = wcc(&inp, &p).unwrap();
        let (first, last) = (0, out.window_lag.len() - 1);
        assert_relative_eq!(out.window_frequency[first], 1.0, max_relative = 0.1);
        assert_relative_eq!(out.window_frequency[last], 8.0, max_relative = 0.05);
        let latest = 0.5 / (out.window_frequency[last] * out.window_lag[last]);
        assert_relative_eq!(out.default_max_dvv, latest);
        assert!(out.default_max_dvv < 0.0013);
        assert_eq!(out.status[0], 0);
        assert_relative_eq!(out.dvv[0], -0.0008, epsilon = 1e-4);
        // Scaled by 1e150 (powers near overflow), the frequencies stay.
        let big = &r * 1e150;
        let scaled = wcc(
            &Input {
                reference: big.view(),
                ..inp.clone()
            },
            &p,
        )
        .unwrap();
        for (a, b) in scaled.window_frequency.iter().zip(&out.window_frequency) {
            assert_relative_eq!(*a, *b, max_relative = 1e-12);
        }
        assert_relative_eq!(
            scaled.default_max_dvv,
            out.default_max_dvv,
            max_relative = 1e-12
        );
    }

    #[test]
    fn default_bound_without_energy() {
        // A reference silent in every window (its only sample beyond the
        // last one) has no window frequency and no limit.
        let fs = 20.0;
        let mut r = Array1::zeros(1200);
        r[1080] = 1.0;
        let c = Array2::from_elem((1, 1200), 1.0);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: fs,
            start_lag: 0.0,
        };
        let out = wcc(&inp, &params((5.0, 55.0), Side::Causal)).unwrap();
        assert!(out.window_lag.iter().all(|t| t + 3.0 < 54.0));
        assert!(out.window_frequency.iter().all(|f| f.is_nan()));
        assert_eq!(out.default_max_dvv, f64::INFINITY);
        assert_eq!(out.max_dvv, f64::INFINITY);
        assert_eq!(
            default_max_dvv(&[2.0, f64::NAN], &[0.0, 5.0]),
            f64::INFINITY
        );
        assert_eq!(default_max_dvv(&[2.0, 1.0], &[-5.0, 2.0]), 0.05);
    }

    #[test]
    fn shift_between_samples() {
        // Shifts of 0.3 and -1.6 samples: within 0.03 sample, where the
        // nearest sample would be 0.3 and 0.4 sample off.
        let fs = 20.0;
        let r = Array1::from_shape_fn(1200, |i| coda(i as f64 / fs));
        for shift in [0.3, -1.6] {
            let c = Array2::from_shape_fn((1, 1200), |(_, i)| coda((i as f64 - shift) / fs));
            let inp = Input {
                reference: r.view(),
                current: c.view(),
                sampling_rate: fs,
                start_lag: 0.0,
            };
            // A shift, not a velocity change: search every lag.
            let p = Params {
                max_dvv: Some(f64::INFINITY),
                ..params((5.0, 55.0), Side::Causal)
            };
            let out = wcc(&inp, &p).unwrap();
            for d in &out.delay {
                assert!((d * fs - shift).abs() < 0.03, "{} vs {shift}", d * fs);
            }
        }
    }

    #[test]
    fn constant_windows_are_left_out() {
        // A current trace constant (0.1) after 15 s: its windows there
        // have no delay; one window remains, too few to fit.
        let (r, mut c) = pair(&[0.0], 20.0, 0.0, 1601);
        c.row_mut(0).iter_mut().skip(300).for_each(|v| *v = 0.1);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 20.0,
            start_lag: 0.0,
        };
        let mut p = params((5.0, 55.0), Side::Causal);
        p.window_length = Some(10.0);
        p.window_step = Some(10.0);
        let out = wcc(&inp, &p).unwrap();
        assert_eq!(out.window_lag.len(), 5);
        assert!(out.delay.row(0).iter().skip(1).all(|d| d.is_nan()));
        assert_eq!(out.status[0], 3);
    }

    #[test]
    fn both_sides() {
        let (r, c) = pair(&[0.004], 20.0, -80.0, 3201);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 20.0,
            start_lag: -80.0,
        };
        // Delays of up to 0.29 s, about half a period at the windows'
        // dominant frequencies (1.7 Hz): above the default bound.
        for side in [Side::Acausal, Side::Both] {
            let p = Params {
                max_dvv: Some(0.01),
                ..params((5.0, 75.0), side)
            };
            let out = wcc(&inp, &p).unwrap();
            assert!(out.default_max_dvv < 0.0045);
            assert_relative_eq!(out.dvv[0], 0.004, epsilon = 5e-4);
        }
    }

    #[test]
    fn statuses() {
        let (r, mut c) = pair(&[0.0, 0.0, 0.0], 20.0, 0.0, 1601);
        c[[0, 3]] = f64::NAN;
        c.row_mut(1).fill(1.0);
        // Silent except for one window: too few windows to fit.
        c.row_mut(2).fill(0.0);
        c[[2, 101]] = 1.0;
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 20.0,
            start_lag: 0.0,
        };
        let out = wcc(&inp, &params((5.0, 75.0), Side::Causal)).unwrap();
        assert_eq!(out.status, vec![1, 2, 3]);
        assert!(out.dvv.iter().all(|d| d.is_nan()));
        assert!(params((5.0, 75.0), Side::Causal).validate().is_ok());
        for max_dvv in [0.0, -0.1, f64::NAN] {
            let bad = Params {
                max_dvv: Some(max_dvv),
                ..params((5.0, 75.0), Side::Causal)
            };
            assert!(bad.validate().unwrap_err().to_string().contains("max_dvv"));
        }
        for (length, step) in [(Some(-1.0), None), (Some(6.0), Some(f64::NAN))] {
            let bad = Params {
                window_length: length,
                window_step: step,
                ..params((5.0, 75.0), Side::Causal)
            };
            assert!(bad.validate().is_err());
        }
        // Spectra of overlapping windows beyond MAX_SPECTRUM_VALUES.
        let n = 100_001;
        let r = Array1::from_shape_fn(n, |i| coda(i as f64 / 100.0));
        let c = Array2::zeros((1, n));
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 1.0,
            start_lag: 0.0,
        };
        let mut p = params((0.0, 100_000.0), Side::Causal);
        p.window_length = Some(50_000.0);
        p.window_step = Some(1.0);
        let err = wcc(&inp, &p).unwrap_err().to_string();
        assert!(err.contains("spectral values"), "{err}");
        assert!(
            Params {
                window_length: None,
                ..params((5.0, 75.0), Side::Causal)
            }
            .validate()
            .is_err()
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(16))]
        #[test]
        fn recovers_any_dvv(dvv in -0.004f64..0.004) {
            let (r, c) = pair(&[dvv], 20.0, 0.0, 1601);
            let inp = Input {
                reference: r.view(),
                current: c.view(),
                sampling_rate: 20.0,
                start_lag: 0.0,
            };
            let out = wcc(&inp, &params((5.0, 75.0), Side::Causal)).unwrap();
            prop_assert_eq!(out.status[0], 0);
            prop_assert!((out.dvv[0] - dvv).abs() < 1e-3, "{} vs {}", out.dvv[0], dvv);
        }
    }
}
