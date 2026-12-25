//! The moving-window cross-spectrum (MWCS) method (Clarke et al., 2011,
//! after Poupinet et al., 1984), as in MSNoise before 2.0 and SeisDvv.jl.
//!
//! The lag window is cut into windows of `window_length`, `window_step`
//! apart. Each window of the reference and of the current trace is
//! detrended, tapered (a Hann taper over 42.5 % of each end) and Fourier
//! transformed, zero-padded to `2^(ceil(log2 n) + 2)` samples. The cross
//! spectrum `X = F_ref conj(F_cur)` and both power spectra are smoothed by
//! a moving mean over `2 smoothing_half_window + 1` frequencies; the
//! coherence is `|X| / sqrt(|F_ref|^2 |F_cur|^2)` (smoothed). The phase of
//! `X`, unwrapped across the band from its lowest bin (its principal
//! value), grows as `2 pi f dt` for a delay `dt` of the
//! current window: `dt` is the slope of a weighted least-squares line
//! through the origin over the frequencies of `[frequency_min, frequency_max]`, with
//! Clarke et al.'s weights `sqrt(c^2 / (1 - c^2) sqrt(|X|))` (coherence
//! `c`, at most 0.99) and their error. dv/v is minus the slope of the
//! delays against the windows' central lags, fitted by weighted least
//! squares (weights `1 / error^2`) over the windows that pass
//! `min_coherence`, `max_delay_error` and `max_dvv`.

use std::sync::Arc;

use ndarray::Array2;
use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};
use seis_waveform::level::detrend;

use crate::error::{DvvError, Result};
use crate::fit::{Taper, line};
use crate::input::{
    Geometry, Input, Side, Status, band, check_row, check_spectra, lag_window, per_row, row_slice,
    window_samples, window_seconds, windows,
};

/// The fraction of each end of a window tapered (85 % in all).
const TAPER: f64 = 0.425;

/// Coherences at or above this give the weight of this coherence.
const MAX_COHERENCE: f64 = 0.99;

/// Per-window delay errors are taken as at least this many samples in the
/// weights of the fit (an exact match has an error of 0).
const MIN_ERROR_SAMPLES: f64 = 1e-9;

/// Parameters of [`mwcs`].
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    /// `(lag_min, lag_max)`, s, required.
    pub lag_window: Option<(f64, f64)>,
    /// The side(s) of zero lag measured.
    pub side: Side,
    /// Window length (s), required.
    pub window_length: Option<f64>,
    /// Step between windows (s); `None`: half the window length.
    pub window_step: Option<f64>,
    /// Low end of the band of the phase fit (Hz), required.
    pub frequency_min: Option<f64>,
    /// High end of the band (Hz), required.
    pub frequency_max: Option<f64>,
    /// Half width (frequencies) of the moving mean smoothing the spectra.
    pub smoothing_half_window: usize,
    /// Windows of a lower mean coherence in the band are not fitted.
    pub min_coherence: f64,
    /// Windows of a larger delay error (s) are not fitted.
    pub max_delay_error: f64,
    /// Windows whose `|delay / lag|` exceeds this are not fitted.
    pub max_dvv: f64,
    /// Fit delay against lag with an intercept (else through the origin).
    pub fit_intercept: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            lag_window: None,
            side: Side::Both,
            window_length: None,
            window_step: None,
            frequency_min: None,
            frequency_max: None,
            smoothing_half_window: 5,
            min_coherence: 0.65,
            max_delay_error: 0.1,
            max_dvv: 0.1,
            fit_intercept: true,
        }
    }
}

impl Params {
    /// Checks the parameters on their own.
    pub fn validate(&self) -> Result<()> {
        lag_window(self.lag_window)?;
        band(self.frequency_min, self.frequency_max)?;
        window_seconds(self.window_length, self.window_step)?;
        if !(self.min_coherence.is_finite() && (0.0..=1.0).contains(&self.min_coherence)) {
            return Err(DvvError::invalid(format!(
                "min_coherence: must be in [0, 1], got {}",
                self.min_coherence
            )));
        }
        for (name, v) in [
            ("max_delay_error", self.max_delay_error),
            ("max_dvv", self.max_dvv),
        ] {
            if v.is_nan() || v <= 0.0 {
                return Err(DvvError::invalid(format!(
                    "{name}: must be positive (inf: no limit), got {v}"
                )));
            }
        }
        Ok(())
    }
}

/// The results of [`mwcs`]: one value per current trace (NaN where
/// `status` is not 0), and per window.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// dv/v (a fraction), minus the slope of delay against lag.
    pub dvv: Vec<f64>,
    /// Its standard error.
    pub dvv_error: Vec<f64>,
    /// The intercept of the fit (s): the delay at zero lag.
    pub intercept: Vec<f64>,
    /// The mean coherence of the windows fitted.
    pub coherence: Vec<f64>,
    /// The windows fitted.
    pub n_windows: Vec<i64>,
    /// [`Status`] code.
    pub status: Vec<i64>,
    /// The central lag of each window (s).
    pub window_lag: Vec<f64>,
    /// The delay of each window (s; current trace, rows, after the
    /// reference): positive when the current trace arrives later.
    pub delay: Array2<f64>,
    /// The error of each delay (s).
    pub delay_error: Array2<f64>,
    /// The mean coherence of each window in the band.
    pub window_coherence: Array2<f64>,
    /// Whether each window passed the selection and was fitted.
    pub used: Array2<bool>,
}

/// One window of one trace.
#[derive(Debug, Clone, Copy)]
struct Delay {
    delay: f64,
    error: f64,
    coherence: f64,
}

/// What is shared by every current trace: the reference windows'
/// spectra and the frequency band.
struct Setup {
    fft: Arc<dyn RealToComplex<f64>>,
    taper: Taper,
    len: usize,
    starts: Vec<usize>,
    /// The reference spectrum of each window, bins `0..=last`.
    reference: Vec<Vec<Complex<f64>>>,
    /// The first and last bin of the band.
    band: (usize, usize),
    /// The last bin the smoothing reaches.
    last: usize,
    half: usize,
    /// Angular frequency of each bin of the band.
    omega: Vec<f64>,
}

/// Buffers of one thread.
struct Work {
    input: Vec<f64>,
    spectrum: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
    cross: Vec<Complex<f64>>,
    power: Vec<f64>,
    ref_power: Vec<f64>,
    weights: Vec<f64>,
    phase: Vec<f64>,
    row: Vec<f64>,
}

impl Setup {
    fn work(&self) -> Work {
        Work {
            input: self.fft.make_input_vec(),
            spectrum: self.fft.make_output_vec(),
            scratch: self.fft.make_scratch_vec(),
            cross: Vec::new(),
            power: Vec::new(),
            ref_power: Vec::new(),
            weights: Vec::new(),
            phase: Vec::new(),
            row: Vec::new(),
        }
    }

    /// The spectrum, bins `0..=last`, of the window at `start` of `x`,
    /// detrended and tapered, into `w.spectrum`.
    fn spectrum(&self, x: &[f64], start: usize, w: &mut Work) {
        let n = self.len;
        w.input[..n].copy_from_slice(&x[start..start + n]);
        detrend(&mut w.input[..n]);
        self.taper.apply(&mut w.input[..n]);
        w.input[n..].fill(0.0);
        let done = self
            .fft
            .process_with_scratch(&mut w.input, &mut w.spectrum, &mut w.scratch);
        debug_assert!(done.is_ok(), "buffers made by the plan");
    }

    /// The delay of the current window `k` (spectrum in `w.spectrum`).
    fn delay(&self, k: usize, w: &mut Work) -> Delay {
        let (lo, hi) = self.band;
        let nf = self.last + 1;
        let reference = &self.reference[k];
        // Cross and power spectra, as prefix sums for the moving mean.
        w.cross.clear();
        w.power.clear();
        w.ref_power.clear();
        let (mut cx, mut pc, mut pr) = (Complex::new(0.0, 0.0), 0.0, 0.0);
        w.cross.push(cx);
        w.power.push(pc);
        w.ref_power.push(pr);
        for (r, c) in reference.iter().zip(&w.spectrum[..nf]) {
            cx += r * c.conj();
            pc += c.norm_sqr();
            pr += r.norm_sqr();
            w.cross.push(cx);
            w.power.push(pc);
            w.ref_power.push(pr);
        }
        let h = self.half;
        let mean_at = |k: usize| {
            let (a, b) = (k.saturating_sub(h), (k + h).min(self.last));
            let count = (b - a + 1) as f64;
            (
                (w.cross[b + 1] - w.cross[a]) / count,
                (w.power[b + 1] - w.power[a]) / count,
                (w.ref_power[b + 1] - w.ref_power[a]) / count,
            )
        };
        // Phase of the smoothed cross spectrum, unwrapped across the band
        // from its lowest bin, whose phase is its principal value (0 at 0
        // Hz): the true delay is less than half a period there, so that is
        // right unless noise moves the phase by half a cycle. Bins below
        // the band, where the traces may hold only noise, do not move it by
        // whole cycles (SeisDvv.jl and MSNoise unwrap from 0 Hz).
        w.phase.clear();
        w.weights.clear();
        let mut previous = 0.0;
        let mut coherence_sum = 0.0;
        for bin in lo..=hi {
            let (x, power, ref_power) = mean_at(bin);
            let mut phi = if bin == 0 { 0.0 } else { x.arg() };
            if bin > lo {
                let d = phi - previous;
                phi -= (2.0 * std::f64::consts::PI)
                    * ((d + std::f64::consts::PI) / (2.0 * std::f64::consts::PI)).floor();
            }
            previous = phi;
            let (dcs, dc, dr) = (x.norm(), power.sqrt(), ref_power.sqrt());
            let c = if dc > 0.0 && dr > 0.0 {
                (dcs / (dr * dc)).min(1.0)
            } else {
                0.0
            };
            coherence_sum += c;
            let c = c.min(MAX_COHERENCE);
            let wc = 1.0 / (1.0 / (c * c) - 1.0);
            w.weights.push((wc * dcs.sqrt()).sqrt());
            w.phase.push(phi);
        }
        let nb = self.omega.len();
        let coherence = coherence_sum / nb as f64;
        let (mut swvp, mut swv2, mut sw2v2) = (0.0, 0.0, 0.0);
        for ((&v, &wt), &phi) in self.omega.iter().zip(&w.weights).zip(&w.phase) {
            swvp += wt * v * phi;
            swv2 += wt * v * v;
            sw2v2 += wt * wt * v * v;
        }
        if swv2.is_nan() || swv2 <= 0.0 {
            return Delay {
                delay: f64::NAN,
                error: f64::NAN,
                coherence,
            };
        }
        let m = swvp / swv2;
        let misfit: f64 = self
            .omega
            .iter()
            .zip(&w.phase)
            .map(|(v, phi)| (phi - m * v).powi(2))
            .sum::<f64>()
            / (nb - 1) as f64;
        Delay {
            delay: m,
            error: (misfit * sw2v2 / (swv2 * swv2)).sqrt(),
            coherence,
        }
    }
}

/// dv/v of each current trace against the reference by MWCS.
///
/// # Errors
///
/// [`DvvError::Invalid`] for invalid parameters or inputs (see
/// [`Params::validate`] and [`Input`]): also a window longer than the lag
/// window (or than a side of it), fewer than 2 frequencies of the padded
/// windows in the band, or `frequency_max` above the Nyquist frequency.
pub fn mwcs(input: &Input<'_>, params: &Params) -> Result<Output> {
    params.validate()?;
    let g = input.geometry(lag_window(params.lag_window)?, params.side)?;
    let (fmin, fmax) = band(params.frequency_min, params.frequency_max)?;
    let fs = g.sampling_rate;
    if fmax > fs / 2.0 {
        return Err(DvvError::invalid(format!(
            "frequency_max ({fmax} Hz) is above the Nyquist frequency ({} Hz)",
            fs / 2.0
        )));
    }
    let (len, step) = window_samples(&g, params.window_length, params.window_step, 4)?;
    let setup = setup(
        input,
        &g,
        len,
        step,
        (fmin, fmax),
        params.smoothing_half_window,
    )?;
    let nw = setup.starts.len();
    let window_lag: Vec<f64> = setup
        .starts
        .iter()
        .map(|&s| g.lag(s) + (len - 1) as f64 / (2.0 * fs))
        .collect();
    let rows = per_row(
        input.current.nrows(),
        || setup.work(),
        |w, r| {
            let mut row = std::mem::take(&mut w.row);
            let x = row_slice(input.current.row(r), &mut row);
            let delays = check_row(x, &g).map(|()| {
                (0..nw)
                    .map(|k| {
                        setup.spectrum(x, setup.starts[k], w);
                        setup.delay(k, w)
                    })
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
        coherence: Vec::with_capacity(n),
        n_windows: Vec::with_capacity(n),
        status: Vec::with_capacity(n),
        delay: Array2::from_elem((n, nw), f64::NAN),
        delay_error: Array2::from_elem((n, nw), f64::NAN),
        window_coherence: Array2::from_elem((n, nw), f64::NAN),
        used: Array2::from_elem((n, nw), false),
        window_lag,
    };
    let floor = MIN_ERROR_SAMPLES / fs;
    for (r, row) in rows.into_iter().enumerate() {
        let fitted = row.and_then(|delays| {
            let (mut x, mut y, mut wt, mut coh) = (vec![], vec![], vec![], 0.0);
            for (k, d) in delays.iter().enumerate() {
                out.delay[[r, k]] = d.delay;
                out.delay_error[[r, k]] = d.error;
                out.window_coherence[[r, k]] = d.coherence;
                let lag = out.window_lag[k];
                let ok = d.delay.is_finite()
                    && d.error.is_finite()
                    && d.coherence >= params.min_coherence
                    && d.error <= params.max_delay_error
                    && d.delay.abs() <= params.max_dvv * lag.abs();
                out.used[[r, k]] = ok;
                if ok {
                    x.push(lag);
                    y.push(d.delay);
                    wt.push(d.error.max(floor).powi(-2));
                    coh += d.coherence;
                }
            }
            let fit = line(&x, &y, Some(&wt), params.fit_intercept);
            fit.map(|f| (f, coh / x.len() as f64, x.len()))
                .ok_or(Status::TooFewWindows)
        });
        match fitted {
            Ok((f, coh, used)) => {
                out.dvv.push(-f.slope);
                out.dvv_error.push(f.slope_error);
                out.intercept.push(f.intercept);
                out.coherence.push(coh);
                out.n_windows.push(used as i64);
                out.status.push(Status::Measured as i64);
            }
            Err(status) => {
                out.used.row_mut(r).fill(false);
                out.dvv.push(f64::NAN);
                out.dvv_error.push(f64::NAN);
                out.intercept.push(f64::NAN);
                out.coherence.push(f64::NAN);
                out.n_windows.push(0);
                out.status.push(status as i64);
            }
        }
    }
    Ok(out)
}

/// The shared part of [`mwcs`].
fn setup(
    input: &Input<'_>,
    g: &Geometry,
    len: usize,
    step: usize,
    (fmin, fmax): (f64, f64),
    half: usize,
) -> Result<Setup> {
    let fs = g.sampling_rate;
    let padded = 1usize << ((len as f64).log2().ceil() as u32 + 2);
    let nf = padded / 2 + 1;
    let freq = |k: usize| k as f64 * fs / padded as f64;
    let in_band: Vec<usize> = (0..nf)
        .filter(|&k| freq(k) >= fmin && freq(k) <= fmax)
        .collect();
    let (Some(&lo), Some(&hi)) = (in_band.first(), in_band.last()) else {
        return Err(DvvError::invalid(
            "no frequency of the padded windows in [frequency_min, frequency_max]",
        ));
    };
    if in_band.len() < 2 {
        return Err(DvvError::invalid(format!(
            "[frequency_min, frequency_max] holds {} frequency of the padded windows; widen it or \
             lengthen window_length",
            in_band.len()
        )));
    }
    let last = (hi + half).min(nf - 1);
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(padded);
    let starts = windows(g, len, step);
    check_spectra(starts.len(), last + 1)?;
    let mut setup = Setup {
        fft,
        taper: Taper::new(len, TAPER),
        len,
        starts,
        reference: Vec::new(),
        band: (lo, hi),
        last,
        half,
        omega: in_band
            .iter()
            .map(|&k| 2.0 * std::f64::consts::PI * freq(k))
            .collect(),
    };
    let mut w = setup.work();
    let mut buf = Vec::new();
    let reference = row_slice(input.reference, &mut buf);
    setup.reference = setup
        .starts
        .iter()
        .map(|&s| {
            setup.spectrum(reference, s, &mut w);
            w.spectrum[..=last].to_vec()
        })
        .collect();
    Ok(setup)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testdata::pair;
    use approx::assert_relative_eq;
    use ndarray::{Array1, Array2};
    use proptest::prelude::*;

    fn params(window: (f64, f64), side: Side) -> Params {
        Params {
            lag_window: Some(window),
            side,
            window_length: Some(8.0),
            window_step: Some(2.0),
            frequency_min: Some(0.6),
            frequency_max: Some(2.6),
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
        let out = mwcs(&inp, &params((5.0, 75.0), Side::Causal)).unwrap();
        assert_eq!(out.window_lag.len(), 32);
        assert_relative_eq!(out.window_lag[0], 5.0 + 159.0 / 40.0, epsilon = 1e-12);
        for (k, &d) in truth.iter().enumerate() {
            assert_eq!(out.status[k], 0);
            assert_relative_eq!(out.dvv[k], d, epsilon = 2e-4);
            assert!(out.coherence[k] > 0.9);
            assert!(out.dvv_error[k] < 2e-4);
            assert!(out.n_windows[k] > 20);
        }
        // Identical traces: no delay, no error.
        assert!(out.delay.row(1).iter().all(|d| d.abs() < 1e-12));
        assert!(out.dvv[1].abs() < 1e-12);
    }

    #[test]
    fn noise_below_the_band_does_not_add_cycles() {
        // A 4-6 Hz coda and the same with weak white noise: below the band
        // the cross spectrum is noise, and unwrapping from 0 Hz moved the
        // in-band phase by whole cycles.
        let n = 801;
        let signal = |t: f64| {
            (0..20)
                .map(|k| {
                    let f = 4.0 + 0.1 * k as f64;
                    (2.0 * std::f64::consts::PI * f * t + 2.4 * k as f64).sin()
                })
                .sum::<f64>()
                * (-t / 30.0).exp()
        };
        let r = Array1::from_shape_fn(n, |i| signal(i as f64 / 20.0));
        let noise = |i: usize| ((i as f64 * 12.9898).sin() * 43_758.545_3).fract() - 0.5;
        let c = Array2::from_shape_fn((1, n), |(_, i)| r[i] + 0.02 * noise(i));
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 20.0,
            start_lag: 0.0,
        };
        let mut p = params((10.0, 30.0), Side::Causal);
        p.window_length = Some(10.0);
        p.window_step = None;
        p.frequency_min = Some(4.0);
        p.frequency_max = Some(6.0);
        let out = mwcs(&inp, &p).unwrap();
        assert_eq!(out.status[0], 0);
        assert!(
            out.delay.row(0).iter().all(|d| d.abs() < 1e-3),
            "{:?}",
            out.delay
        );
        assert!(out.dvv[0].abs() < 1e-4, "{}", out.dvv[0]);
    }

    #[test]
    fn both_sides_and_through_origin() {
        let (r, c) = pair(&[0.003], 20.0, -80.0, 3201);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 20.0,
            start_lag: -80.0,
        };
        for side in [Side::Causal, Side::Acausal, Side::Both] {
            let mut p = params((5.0, 75.0), side);
            let out = mwcs(&inp, &p).unwrap();
            assert_relative_eq!(out.dvv[0], 0.003, epsilon = 2e-4);
            p.fit_intercept = false;
            let out = mwcs(&inp, &p).unwrap();
            assert_relative_eq!(out.dvv[0], 0.003, epsilon = 2e-4);
            assert_eq!(out.intercept[0], 0.0);
        }
    }

    #[test]
    fn statuses_and_selection() {
        let (r, mut c) = pair(&[0.0, 0.0, 0.002], 20.0, 0.0, 1601);
        c[[0, 3]] = f64::INFINITY;
        c.row_mut(1).fill(0.0);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 20.0,
            start_lag: 0.0,
        };
        let out = mwcs(&inp, &params((5.0, 75.0), Side::Causal)).unwrap();
        assert_eq!(&out.status[..2], &[1, 2]);
        assert_eq!(out.status[2], 0);
        // Nothing passes an impossible coherence.
        let mut p = params((5.0, 75.0), Side::Causal);
        p.min_coherence = 1.0;
        let out = mwcs(&inp, &p).unwrap();
        assert_eq!(out.status[2], 3);
        assert!(out.used.row(2).iter().all(|u| !u));
        assert!(out.delay.row(2).iter().all(|d| d.is_finite()));
        // A tight max_dvv drops the windows with larger delays.
        p.min_coherence = 0.0;
        p.max_dvv = 0.001;
        let out = mwcs(&inp, &p).unwrap();
        assert_eq!(out.status[2], 3);
        assert!(out.used.row(2).iter().all(|u| !u));
        // One window that passes is too few for a line with an intercept:
        // it is not reported as used.
        let p = params((5.0, 13.5), Side::Causal);
        let out = mwcs(&inp, &p).unwrap();
        assert_eq!(out.window_lag.len(), 1);
        assert_eq!((out.status[2], out.n_windows[2]), (3, 0));
        assert!(!out.used[[2, 0]]);
    }

    #[test]
    fn rejects_bad_parameters() {
        let p = params((5.0, 75.0), Side::Causal);
        assert!(p.validate().is_ok());
        for (length, step) in [(-1.0, None), (8.0, Some(f64::NAN)), (8.0, Some(0.0))] {
            let bad = Params {
                window_length: Some(length),
                window_step: step,
                ..p.clone()
            };
            assert!(bad.validate().is_err());
        }
        for bad in [
            Params {
                window_length: None,
                ..p.clone()
            },
            Params {
                min_coherence: 1.5,
                ..p.clone()
            },
            Params {
                max_delay_error: 0.0,
                ..p.clone()
            },
            Params {
                max_dvv: f64::NAN,
                ..p.clone()
            },
        ] {
            assert!(bad.validate().is_err());
        }
        let (r, c) = pair(&[0.0], 20.0, 0.0, 1601);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 20.0,
            start_lag: 0.0,
        };
        let run = |p: Params| mwcs(&inp, &p);
        assert!(
            run(Params {
                frequency_max: Some(11.0),
                ..p.clone()
            })
            .is_err()
        );
        assert!(
            run(Params {
                window_length: Some(100.0),
                ..p.clone()
            })
            .is_err()
        );
        assert!(
            run(Params {
                window_length: Some(0.1),
                ..p.clone()
            })
            .is_err()
        );
        assert!(
            run(Params {
                frequency_min: Some(0.6),
                frequency_max: Some(0.61),
                ..p.clone()
            })
            .is_err()
        );
        assert!(
            run(Params {
                frequency_min: Some(0.601),
                frequency_max: Some(0.62),
                ..p.clone()
            })
            .is_err()
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(16))]
        #[test]
        fn recovers_any_small_dvv(dvv in -0.004f64..0.004) {
            let (r, c) = pair(&[dvv], 20.0, 0.0, 1601);
            let inp = Input {
                reference: r.view(),
                current: c.view(),
                sampling_rate: 20.0,
                start_lag: 0.0,
            };
            let out = mwcs(&inp, &params((5.0, 75.0), Side::Causal)).unwrap();
            prop_assert_eq!(out.status[0], 0);
            prop_assert!((out.dvv[0] - dvv).abs() < 3e-4, "{} vs {}", out.dvv[0], dvv);
        }
    }
}
