//! The windowed cross-correlation (WCC) method (Snieder et al., 2002;
//! SeisDvv.jl's ``wcc``).
//!
//! The lag window is cut into windows of `window_length`, `window_step`
//! apart. Each window of the reference and of the current trace is
//! detrended and Hann tapered; the delay of the current window is the lag
//! of the largest positive value of their full cross-correlation,
//! refined between samples by a cosine through the peak and its two
//! neighbours (`aseis_xcorr::correlate::interpolate`; SeisDvv.jl keeps
//! whole samples). The peak, divided by the windows' tapered energies, is
//! the window's correlation coefficient. dv/v is minus the slope of the
//! delays against the windows' central lags (least squares).

use std::sync::Arc;

use aseis_xcorr::correlate::{fft_len, interpolate};
use ndarray::Array2;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::error::Result;
use crate::fit::{Taper, detrend, line};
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
            fit_intercept: true,
        }
    }
}

impl Params {
    /// Checks the parameters on their own.
    pub fn validate(&self) -> Result<()> {
        lag_window(self.lag_window)?;
        window_seconds(self.window_length, self.window_step)?;
        Ok(())
    }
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
        };
        let mut w = s.work();
        s.reference = s
            .starts
            .iter()
            .map(|&start| {
                let energy = s.spectrum(reference, start, &mut w);
                (w.spectrum.iter().map(|c| c.conj()).collect(), energy)
            })
            .collect();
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

    /// The delay (s) and coefficient of the current window `k` of `x`.
    fn delay(&self, x: &[f64], k: usize, fs: f64, w: &mut Work) -> (f64, f64) {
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
        let (mut best, mut value) = (-n + 1, f64::NEG_INFINITY);
        for t in (-n + 1)..n {
            if at(t) > value {
                (best, value) = (t, at(t));
            }
        }
        if value <= 0.0 {
            return (f64::NAN, f64::NAN);
        }
        let (offset, peak) = if best > -n + 1 && best < n - 1 {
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
    let rows = per_row(
        input.current.nrows(),
        || setup.work(),
        |w, r| {
            let mut row = std::mem::take(&mut w.row);
            let x = row_slice(input.current.row(r), &mut row);
            let delays = check_row(x, &g).map(|()| {
                (0..nw)
                    .map(|k| setup.delay(x, k, fs, w))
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
        window_lag,
    };
    for (r, row) in rows.into_iter().enumerate() {
        let fitted = row.and_then(|delays| {
            let (mut x, mut y, mut cc) = (vec![], vec![], 0.0);
            for (k, &(d, c)) in delays.iter().enumerate() {
                out.delay[[r, k]] = d;
                out.window_cc[[r, k]] = c;
                if d.is_finite() {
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
        let mut p = params((5.0, 55.0), Side::Causal);
        p.fit_intercept = false;
        let out = wcc(&inp, &p).unwrap();
        for d in &out.delay {
            assert_relative_eq!(*d, 0.3, epsilon = 1e-3);
        }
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
            let out = wcc(&inp, &params((5.0, 55.0), Side::Causal)).unwrap();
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
        for side in [Side::Acausal, Side::Both] {
            let out = wcc(&inp, &params((5.0, 75.0), side)).unwrap();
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
