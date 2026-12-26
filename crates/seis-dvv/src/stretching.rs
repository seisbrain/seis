//! The stretching method: the dv/v whose stretch of the current waveform's
//! lag axis best correlates it with the reference in the lag window.
//!
//! A homogeneous velocity change `dv/v = e` scales every lag:
//! `current(t) = reference(t (1 + e))`. The current trace is read at
//! `t / (1 + e)` for the window's lags `t` (constant beyond its ends), and
//! Pearson's coefficient with the reference is computed there. It is read
//! by straight lines between samples `FINER` times finer, which one
//! Fourier transform of each trace gives: straight lines between its own
//! samples smooth it at every stretch but 0, which makes 0 a special point
//! and small changes wrong. A grid of `n_stretch` values over `[-max_dvv, max_dvv]` brackets
//! the best `e`, which a golden-section search on the coefficient itself
//! then refines between the grid's neighbours (SeisDvv.jl refines a
//! cubic spline of the grid instead). By default the grid is fine enough
//! to sample the coefficient's central peak ([`grid_points`]). The error
//! is that of Weaver et al. (2011, eq. 20), with the lags weighted by the
//! energy of the reference ([`weaver_error`]).

use std::sync::Arc;

use ndarray::ArrayView1;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::error::{DvvError, Result};
use crate::input::{
    Geometry, Input, Side, Status, band, check_row, lag_window, per_row, row_slice,
};
use crate::wcc::fft_len;

/// Parameters of [`stretching`].
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    /// `(lag_min, lag_max)`, s, required.
    pub lag_window: Option<(f64, f64)>,
    /// The side(s) of zero lag measured.
    pub side: Side,
    /// The largest `|dv/v|` searched.
    pub max_dvv: f64,
    /// Points of the grid over `[-max_dvv, max_dvv]`; `None` for
    /// [`grid_points`].
    pub n_stretch: Option<usize>,
    /// Low corner of the band the traces were filtered to (Hz), required
    /// (for the error).
    pub frequency_min: Option<f64>,
    /// High corner of the band (Hz), required.
    pub frequency_max: Option<f64>,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            lag_window: None,
            side: Side::Both,
            max_dvv: 0.1,
            n_stretch: None,
            frequency_min: None,
            frequency_max: None,
        }
    }
}

impl Params {
    /// Checks the parameters on their own.
    pub fn validate(&self) -> Result<()> {
        lag_window(self.lag_window)?;
        band(self.frequency_min, self.frequency_max)?;
        if !(self.max_dvv.is_finite() && self.max_dvv > 0.0 && self.max_dvv < 1.0) {
            return Err(DvvError::invalid(format!(
                "max_dvv: must be in (0, 1), got {}",
                self.max_dvv
            )));
        }
        if let Some(n) = self.n_stretch
            && !(3..=MAX_STRETCH).contains(&n)
        {
            return Err(DvvError::invalid(format!(
                "n_stretch: must be in 3..={MAX_STRETCH}, got {n}"
            )));
        }
        Ok(())
    }
}

/// The results of [`stretching`], one value per current trace; NaN where
/// `status` is not 0.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Output {
    /// dv/v (a fraction).
    pub dvv: Vec<f64>,
    /// Its error ([`weaver_error`]).
    pub dvv_error: Vec<f64>,
    /// The correlation coefficient at the best stretch.
    pub cc: Vec<f64>,
    /// [`Status`] code.
    pub status: Vec<i64>,
}

/// Most points of the stretching grid.
pub const MAX_STRETCH: usize = 1 << 20;

/// The default number of grid points: an odd number (so that the grid
/// holds 0) whose step is at most `1 / (4 frequency_max t_max)`, a quarter of
/// the shortest period at the largest lag `t_max` (s). The coefficient's
/// central peak is about `1 / (2 frequency_max t_max)` wide on each side, so a
/// coarser grid can miss it and lock onto a side lobe.
#[must_use]
pub fn grid_points(max_dvv: f64, frequency_max: f64, t_max: f64) -> usize {
    let half = (4.0 * max_dvv * frequency_max * t_max).ceil().max(1.0);
    if half >= MAX_STRETCH as f64 {
        MAX_STRETCH + 1
    } else {
        2 * half as usize + 1
    }
}

/// Golden-section steps of the refinement: they shrink the bracket of two
/// grid steps by `0.618^STEPS` (1e-11 of it).
const STEPS: usize = 53;

/// The finer samples that a stretched trace is read from, for each of its own.
const FINER: usize = 32;

/// Puts the part of a trace that the stretches read on finer samples, with
/// as much again on each side where the trace has it, which fades out: a trace
/// cut at a strong arrival rings near the cut.
struct Finer {
    /// The part's first sample and its number of samples.
    first: usize,
    len: usize,
    /// How many of its samples are more than the stretches read, before and
    /// after.
    more: (usize, usize),
    /// The finer samples per second (Hz).
    rate: f64,
    /// Zero lag is so many finer samples before the first (negative: after).
    start: f64,
    forward: Arc<dyn RealToComplex<f64>>,
    inverse: Arc<dyn ComplexToReal<f64>>,
}

/// Buffers of one thread.
struct Work {
    row: Vec<f64>,
    input: Vec<f64>,
    spectrum: Vec<Complex<f64>>,
    fine: Vec<f64>,
    scratch: Vec<Complex<f64>>,
    inverse_scratch: Vec<Complex<f64>>,
}

impl Finer {
    /// For stretches up to `max_dvv` of the window of `g`, of traces of `n`
    /// samples.
    fn new(g: &Geometry, lags: &[f64], max_dvv: f64, n: usize) -> Self {
        let at = |lag: f64| (lag - g.start_lag) * g.sampling_rate;
        let (low, high) = (1.0 + max_dvv, 1.0 - max_dvv);
        let (a, b) = (lags[0], lags[lags.len() - 1]);
        let first = at((a / low).min(a / high)).floor().max(0.0) as usize;
        let last = at((b / low).max(b / high)).ceil().min((n - 1) as f64) as usize;
        let more = last - first + 1;
        let more = (first.min(more), (n - 1 - last).min(more));
        let (first, last) = (first - more.0, last + more.1);
        let len = last - first + 1;
        let size = fft_len(len);
        let mut planner = RealFftPlanner::<f64>::new();
        Self {
            first,
            len,
            more,
            rate: g.sampling_rate * FINER as f64,
            start: (g.start_lag * g.sampling_rate + first as f64) * FINER as f64,
            forward: planner.plan_fft_forward(size),
            inverse: planner.plan_fft_inverse(size * FINER),
        }
    }

    fn work(&self) -> Work {
        Work {
            row: Vec::new(),
            input: self.forward.make_input_vec(),
            spectrum: self.inverse.make_input_vec(),
            fine: self.inverse.make_output_vec(),
            scratch: self.forward.make_scratch_vec(),
            inverse_scratch: self.inverse.make_scratch_vec(),
        }
    }

    /// The finer samples of `current`, less its first one (a constant
    /// doesn't count in the coefficient). The transform takes what it is
    /// given for periodic, and a step from the last sample to the first
    /// would ring, so the line through the two is left out of it. What is
    /// left fades to nothing over the samples that no stretch reads.
    fn read<'a>(&self, current: &[f64], w: &'a mut Work) -> &'a [f64] {
        let x = &current[self.first..self.first + self.len];
        let slope = (x[self.len - 1] - x[0]) / (self.len - 1) as f64;
        w.input.fill(0.0);
        for (i, (y, v)) in w.input.iter_mut().zip(x).enumerate() {
            let (before, after) = (i, self.len - 1 - i);
            let fade = |k: usize, of: usize| {
                if k < of {
                    (std::f64::consts::FRAC_PI_2 * k as f64 / of as f64)
                        .sin()
                        .powi(2)
                } else {
                    1.0
                }
            };
            *y = (v - x[0] - slope * i as f64)
                * fade(before, self.more.0)
                * fade(after, self.more.1);
        }
        let size = w.input.len();
        let (known, above) = w.spectrum.split_at_mut(size / 2 + 1);
        let done = self
            .forward
            .process_with_scratch(&mut w.input, known, &mut w.scratch);
        debug_assert!(done.is_ok(), "buffers made by the plan");
        if size.is_multiple_of(2) {
            // The Nyquist bin stands for two of the finer samples' spectrum.
            known[size / 2] *= 0.5;
        }
        above.fill(Complex::default());
        let done =
            self.inverse
                .process_with_scratch(&mut w.spectrum, &mut w.fine, &mut w.inverse_scratch);
        debug_assert!(done.is_ok(), "buffers made by the plan");
        // realfft's inverse is unnormalized.
        let fine = &mut w.fine[..(self.len - 1) * FINER + 1];
        for (k, v) in fine.iter_mut().enumerate() {
            *v = *v / size as f64 + slope * (k as f64 / FINER as f64);
        }
        fine
    }
}

/// The window's reference samples, demeaned, and their lags.
struct Window {
    lags: Vec<f64>,
    reference: Vec<f64>,
    energy: f64,
}

impl Window {
    fn new(reference: ArrayView1<'_, f64>, g: &Geometry) -> Self {
        let lags: Vec<f64> = g.samples().map(|i| g.lag(i)).collect();
        let values: Vec<f64> = g.samples().map(|i| reference[i]).collect();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let reference: Vec<f64> = values.iter().map(|v| v - mean).collect();
        let energy = reference.iter().map(|v| v * v).sum();
        Self {
            lags,
            reference,
            energy,
        }
    }

    /// Pearson's coefficient of the reference and the trace of finer samples
    /// `fine` read at `lag / (1 + e)` ([`Window::lags`]). Rounding can put a
    /// perfect match a few ulp outside [-1, 1]; the value is clamped.
    fn cc(&self, fine: &[f64], finer: &Finer, e: f64) -> f64 {
        let last = fine.len() - 1;
        let scale = finer.rate / (1.0 + e);
        let (mut s, mut ss, mut sr) = (0.0, 0.0, 0.0);
        for (&t, &r) in self.lags.iter().zip(&self.reference) {
            let p = t * scale - finer.start;
            let v = if p <= 0.0 {
                fine[0]
            } else if p >= last as f64 {
                fine[last]
            } else {
                let j = p as usize;
                let f = p - j as f64;
                fine[j] + f * (fine[j + 1] - fine[j])
            };
            s += v;
            ss += v * v;
            sr += v * r;
        }
        let var = ss - s * s / self.lags.len() as f64;
        let norm = (self.energy * var).sqrt();
        if norm > 0.0 {
            (sr / norm).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    }

    /// The integral of `t^2` over the window's lags (s^3), each lag weighted
    /// by the reference's energy there: the length of the window times the
    /// weighted mean of `t^2`.
    fn squared_lags(&self, sampling_rate: f64) -> f64 {
        let mean: f64 = self
            .lags
            .iter()
            .zip(&self.reference)
            .map(|(t, r)| r * r / self.energy * t * t)
            .sum();
        self.lags.len() as f64 / sampling_rate * mean
    }
}

/// The measurement of one current trace: `(dvv, cc)` or a status.
fn measure_row(
    w: &Window,
    finer: &Finer,
    current: &[f64],
    g: &Geometry,
    grid: &[f64],
    work: &mut Work,
) -> std::result::Result<(f64, f64), Status> {
    check_row(current, g)?;
    let fine = finer.read(current, work);
    let cc = |e: f64| w.cc(fine, finer, e);
    let (mut k, mut best) = (0, f64::NEG_INFINITY);
    for (i, &e) in grid.iter().enumerate() {
        let c = cc(e);
        if c > best {
            (k, best) = (i, c);
        }
    }
    if best <= 0.0 {
        return Err(Status::NoCorrelation);
    }
    if k == 0 || k == grid.len() - 1 {
        return Err(Status::AtSearchLimit);
    }
    // Golden-section search for the maximum between the neighbours.
    let r = (5f64.sqrt() - 1.0) / 2.0;
    let (mut a, mut b) = (grid[k - 1], grid[k + 1]);
    let mut c = b - r * (b - a);
    let mut d = a + r * (b - a);
    let (mut fc, mut fd) = (cc(c), cc(d));
    for _ in 0..STEPS {
        if fc >= fd {
            b = d;
            (d, fd) = (c, fc);
            c = b - r * (b - a);
            fc = cc(c);
        } else {
            a = c;
            (c, fc) = (d, fd);
            d = a + r * (b - a);
            fd = cc(d);
        }
    }
    let (e, value) = if fc >= fd { (c, fc) } else { (d, fd) };
    Ok(if value >= best {
        (e, value)
    } else {
        (grid[k], best)
    })
}

/// The error of a stretching dv/v (Weaver et al., 2011, eq. 20): the rms
/// of `e` for a coefficient `cc` in the band `frequency_min..frequency_max` (Hz), where
/// `squared_lags` (s^3) is the integral of `t^2` over the lag window. As
/// printed that is `(t2^3 - t1^3) / 3`, for a coda equally strong at all
/// lags; [`stretching`] weights the lags by the reference's energy.
#[must_use]
pub fn weaver_error(cc: f64, squared_lags: f64, frequency_min: f64, frequency_max: f64) -> f64 {
    let x = cc.min(1.0);
    let t = 1.0 / (frequency_max - frequency_min);
    let pi = std::f64::consts::PI;
    let wc = pi * (frequency_min + frequency_max);
    // In this order the factors stay in range for bands far from 1 Hz.
    (1.0 - x * x).sqrt() / (2.0 * x) * t.sqrt() / wc
        * (2.0 * (pi / 2.0).sqrt() / squared_lags).sqrt()
}

/// dv/v of each current trace against the reference by stretching.
///
/// # Errors
///
/// [`DvvError::Invalid`] for invalid parameters or inputs (see
/// [`Params::validate`] and [`Input`]).
pub fn stretching(input: &Input<'_>, params: &Params) -> Result<Output> {
    params.validate()?;
    let (window, side) = (lag_window(params.lag_window)?, params.side);
    let (fmin, fmax) = band(params.frequency_min, params.frequency_max)?;
    let g = input.geometry(window, side)?;
    if fmax > g.sampling_rate / 2.0 {
        return Err(DvvError::invalid(format!(
            "frequency_max ({fmax} Hz) must not exceed the Nyquist frequency ({} Hz)",
            g.sampling_rate / 2.0
        )));
    }
    let w = Window::new(input.reference, &g);
    let squared_lags = w.squared_lags(g.sampling_rate);
    let (_, t_max) = g.lag_extent();
    let n = match params.n_stretch {
        Some(n) => n,
        None => grid_points(params.max_dvv, fmax, t_max),
    };
    if n > MAX_STRETCH {
        return Err(DvvError::invalid(format!(
            "the stretching grid needs more than {MAX_STRETCH} points for max_dvv {} over lags \
             up to {t_max} s at {fmax} Hz; lower max_dvv or give n_stretch",
            params.max_dvv
        )));
    }
    let grid: Vec<f64> = (0..n)
        .map(|k| params.max_dvv * (2.0 * k as f64 / (n - 1) as f64 - 1.0))
        .collect();
    let finer = Finer::new(&g, &w.lags, params.max_dvv, input.current.ncols());
    let rows = per_row(
        input.current.nrows(),
        || finer.work(),
        |work, r| {
            let mut row = std::mem::take(&mut work.row);
            let x = row_slice(input.current.row(r), &mut row);
            let measured = measure_row(&w, &finer, x, &g, &grid, work);
            work.row = row;
            measured
        },
    );
    let mut out = Output::default();
    for row in rows {
        let (dvv, cc, status) = match row {
            Ok((e, c)) => (e, c, Status::Measured),
            Err(s) => (f64::NAN, f64::NAN, s),
        };
        out.dvv.push(dvv);
        out.cc.push(cc);
        out.dvv_error.push(if status == Status::Measured {
            weaver_error(cc, squared_lags, fmin, fmax)
        } else {
            f64::NAN
        });
        out.status.push(status as i64);
    }
    Ok(out)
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
            frequency_min: Some(0.5),
            frequency_max: Some(3.0),
            ..Params::default()
        }
    }

    #[test]
    fn recovers_known_dvv() {
        let truth = [-0.02, 0.0, 0.005, 0.031];
        let (r, c) = pair(&truth, 50.0, 0.0, 3001);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 50.0,
            start_lag: 0.0,
        };
        let out = stretching(&inp, &params((5.0, 50.0), Side::Causal)).unwrap();
        for (k, &d) in truth.iter().enumerate() {
            assert_eq!(out.status[k], 0);
            assert_relative_eq!(out.dvv[k], d, epsilon = 2e-5);
            assert!(out.cc[k] > 0.999);
            assert!(out.dvv_error[k] >= 0.0 && out.dvv_error[k] < 1e-3);
        }
    }

    #[test]
    fn coefficient_of_a_perfect_match_is_at_most_one() {
        // Found by fuzz/dvv: two samples of identical traces gave 1 + 6e-12.
        let r = ndarray::array![
            0.42073549240394825,
            0.9577273006328305,
            -0.26807558533257475
        ];
        let c = r.clone().insert_axis(ndarray::Axis(0));
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 10.0,
            start_lag: 0.0,
        };
        let mut p = params((0.0, 0.15), Side::Causal);
        p.max_dvv = 0.99;
        p.n_stretch = Some(135);
        let out = stretching(&inp, &p).unwrap();
        for k in 0..out.cc.len() {
            assert!(out.status[k] != 0 || out.cc[k] <= 1.0, "{}", out.cc[k]);
        }
        let w = (0..200)
            .map(|i| (1.7 * i as f64).sin() * 1e3 + 1e9)
            .collect::<Vec<_>>();
        let r = ndarray::Array1::from(w);
        let c = r.clone().insert_axis(ndarray::Axis(0));
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 10.0,
            start_lag: 0.0,
        };
        let out = stretching(&inp, &params((1.0, 15.0), Side::Causal)).unwrap();
        assert!(out.cc[0] <= 1.0);
    }

    #[test]
    fn both_sides_of_a_correlation_function() {
        let (r, c) = pair(&[0.012], 20.0, -60.0, 2401);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 20.0,
            start_lag: -60.0,
        };
        for side in [Side::Causal, Side::Acausal, Side::Both] {
            let out = stretching(&inp, &params((10.0, 50.0), side)).unwrap();
            assert_relative_eq!(out.dvv[0], 0.012, epsilon = 2e-5);
        }
    }

    #[test]
    fn statuses() {
        let (r, mut c) = pair(&[0.0, 0.0, 0.0], 50.0, 0.0, 2001);
        c[[0, 7]] = f64::NAN;
        c.row_mut(1).fill(3.0);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 50.0,
            start_lag: 0.0,
        };
        let out = stretching(&inp, &params((5.0, 35.0), Side::Causal)).unwrap();
        assert_eq!(out.status, vec![1, 2, 0]);
        assert!(out.dvv[0].is_nan() && out.cc[1].is_nan() && out.dvv_error[1].is_nan());
        // A pulse moved by dv/v = 0.2: the best stretch searched is the
        // largest.
        let pulse = |t: f64| (-(t - 10.0).powi(2)).exp();
        let r = Array1::from_shape_fn(300, |i| pulse(i as f64 / 10.0));
        let c = Array2::from_shape_fn((1, 300), |(_, i)| pulse(i as f64 / 10.0 * 1.2));
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 10.0,
            start_lag: 0.0,
        };
        let out = stretching(&inp, &params((2.0, 20.0), Side::Causal)).unwrap();
        assert_eq!(out.status, vec![4]);
        // A falling ramp against a rising one: negative at every stretch.
        let r = Array1::from_shape_fn(200, |i| i as f64);
        let c = Array2::from_shape_fn((1, 200), |(_, i)| -(i as f64));
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 10.0,
            start_lag: 0.0,
        };
        let out = stretching(&inp, &params((2.0, 15.0), Side::Causal)).unwrap();
        assert_eq!(out.status, vec![5]);
    }

    #[test]
    fn rejects_bad_parameters() {
        let p = params((5.0, 35.0), Side::Causal);
        assert!(p.validate().is_ok());
        for bad in [
            Params {
                max_dvv: 1.0,
                ..p.clone()
            },
            Params {
                n_stretch: Some(2),
                ..p.clone()
            },
            Params {
                n_stretch: Some(MAX_STRETCH + 1),
                ..p.clone()
            },
            Params {
                frequency_min: None,
                ..p.clone()
            },
            Params {
                lag_window: None,
                ..p.clone()
            },
        ] {
            assert!(bad.validate().is_err());
        }
    }

    #[test]
    fn weaver_error_formula() {
        // Weaver et al. (2011) eq. 20 by hand.
        let (x, t1, t2, f1, f2) = (0.9f64, 10.0f64, 40.0f64, 0.5, 2.0);
        let t = 1.0 / (f2 - f1);
        let wc = std::f64::consts::PI * (f1 + f2);
        let want = (1.0 - x * x).sqrt() / (2.0 * x)
            * (6.0 * (std::f64::consts::FRAC_PI_2).sqrt() * t
                / (wc * wc * (t2.powi(3) - t1.powi(3))))
            .sqrt();
        let cubes = (t2.powi(3) - t1.powi(3)) / 3.0;
        assert_relative_eq!(weaver_error(x, cubes, f1, f2), want, max_relative = 1e-14);
        assert_eq!(weaver_error(1.2, cubes, f1, f2), 0.0);
    }

    #[test]
    fn lags_are_weighted_by_the_energy_of_the_reference() {
        let (fs, n) = (100.0, 12_001);
        let squared = |amplitude: fn(f64) -> f64, side| {
            let r = Array1::from_shape_fn(n, |i| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                sign * amplitude(i as f64 / fs - 60.0)
            });
            let c = r.clone().insert_axis(ndarray::Axis(0));
            let inp = Input {
                reference: r.view(),
                current: c.view(),
                sampling_rate: fs,
                start_lag: -60.0,
            };
            let g = inp.geometry((10.0, 40.0), side).unwrap();
            Window::new(r.view(), &g).squared_lags(fs)
        };
        // Equally strong at all lags: (t2^3 - t1^3) / 3 of each side, as
        // Weaver et al. have it.
        let flat = 21_000.0;
        assert_relative_eq!(squared(|_| 1.0, Side::Causal), flat, max_relative = 1e-3);
        assert_relative_eq!(
            squared(|_| 1.0, Side::Both),
            2.0 * flat,
            max_relative = 1e-3
        );
        // Energy falling as t^-2: 30 s times the mean, 30 / (1/10 - 1/40).
        assert_relative_eq!(
            squared(|t| 1.0 / t.abs().max(1.0), Side::Causal),
            30.0 * 400.0,
            max_relative = 1e-3
        );
        // A silent side adds its length, and no lags of its own.
        assert_relative_eq!(
            squared(|t| if t > 0.0 { 1.0 } else { 1e-6 }, Side::Both),
            2.0 * flat,
            max_relative = 1e-3
        );
    }

    #[test]
    fn small_changes_near_the_nyquist_frequency() {
        // 3 Hz at 8 samples a second. Straight lines between the samples
        // themselves give a quarter too much.
        let truth = [5e-5, 1e-4, 2e-4, -1e-4];
        let (r, c) = pair(&truth, 8.0, 0.0, 641);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 8.0,
            start_lag: 0.0,
        };
        let out = stretching(&inp, &params((10.0, 60.0), Side::Causal)).unwrap();
        for (got, want) in out.dvv.iter().zip(truth) {
            assert_relative_eq!(*got, want, max_relative = 0.02);
        }
    }

    #[test]
    fn finer_samples_of_a_trace() {
        // Those that stretches read are the trace's own and, between them,
        // on the wave, though the trace is cut out of it.
        let fs = 10.0;
        let wave = |t: f64| (2.0 * std::f64::consts::PI * 1.3 * t).sin() + 0.1 * t + 7.0;
        let mut parity = Vec::new();
        for (n, start_lag, side, window, part, more) in [
            (240, 0.0, Side::Causal, (3.0, 15.0), (0, 240), (27, 72)),
            (243, 0.0, Side::Causal, (3.0, 15.0), (0, 243), (27, 75)),
            (801, 0.0, Side::Causal, (20.0, 25.0), (83, 294), (98, 98)),
            (
                801,
                -80.0,
                Side::Acausal,
                (20.0, 25.0),
                (424, 294),
                (98, 98),
            ),
        ] {
            let x = Array1::from_shape_fn(n, |i| wave(i as f64 / fs));
            let inp = Input {
                reference: x.view(),
                current: x.view().insert_axis(ndarray::Axis(0)),
                sampling_rate: fs,
                start_lag,
            };
            let g = inp.geometry(window, side).unwrap();
            let finer = Finer::new(&g, &Window::new(x.view(), &g).lags, 0.1, n);
            assert_eq!((finer.first, finer.len), part);
            assert_eq!(finer.more, more);
            let mut work = finer.work();
            parity.push(work.input.len() % 2);
            let fine = finer.read(x.as_slice().unwrap(), &mut work);
            assert_eq!(fine.len(), (part.1 - 1) * FINER + 1);
            let first = wave(part.0 as f64 / fs);
            let read = more.0 * FINER..=(part.1 - 1 - more.1) * FINER;
            for (k, v) in fine.iter().enumerate().filter(|(k, _)| read.contains(k)) {
                let at = (part.0 as f64 + k as f64 / FINER as f64) / fs;
                let off = (v + first - wave(at)).abs();
                assert!(
                    off < if k % FINER == 0 { 1e-12 } else { 3e-3 },
                    "{k}: {off}"
                );
            }
        }
        assert_eq!(parity[..2], [0, 1]);
    }

    #[test]
    fn a_strong_arrival_outside_the_window() {
        // A hundred times the coda, where the largest stretch begins to read
        // (9.09 s), and at both ends of a record that is cut in it. A trace
        // cut there without fading out rings, and gave 4e-5 and 2e-5.
        let truth = 1e-4;
        for (at, start_lag, side, max_dvv, near) in [
            (9.0, 0.0, Side::Causal, 0.1, 0.01),
            (21.0, -21.0, Side::Both, 0.01, 0.05), // only 7 samples to fade
        ] {
            let wave = |t: f64| {
                let (t, x) = (t.abs(), t.abs() - at);
                (7.0 * t).sin()
                    + (10.0 * t).sin()
                    + (6.3 * t).sin()
                    + 100.0 * (-(x / 0.3).powi(2)).exp() * (12.0 * x).sin()
            };
            let lag = |i: usize| start_lag + i as f64 / 10.0;
            let r = Array1::from_shape_fn(421, |i| wave(lag(i)));
            let c = Array2::from_shape_fn((1, 421), |(_, i)| wave((1.0 + truth) * lag(i)));
            let inp = Input {
                reference: r.view(),
                current: c.view(),
                sampling_rate: 10.0,
                start_lag,
            };
            let mut p = params((10.0, 20.0), side);
            p.max_dvv = max_dvv;
            let out = stretching(&inp, &p).unwrap();
            assert_relative_eq!(out.dvv[0], truth, max_relative = near);
        }
    }

    #[test]
    fn default_grid_resolves_the_central_peak() {
        // Identical long codas: a coarse grid (step 0.002 at lags to 270 s
        // and 2 Hz) missed the central peak and found a side lobe.
        assert_eq!(grid_points(0.1, 2.0, 270.0), 2 * 216 + 1);
        assert_eq!(grid_points(1e-9, 1.0, 1.0), 3);
        assert_eq!(grid_points(0.5, 1e6, 1e6), MAX_STRETCH + 1);
        let (r, c) = pair(&[0.0], 20.0, 0.0, 6001);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 20.0,
            start_lag: 0.0,
        };
        let mut p = params((150.0, 270.0), Side::Causal);
        p.frequency_max = Some(2.0);
        let out = stretching(&inp, &p).unwrap();
        assert_eq!(out.status[0], 0);
        assert!(out.dvv[0].abs() < 1e-9 && out.cc[0] > 1.0 - 1e-12);
        p.n_stretch = Some(100);
        let coarse = stretching(&inp, &p).unwrap();
        assert!(coarse.status[0] != 0 || coarse.dvv[0].abs() > 1e-3);
        // A band above Nyquist.
        p.n_stretch = None;
        p.frequency_max = Some(10.5);
        assert!(stretching(&inp, &p).is_err());
        // A default grid larger than MAX_STRETCH: 600 s at 1 kHz, to 500 Hz.
        let n = 600_001;
        let r = Array1::from_shape_fn(n, |i| (i as f64 * 0.3).sin());
        let c = r.clone().insert_axis(ndarray::Axis(0));
        let long = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 1000.0,
            start_lag: 0.0,
        };
        let mut p = params((1.0, 600.0), Side::Causal);
        p.max_dvv = 0.5;
        p.frequency_max = Some(500.0);
        let err = stretching(&long, &p).unwrap_err().to_string();
        assert!(err.contains("n_stretch"), "{err}");
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]
        #[test]
        fn recovers_any_dvv_in_range(dvv in -0.08f64..0.08) {
            let (r, c) = pair(&[dvv], 40.0, 0.0, 2401);
            let inp = Input {
                reference: r.view(),
                current: c.view(),
                sampling_rate: 40.0,
                start_lag: 0.0,
            };
            let out = stretching(&inp, &params((5.0, 55.0), Side::Causal)).unwrap();
            prop_assert_eq!(out.status[0], 0);
            prop_assert!((out.dvv[0] - dvv).abs() < 5e-5, "{} vs {}", out.dvv[0], dvv);
        }

        #[test]
        fn invariant_to_amplitude_and_offset(scale in 1e-6f64..1e6, offset in -1e3f64..1e3) {
            let (r, c) = pair(&[0.01], 40.0, 0.0, 1601);
            let c2 = c.mapv(|v| v * scale + offset);
            let p = params((5.0, 35.0), Side::Causal);
            let mk = |c: &Array2<f64>| {
                stretching(&Input {
                    reference: r.view(),
                    current: c.view(),
                    sampling_rate: 40.0,
                    start_lag: 0.0,
                }, &p).unwrap()
            };
            let (a, b) = (mk(&c), mk(&c2));
            prop_assert!((a.dvv[0] - b.dvv[0]).abs() < 1e-7);
        }
    }
}
