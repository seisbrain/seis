//! The stretching method: the dv/v whose stretch of the current waveform's
//! lag axis best correlates it with the reference in the lag window.
//!
//! A homogeneous velocity change `dv/v = e` scales every lag:
//! `current(t) = reference(t (1 + e))`. The current trace is resampled at
//! `t / (1 + e)` (linear interpolation, constant beyond its ends) on the
//! window's lags, and Pearson's coefficient with the reference is computed
//! there. A grid of `n_stretch` values over `[-max_dvv, max_dvv]` brackets
//! the best `e`, which a golden-section search on the coefficient itself
//! then refines between the grid's neighbours (SeisDvv.jl refines a
//! cubic spline of the grid instead). By default the grid is fine enough
//! to sample the coefficient's central peak ([`grid_points`]). The error
//! is that of Weaver et al. (2011, eq. 20).

use ndarray::ArrayView1;

use crate::error::{DvvError, Result};
use crate::input::{
    Geometry, Input, Side, Status, band, check_row, lag_window, per_row, row_slice,
};

/// Parameters of [`stretching`].
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    /// `(min_lag, max_lag)`, s, required.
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
    pub freqmin: Option<f64>,
    /// High corner of the band (Hz), required.
    pub freqmax: Option<f64>,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            lag_window: None,
            side: Side::Causal,
            max_dvv: 0.1,
            n_stretch: None,
            freqmin: None,
            freqmax: None,
        }
    }
}

impl Params {
    /// Checks the parameters on their own.
    pub fn validate(&self) -> Result<()> {
        lag_window(self.lag_window)?;
        band(self.freqmin, self.freqmax)?;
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
    /// Its error (Weaver et al., 2011).
    pub dvv_error: Vec<f64>,
    /// The correlation coefficient at the best stretch.
    pub cc: Vec<f64>,
    /// [`Status`] code.
    pub status: Vec<i64>,
}

/// Most points of the stretching grid.
pub const MAX_STRETCH: usize = 1 << 20;

/// The default number of grid points: an odd number (so that the grid
/// holds 0) whose step is at most `1 / (4 freqmax t_max)`, a quarter of
/// the shortest period at the largest lag `t_max` (s). The coefficient's
/// central peak is about `1 / (2 freqmax t_max)` wide on each side, so a
/// coarser grid can miss it and lock onto a side lobe.
#[must_use]
pub fn grid_points(max_dvv: f64, freqmax: f64, t_max: f64) -> usize {
    let half = (4.0 * max_dvv * freqmax * t_max).ceil().max(1.0);
    if half >= MAX_STRETCH as f64 {
        MAX_STRETCH + 1
    } else {
        2 * half as usize + 1
    }
}

/// Golden-section steps of the refinement: they shrink the bracket of two
/// grid steps by `0.618^STEPS` (1e-11 of it).
const STEPS: usize = 53;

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

    /// Pearson's coefficient of the reference and `current` resampled at
    /// `lag / (1 + e)` ([`Window::lags`]); `offset` (the current trace's
    /// mean) is removed before summing, for precision. Rounding can put a
    /// perfect match a few ulp outside [-1, 1]; the value is clamped.
    fn cc(&self, current: &[f64], g: &Geometry, offset: f64, e: f64) -> f64 {
        let n = current.len();
        let last = (n - 1) as f64;
        let scale = g.sampling_rate / (1.0 + e);
        let shift = g.start_lag * g.sampling_rate;
        let (mut s, mut ss, mut sr) = (0.0, 0.0, 0.0);
        for (&t, &r) in self.lags.iter().zip(&self.reference) {
            let p = t * scale - shift;
            let v = if p <= 0.0 {
                current[0]
            } else if p >= last {
                current[n - 1]
            } else {
                let j = p as usize;
                let f = p - j as f64;
                current[j] + f * (current[j + 1] - current[j])
            } - offset;
            s += v;
            ss += v * v;
            sr += v * r;
        }
        let var = ss - s * s / self.lags.len() as f64;
        if var > 0.0 {
            (sr / (self.energy * var).sqrt()).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    }
}

/// The measurement of one current trace: `(dvv, cc)` or a status.
fn measure_row(
    w: &Window,
    current: &[f64],
    g: &Geometry,
    grid: &[f64],
) -> std::result::Result<(f64, f64), Status> {
    check_row(current, g)?;
    let offset = current.iter().sum::<f64>() / current.len() as f64;
    let cc = |e: f64| w.cc(current, g, offset, e);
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
/// of `e` for a coefficient `cc` over lag intervals `t1..t2` (s, their
/// sizes) in the band `freqmin..freqmax` (Hz). Eq. 17 integrates `t^2`
/// over the window; for both sides of a correlation function the integral
/// runs over each side's interval.
#[must_use]
pub fn weaver_error(cc: f64, intervals: &[(f64, f64)], freqmin: f64, freqmax: f64) -> f64 {
    let x = cc.min(1.0);
    let t = 1.0 / (freqmax - freqmin);
    let pi = std::f64::consts::PI;
    let wc = pi * (freqmin + freqmax);
    let cubes: f64 = intervals
        .iter()
        .map(|(t1, t2)| t2.powi(3) - t1.powi(3))
        .sum();
    // In this order the factors stay in range for bands far from 1 Hz.
    (1.0 - x * x).sqrt() / (2.0 * x) * t.sqrt() / wc * (6.0 * (pi / 2.0).sqrt() / cubes).sqrt()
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
    let (fmin, fmax) = band(params.freqmin, params.freqmax)?;
    let g = input.geometry(window, side)?;
    if fmax > g.sampling_rate / 2.0 {
        return Err(DvvError::invalid(format!(
            "freqmax ({fmax} Hz) must not exceed the Nyquist frequency ({} Hz)",
            g.sampling_rate / 2.0
        )));
    }
    let w = Window::new(input.reference, &g);
    let intervals: Vec<(f64, f64)> = g
        .segments
        .iter()
        .map(|s| {
            let (a, b) = (g.lag(s.first).abs(), g.lag(s.first + s.len - 1).abs());
            (a.min(b), a.max(b))
        })
        .collect();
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
    let rows = per_row(input.current.nrows(), Vec::new, |buf: &mut Vec<f64>, r| {
        measure_row(&w, row_slice(input.current.row(r), buf), &g, &grid)
    });
    let mut out = Output::default();
    for row in rows {
        let (dvv, cc, status) = match row {
            Ok((e, c)) => (e, c, Status::Measured),
            Err(s) => (f64::NAN, f64::NAN, s),
        };
        out.dvv.push(dvv);
        out.cc.push(cc);
        out.dvv_error.push(if status == Status::Measured {
            weaver_error(cc, &intervals, fmin, fmax)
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
            freqmin: Some(0.5),
            freqmax: Some(3.0),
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
                freqmin: None,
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
        assert_relative_eq!(weaver_error(x, &[(t1, t2)], f1, f2), want, epsilon = 1e-15);
        assert_eq!(weaver_error(1.2, &[(t1, t2)], f1, f2), 0.0);
        // Two sides of equal size: twice the integral of t^2.
        assert_relative_eq!(
            weaver_error(x, &[(t1, t2), (t1, t2)], f1, f2),
            want / 2f64.sqrt(),
            epsilon = 1e-15
        );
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
        p.freqmax = Some(2.0);
        let out = stretching(&inp, &p).unwrap();
        assert_eq!(out.status[0], 0);
        assert!(out.dvv[0].abs() < 1e-9 && out.cc[0] > 1.0 - 1e-12);
        p.n_stretch = Some(100);
        let coarse = stretching(&inp, &p).unwrap();
        assert!(coarse.status[0] != 0 || coarse.dvv[0].abs() > 1e-3);
        // A band above Nyquist.
        p.n_stretch = None;
        p.freqmax = Some(10.5);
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
        p.freqmax = Some(500.0);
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
