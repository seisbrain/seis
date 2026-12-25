//! The dynamic time warping (DTW) method (Mikesell et al., 2015, after
//! Hale, 2013).
//!
//! In each segment of the lag window, the squared difference
//! `e(i, l) = (reference[i] - current[i + l])^2` for every sample `i` and
//! integer shift `l` within `+-L` samples, `L = ceil(max_dvv * t_max *
//! sampling_rate)` (`t_max` the largest lag in the window), is accumulated
//! forward in time (Hale, 2013, eq. 6; with the strain limit `b`, the
//! shift changing by at most one sample every `b` samples, his eq. 10 for
//! `b = 2`, general in his Appendix A and in Mikesell et al., 2015,
//! eq. 10), and the warping path is backtracked from the smallest
//! accumulated distance at the window's end (Hale, 2013, eq. 8). Shifts the trace's samples
//! cannot reach are the error of the nearest sample that can (constant
//! extrapolation, as SeisDvv.jl). dv/v is minus the slope of the shifts
//! (s) against lag (least squares), known to one sample over the lags of the
//! window at best, as the shifts are whole samples.
//!
//! The accumulation keeps one `n x (2 L + 1)` matrix per thread, reused
//! from trace to trace; the errors are recomputed where needed rather than
//! stored.

use ndarray::Array2;

use crate::error::{DvvError, Result};
use crate::fit::line;
use crate::input::{Input, Segment, Side, Status, check_row, lag_window, per_row, row_slice};

/// Most cells (samples times shifts) of the accumulated distance of a
/// segment (each thread holds one such matrix of f64).
pub const MAX_DTW_CELLS: usize = 1 << 24;

/// Parameters of [`dtw`].
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    /// `(lag_min, lag_max)`, s, required.
    pub lag_window: Option<(f64, f64)>,
    /// The side(s) of zero lag measured.
    pub side: Side,
    /// The largest `|dv/v|` the shifts can follow: it sets the largest
    /// shift, `max_dvv` times the largest lag in the window.
    pub max_dvv: f64,
    /// The strain limit of Hale (2013): the shift changes by at most one
    /// sample every `b` samples, so changes up to `1 / b` can be followed: `max_dvv` can't be
    /// larger.
    pub b: usize,
    /// Fit shift against lag with an intercept (else through the origin).
    pub fit_intercept: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            lag_window: None,
            side: Side::Both,
            max_dvv: 0.1,
            b: 10,
            fit_intercept: true,
        }
    }
}

impl Params {
    /// Checks the parameters on their own.
    pub fn validate(&self) -> Result<()> {
        lag_window(self.lag_window)?;
        if !(self.max_dvv.is_finite() && self.max_dvv > 0.0 && self.max_dvv < 1.0) {
            return Err(DvvError::invalid(format!(
                "max_dvv: must be in (0, 1), got {}",
                self.max_dvv
            )));
        }
        if self.b < 1 {
            return Err(DvvError::invalid("b: must be at least 1"));
        }
        if self.max_dvv > 1.0 / self.b as f64 {
            return Err(DvvError::invalid(format!(
                "max_dvv: must be at most 1 / b, as the shifts can't follow a larger change, \
                 got {} with b {}; give a smaller b or a smaller max_dvv",
                self.max_dvv, self.b
            )));
        }
        Ok(())
    }
}

/// The results of [`dtw`]: one value per current trace (NaN where `status`
/// is not 0), and the warping path.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// dv/v (a fraction), minus the slope of shift against lag.
    pub dvv: Vec<f64>,
    /// The standard error of the slope, or one sample over the lags of the
    /// window (from the first to the last) where that is more.
    pub dvv_error: Vec<f64>,
    /// The intercept of the fit (s): the shift at zero lag.
    pub intercept: Vec<f64>,
    /// The accumulated squared difference along the warping path.
    pub distance: Vec<f64>,
    /// [`Status`] code.
    pub status: Vec<i64>,
    /// The lag of each sample of the window (s).
    pub lag: Vec<f64>,
    /// The shift of each sample (s): positive when the current trace
    /// arrives later.
    pub shift: Array2<f64>,
}

/// One segment's squared differences: `e(i, l)` for shift `l - max`.
struct Errors<'a> {
    reference: &'a [f64],
    current: &'a [f64],
    max: usize,
}

impl Errors<'_> {
    fn at(&self, i: usize, l: usize) -> f64 {
        let n = self.reference.len();
        // Shift in samples, and the nearest sample whose shifted sample
        // exists.
        let s = l as isize - self.max as isize;
        let lo = (-s).max(0) as usize;
        let hi = (n as isize - 1 - s).min(n as isize - 1) as usize;
        let i = i.clamp(lo, hi);
        let d = self.reference[i] - self.current[(i as isize + s) as usize];
        d * d
    }
}

/// The candidate distances of sample `i` at shift index `l` from the
/// accumulated distances `d` (row-major, `nl` shifts): from `l - 1`, `l`
/// and `l + 1` (clamped at the edges), with the errors of the samples
/// skipped under the strain limit; and the shift indices `l - 1`,
/// `l + 1`. `ji` is the previous sample, `jb` the one `b` back.
fn candidates(
    d: &[f64],
    e: &Errors<'_>,
    nl: usize,
    ji: usize,
    jb: usize,
    l: usize,
) -> ([f64; 3], usize, usize) {
    let (lm, lp) = (l.saturating_sub(1), (l + 1).min(nl - 1));
    let (mut dm, d0, mut dp) = (d[jb * nl + lm], d[ji * nl + l], d[jb * nl + lp]);
    for k in jb + 1..=ji {
        dm += e.at(k, lm);
        dp += e.at(k, lp);
    }
    ([dm, d0, dp], lm, lp)
}

/// The warping path of one segment: the shift index of each sample into
/// `path`, and the accumulated error along it.
fn warp(e: &Errors<'_>, b: usize, d: &mut Vec<f64>, path: &mut [usize]) -> f64 {
    let n = e.reference.len();
    let nl = 2 * e.max + 1;
    d.clear();
    d.resize(n * nl, 0.0);
    for (l, cell) in d[..nl].iter_mut().enumerate() {
        *cell = e.at(0, l);
    }
    for i in 1..n {
        let (ji, jb) = (i - 1, i.saturating_sub(b));
        for l in 0..nl {
            let ([dm, d0, dp], _, _) = candidates(d, e, nl, ji, jb, l);
            d[i * nl + l] = e.at(i, l) + dm.min(d0).min(dp);
        }
    }
    // Backtrack from the end.
    let tail = &d[(n - 1) * nl..];
    let mut l = (0..nl).fold(0, |best, k| if tail[k] < tail[best] { k } else { best });
    let mut i = n - 1;
    path[i] = l;
    while i > 0 {
        let (ji, jb) = (i - 1, i.saturating_sub(b));
        let ([dm, d0, dp], lm, lp) = candidates(d, e, nl, ji, jb, l);
        let dl = dm.min(d0).min(dp);
        let next = if dl == d0 {
            l
        } else if dl == dm {
            lm
        } else {
            lp
        };
        i -= 1;
        path[i] = next;
        // A change of shift came from `b` samples back (at the band's
        // edges `lm` or `lp` can equal `l`, so test the change itself).
        if next != l {
            for _ in jb + 1..=ji {
                i -= 1;
                path[i] = next;
            }
        }
        l = next;
    }
    path.iter().enumerate().map(|(i, &l)| e.at(i, l)).sum()
}

/// dv/v of each current trace against the reference by DTW.
///
/// # Errors
///
/// [`DvvError::Invalid`] for invalid parameters or inputs (see
/// [`Params::validate`] and [`Input`]): also a largest shift not shorter
/// than a segment of the window, or a segment of more than
/// [`MAX_DTW_CELLS`] samples times shifts.
pub fn dtw(input: &Input<'_>, params: &Params) -> Result<Output> {
    params.validate()?;
    let g = input.geometry(lag_window(params.lag_window)?, params.side)?;
    let fs = g.sampling_rate;
    let (_, t_max) = g.lag_extent();
    let max = ((params.max_dvv * t_max * fs).ceil() as usize).max(1);
    for s in &g.segments {
        if max >= s.len {
            return Err(DvvError::invalid(format!(
                "the largest shift, max_dvv * {t_max} s = {max} samples, must be shorter than \
                 the lag window ({} samples)",
                s.len
            )));
        }
        if s.len.saturating_mul(2 * max + 1) > MAX_DTW_CELLS {
            return Err(DvvError::invalid(format!(
                "DTW of {} samples and {} shifts exceeds {MAX_DTW_CELLS} cells; shorten \
                 the lag window or lower max_dvv",
                s.len,
                2 * max + 1
            )));
        }
    }
    let lag: Vec<f64> = g.samples().map(|i| g.lag(i)).collect();
    let mut buf = Vec::new();
    let reference = row_slice(input.reference, &mut buf);
    let total = g.len();
    let rows = per_row(
        input.current.nrows(),
        || (Vec::new(), Vec::new()),
        |(d, row): &mut (Vec<f64>, Vec<f64>), r| {
            let x = row_slice(input.current.row(r), row);
            check_row(x, &g).map(|()| {
                let mut path = vec![0usize; total];
                let mut distance = 0.0;
                let mut at = 0;
                for &Segment { first, len } in &g.segments {
                    let e = Errors {
                        reference: &reference[first..first + len],
                        current: &x[first..first + len],
                        max,
                    };
                    distance += warp(&e, params.b, d, &mut path[at..at + len]);
                    at += len;
                }
                let shift: Vec<f64> = path.iter().map(|&l| (l as f64 - max as f64) / fs).collect();
                (shift, distance)
            })
        },
    );
    let (from, to) = lag
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &t| {
            (a.min(t), b.max(t))
        });
    let least = 1.0 / (fs * (to - from));
    let n = rows.len();
    let mut out = Output {
        dvv: Vec::with_capacity(n),
        dvv_error: Vec::with_capacity(n),
        intercept: Vec::with_capacity(n),
        distance: Vec::with_capacity(n),
        status: Vec::with_capacity(n),
        shift: Array2::from_elem((n, total), f64::NAN),
        lag,
    };
    for (r, row) in rows.into_iter().enumerate() {
        // A window of 2 samples cannot give a line with an intercept and
        // its error.
        let fitted = row.map(|(shift, distance)| {
            let f = line(&out.lag, &shift, None, params.fit_intercept);
            out.shift
                .row_mut(r)
                .assign(&ndarray::ArrayView1::from(&shift));
            (f, distance)
        });
        match fitted {
            Ok((Some(f), distance)) => {
                out.dvv.push(-f.slope);
                out.dvv_error.push(f.slope_error.max(least));
                out.intercept.push(f.intercept);
                out.distance.push(distance);
                out.status.push(Status::Measured as i64);
            }
            Ok((None, _)) => {
                out.dvv.push(f64::NAN);
                out.dvv_error.push(f64::NAN);
                out.intercept.push(f64::NAN);
                out.distance.push(f64::NAN);
                out.status.push(Status::TooFewWindows as i64);
            }
            Err(status) => {
                out.dvv.push(f64::NAN);
                out.dvv_error.push(f64::NAN);
                out.intercept.push(f64::NAN);
                out.distance.push(f64::NAN);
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
            ..Params::default()
        }
    }

    #[test]
    fn recovers_known_dvv() {
        let truth = [-0.02, 0.0, 0.01, 0.02];
        let (r, c) = pair(&truth, 20.0, 0.0, 1601);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 20.0,
            start_lag: 0.0,
        };
        let out = dtw(&inp, &params((5.0, 75.0), Side::Causal)).unwrap();
        assert_eq!(out.lag.len(), 1401);
        for (k, &d) in truth.iter().enumerate() {
            assert_eq!(out.status[k], 0);
            assert_relative_eq!(out.dvv[k], d, epsilon = 1e-3);
        }
        assert!(out.shift.row(1).iter().all(|s| *s == 0.0));
        assert_eq!(out.distance[1], 0.0);
        // No shift at all: known to a sample in the 70 s.
        assert_relative_eq!(out.dvv_error[1], 0.05 / 70.0, max_relative = 1e-12);
    }

    #[test]
    fn noise_does_not_bend_the_path() {
        // Noise of half the coda's strength at 30 s, and stronger than it at
        // 60 s: with b = 1 dv/v comes out far too large.
        let truth = [0.003; 8];
        let (r, mut c) = pair(&truth, 20.0, 0.0, 1601);
        for (k, mut row) in c.outer_iter_mut().enumerate() {
            for (i, v) in row.iter_mut().enumerate() {
                *v += 0.5 / std::f64::consts::E * coda_of_noise(i as f64 / 20.0, k);
            }
        }
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 20.0,
            start_lag: 0.0,
        };
        let out = dtw(&inp, &params((10.0, 60.0), Side::Causal)).unwrap();
        let mean = out.dvv.iter().sum::<f64>() / 8.0;
        assert_relative_eq!(mean, 0.003, epsilon = 1.5e-3);
    }

    /// Noise as strong as the coda at zero lag, at all times: 40 sines whose
    /// phases differ with `k`.
    fn coda_of_noise(t: f64, k: usize) -> f64 {
        (0..40)
            .map(|j| {
                let f = 0.53 + 2.4 * f64::from(j) / 39.0;
                let phase = (f64::from(j) + 41.0 * (k + 1) as f64).powi(2) * 1.234_567;
                (2.0 * std::f64::consts::PI * f * t + phase).sin()
            })
            .sum()
    }

    /// The forward pass's best final distance.
    fn best_distance(e: &Errors<'_>, b: usize) -> (f64, Vec<usize>) {
        let mut d = Vec::new();
        let mut path = vec![0; e.reference.len()];
        let got = warp(e, b, &mut d, &mut path);
        let nl = 2 * e.max + 1;
        let tail = &d[(e.reference.len() - 1) * nl..];
        let best = tail.iter().copied().fold(f64::INFINITY, f64::min);
        assert_relative_eq!(got, best, max_relative = 1e-12);
        (got, path)
    }

    #[test]
    fn backtracking_follows_the_forward_pass() {
        // A path along the band's edge with b = 2: the backtracking took
        // the straight step for a change and skipped samples (34, not 10).
        let (r, c) = ([0.0, 5.0, 4.0, 3.0], [3.0, 6.0, 0.0, 4.0]);
        let e = Errors {
            reference: &r,
            current: &c,
            max: 1,
        };
        let (distance, path) = best_distance(&e, 2);
        assert_eq!(distance, 10.0);
        assert_eq!(path, vec![1, 1, 2, 2]); // shifts 0, 0, 1, 1
        let r = Array1::from_vec(r.to_vec());
        let c = Array1::from_vec(c.to_vec()).insert_axis(ndarray::Axis(0));
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 1.0,
            start_lag: 0.0,
        };
        let mut p = params((0.0, 3.0), Side::Causal);
        p.b = 2;
        assert_eq!(dtw(&inp, &p).unwrap().distance[0], 10.0);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(200))]
        #[test]
        fn path_distance_is_the_minimum(
            r in proptest::collection::vec(-5.0f64..5.0, 12),
            c in proptest::collection::vec(-5.0f64..5.0, 12),
            max in 1usize..4,
            b in 1usize..5,
        ) {
            let e = Errors { reference: &r, current: &c, max };
            let (_, path) = best_distance(&e, b);
            for w in path.windows(2) {
                prop_assert!(w[0].abs_diff(w[1]) <= 1);
            }
        }
    }

    #[test]
    fn strain_limit_and_sides() {
        let (r, c) = pair(&[0.02], 20.0, -80.0, 3201);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 20.0,
            start_lag: -80.0,
        };
        for side in [Side::Acausal, Side::Both] {
            for b in [1, 5] {
                let mut p = params((5.0, 75.0), side);
                p.b = b;
                let out = dtw(&inp, &p).unwrap();
                assert_relative_eq!(out.dvv[0], 0.02, epsilon = 1e-3);
                // Within a side, the shift moves by at most one sample
                // per sample.
                let s = out.shift.row(0);
                let half = s.len() / 2;
                for side in [
                    &s.as_slice().unwrap()[..half],
                    &s.as_slice().unwrap()[half..],
                ] {
                    for w in side.windows(2) {
                        assert!((w[1] - w[0]).abs() <= 1.0 / 20.0 + 1e-12);
                    }
                }
            }
        }
        let mut p = params((5.0, 75.0), Side::Causal);
        p.fit_intercept = false;
        assert_eq!(dtw(&inp, &p).unwrap().intercept[0], 0.0);
    }

    #[test]
    fn statuses_and_errors() {
        let (r, mut c) = pair(&[0.0, 0.0], 20.0, 0.0, 801);
        c[[0, 3]] = f64::NAN;
        c.row_mut(1).fill(1.0);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 20.0,
            start_lag: 0.0,
        };
        let out = dtw(&inp, &params((5.0, 35.0), Side::Causal)).unwrap();
        assert_eq!(out.status, vec![1, 2]);
        let mut p = params((5.0, 35.0), Side::Causal);
        (p.max_dvv, p.b) = (0.99, 1);
        assert!(dtw(&inp, &p).is_err());
        // Shifts can't follow a change larger than 1 / b.
        for b in 2..=1000 {
            p.b = b;
            p.max_dvv = 1.0 / b as f64;
            assert!(p.validate().is_ok(), "{b}");
            p.max_dvv *= 1.0 + 1e-12;
            assert!(p.validate().is_err(), "{b}");
        }
        p.max_dvv = 0.0;
        assert!(p.validate().is_err());
        p.max_dvv = 0.1;
        p.b = 0;
        assert!(p.validate().is_err());
        let long = Array1::from_shape_fn(400_001, |i| coda(i as f64 / 1000.0));
        let lc = Array2::zeros((0, 400_001));
        let inp = Input {
            reference: long.view(),
            current: lc.view(),
            sampling_rate: 1000.0,
            start_lag: 0.0,
        };
        assert!(dtw(&inp, &params((1.0, 400.0), Side::Causal)).is_err());
        // Two samples cannot give a line with an intercept and its error.
        let (r, c) = pair(&[0.0], 10.0, 0.0, 101);
        let inp = Input {
            reference: r.view(),
            current: c.view(),
            sampling_rate: 10.0,
            start_lag: 0.0,
        };
        let mut p = params((5.0, 5.1), Side::Causal);
        p.max_dvv = 0.01;
        let out = dtw(&inp, &p).unwrap();
        assert_eq!(out.status, vec![3]);
        assert!(out.shift.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn errors_extrapolate_at_the_edges() {
        let r = [1.0, 2.0, 3.0];
        let c = [0.0, 5.0, 7.0];
        let e = Errors {
            reference: &r,
            current: &c,
            max: 1,
        };
        // Shift -1 at sample 0 takes sample 1's error, (2 - 0)^2.
        assert_eq!(e.at(0, 0), 4.0);
        // Shift +1 at sample 2 takes sample 1's error, (2 - 7)^2.
        assert_eq!(e.at(2, 2), 25.0);
        assert_eq!(e.at(1, 1), 9.0);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(12))]
        #[test]
        fn recovers_any_dvv(dvv in -0.02f64..0.02) {
            let (r, c) = pair(&[dvv], 20.0, 0.0, 1201);
            let inp = Input {
                reference: r.view(),
                current: c.view(),
                sampling_rate: 20.0,
                start_lag: 0.0,
            };
            let out = dtw(&inp, &params((5.0, 55.0), Side::Causal)).unwrap();
            prop_assert_eq!(out.status[0], 0);
            prop_assert!((out.dvv[0] - dvv).abs() < 2e-3, "{} vs {}", out.dvv[0], dvv);
        }
    }
}
