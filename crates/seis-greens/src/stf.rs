//! Source time functions as discrete convolution weights.
//!
//! A store holds the response to a step. A source whose moment (or force)
//! grows as M(t) from 0 at the origin time gives the step response
//! convolved with dM/dt; on a grid of interval dt, the weight of lag j is
//! the growth of M over that sample's interval,
//! `w_j = M(j dt + dt/2) - M(j dt - dt/2)`, so the weights of a unit
//! moment sum to 1 exactly and the static displacement is kept.
//!
//! Velocity and acceleration are the step response convolved with the
//! derivatives of dM/dt, so they have weights of their own, as exact as
//! those of the displacement: the same difference of the derivative of M
//! over the sample's interval, where that derivative is continuous. Where
//! it jumps (a boxcar's corners), the jump falls between two samples, and
//! a difference over one interval would put it on the nearest; a second
//! (third) central difference of the continuous function below it,
//! divided by dt (dt²), shares it between them in proportion, which keeps
//! its time. For a step this is the central difference of the trace,
//! `(u[k + 1] - u[k - 1]) / 2 dt`, and for acceleration
//! `(u[k + 1] - 2 u[k] + u[k - 1]) / dt²`.

use crate::error::{Result, finite, invalid};

/// The most weights of one source time function (bounds memory).
pub const MAX_WEIGHTS: usize = 1 << 24;

/// A source time function: how the moment (or force) grows from 0 at the
/// origin time to its final value.
#[derive(Debug, Clone, PartialEq)]
pub enum Stf {
    /// A step at the origin time.
    Step,
    /// A symmetric triangle of moment rate lasting the duration (s).
    Triangle(f64),
    /// A constant moment rate lasting the duration (s).
    Boxcar(f64),
    /// Brune's ω² moment rate, `t/τ² exp(-t/τ)` with `τ = duration / 2π`
    /// (the duration is the inverse corner frequency), cut where its
    /// moment is within 1e-12 of the final one.
    Brune(f64),
    /// A moment rate of unit area: sample `i` is the mean rate over
    /// `[i dt, (i + 1) dt)` after the origin time.
    Rate {
        /// The rate (1/s).
        values: Vec<f64>,
        /// Its sampling interval (s).
        dt: f64,
    },
    /// A history of the source's value (a force in N): sample `i` is the
    /// value at `i dt` after the origin time, linear in between, 0 before
    /// the origin time and the last value after the end.
    History {
        /// The values.
        values: Vec<f64>,
        /// Its sampling interval (s).
        dt: f64,
    },
}

/// The largest relative misfit of a moment rate's area to 1.
pub const RATE_AREA_TOLERANCE: f64 = 1e-3;

const BRUNE_CUT: f64 = 31.0;

fn positive(value: f64, name: &str) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "{name} must be positive and finite, not {value}"
        )))
    }
}

impl Stf {
    /// The time (s) after which the function has reached its final value.
    pub fn duration(&self) -> f64 {
        match self {
            Self::Step => 0.0,
            Self::Triangle(d) | Self::Boxcar(d) => *d,
            Self::Brune(d) => BRUNE_CUT * d / (2.0 * std::f64::consts::PI),
            Self::Rate { values, dt } => values.len() as f64 * dt,
            Self::History { values, dt } => values.len().saturating_sub(1) as f64 * dt,
        }
    }

    /// Checks the parameters.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Step => Ok(()),
            Self::Triangle(d) | Self::Boxcar(d) | Self::Brune(d) => positive(*d, "duration"),
            Self::Rate { values, dt } => {
                positive(*dt, "the moment rate's sampling interval")?;
                if values.is_empty() {
                    return Err(invalid("the moment rate must not be empty"));
                }
                finite(values, "the moment rate")?;
                let area = values.iter().sum::<f64>() * dt;
                if (area - 1.0).abs() > RATE_AREA_TOLERANCE {
                    return Err(invalid(format!(
                        "the moment rate must have unit area (sum * dt = 1), not {area}"
                    )));
                }
                Ok(())
            }
            Self::History { values, dt } => {
                positive(*dt, "the history's sampling interval")?;
                if values.is_empty() {
                    return Err(invalid("the history must not be empty"));
                }
                finite(values, "the history")
            }
        }
    }

    /// The order of the highest derivative of M that is continuous, or
    /// jumps only at the origin time, where a jump is on a sample (at
    /// most 2, the most [`Stf::weights`] needs).
    fn smoothness(&self) -> usize {
        match self {
            Self::Brune(_) => 2,
            Self::Triangle(_) => 1,
            _ => 0,
        }
    }

    /// Derivative `order` (at most [`Stf::smoothness`]) of M at `t` (s
    /// after the origin time), the mean of both sides where M itself
    /// jumps; `prefix` holds the running sums of a [`Stf::Rate`]
    /// (`prefix[i]` the sum of its first `i` values).
    fn derivative(&self, order: usize, t: f64, prefix: &[f64]) -> f64 {
        debug_assert!(order <= self.smoothness());
        if t < 0.0 {
            return 0.0;
        }
        match self {
            Self::Step if t == 0.0 => 0.5,
            Self::Step => 1.0,
            Self::Boxcar(d) => (t / d).min(1.0),
            Self::Triangle(d) => {
                let x = (t / d).min(1.0);
                match (order, x <= 0.5) {
                    (0, true) => 2.0 * x * x,
                    (0, false) => 1.0 - 2.0 * (1.0 - x) * (1.0 - x),
                    (_, true) => 4.0 * x / d,
                    (_, false) => 4.0 * (1.0 - x) / d,
                }
            }
            Self::Brune(d) => {
                let per_tau = 2.0 * std::f64::consts::PI / d;
                let x = t * per_tau;
                match order {
                    0 if x >= BRUNE_CUT => 1.0,
                    0 => 1.0 - (1.0 + x) * (-x).exp(),
                    _ if x >= BRUNE_CUT => 0.0,
                    1 => per_tau * x * (-x).exp(),
                    _ => per_tau * per_tau * (1.0 - x) * (-x).exp(),
                }
            }
            Self::Rate { values, dt } => {
                let x = t / dt;
                let i = x.floor() as usize;
                if i >= values.len() {
                    return 1.0;
                }
                (prefix[i] + values[i] * (x - i as f64)) / prefix[values.len()]
            }
            Self::History { values, .. } if t == 0.0 => 0.5 * values[0],
            Self::History { values, dt } => {
                let x = t / dt;
                if x >= (values.len() - 1) as f64 {
                    return values[values.len() - 1];
                }
                let i = x.floor() as usize;
                let f = x - i as f64;
                values[i] * (1.0 - f) + values[i + 1] * f
            }
        }
    }

    /// The convolution weights on a grid of interval `dt` (see the module
    /// docs) that give derivative `order` of the displacement: 0, 1 for
    /// velocity or 2 for acceleration. Those of the displacement start at
    /// lag 0 and sum to the final value (1 for a moment). Those of a
    /// derivative have one more lag at each end, [`first_lag`] being the
    /// first, and sum to 0.
    pub fn weights(&self, dt: f64, order: usize) -> Result<Vec<f64>> {
        self.validate()?;
        positive(dt, "dt")?;
        if !dt.is_normal() {
            return Err(invalid(format!("dt {dt} is too small")));
        }
        if order > 2 {
            return Err(invalid(format!("derivative {order} is not supported")));
        }
        // The last edge, (n - 1/2) dt, reaches the duration (snapped: a
        // quotient a rounding error above a whole number is it).
        let n = (self.duration() / dt + 0.5 - 1e-9).ceil().max(1.0);
        if n > MAX_WEIGHTS as f64 {
            return Err(invalid(format!(
                "the source time function lasts more than {MAX_WEIGHTS} samples"
            )));
        }
        let first = first_lag(order);
        let n = n as usize + 2 * first.unsigned_abs() as usize;
        let prefix: Vec<f64> = match self {
            Self::Rate { values, .. } => std::iter::once(0.0)
                .chain(values.iter().scan(0.0, |acc, v| {
                    *acc += v;
                    Some(*acc)
                }))
                .collect(),
            _ => Vec::new(),
        };
        let exact = order.min(self.smoothness());
        let differences = order + 1 - exact;
        let mut w: Vec<f64> = (0..n + differences)
            .map(|i| {
                let lag = i as f64 + first as f64 - 0.5 * differences as f64;
                self.derivative(exact, lag * dt, &prefix)
            })
            .collect();
        for _ in 0..differences {
            w = w.windows(2).map(|w| w[1] - w[0]).collect();
        }
        for _ in exact..order {
            w.iter_mut().for_each(|w| *w /= dt);
        }
        if !w.iter().all(|w| w.is_finite()) {
            return Err(invalid(
                "the source time function overflows at this sampling interval",
            ));
        }
        Ok(w)
    }
}

/// The lag (samples) of the first of the weights that give derivative
/// `order` of the displacement ([`Stf::weights`]).
pub const fn first_lag(order: usize) -> i64 {
    if order == 0 { 0 } else { -1 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn total(w: &[f64]) -> f64 {
        w.iter().sum()
    }

    #[test]
    fn unit_area_shapes() {
        for stf in [
            Stf::Step,
            Stf::Boxcar(0.33),
            Stf::Triangle(1.0),
            Stf::Brune(0.5),
            Stf::Rate {
                values: vec![2.0, 4.0, 4.0],
                dt: 0.1,
            },
        ] {
            let w = stf.weights(0.01, 0).unwrap();
            assert_relative_eq!(total(&w), 1.0, max_relative = 1e-12);
            assert!(w.iter().all(|v| *v >= -1e-15));
        }
    }

    #[test]
    fn triangle_is_symmetric() {
        let w = Stf::Triangle(1.0).weights(0.1, 0).unwrap();
        // Lags 0..=10; the first and last intervals hold half a sample.
        assert_eq!(w.len(), 11);
        for j in 0..=10 {
            assert_relative_eq!(w[j], w[10 - j], epsilon = 1e-15);
        }
        assert_relative_eq!(w[5], 0.19, max_relative = 1e-12);
        assert_eq!(Stf::Step.weights(0.1, 0).unwrap(), vec![1.0]);
        assert_eq!(Stf::Step.duration(), 0.0);
        // 1.11 / 0.02 + 0.5 is 56.000000000000007.
        assert_eq!(Stf::Boxcar(1.11).weights(0.02, 0).unwrap().len(), 56);
    }

    #[test]
    fn boxcar_and_rate_agree() {
        let a = Stf::Boxcar(0.3).weights(0.05, 0).unwrap();
        let b = Stf::Rate {
            values: vec![1.0 / 0.3; 3],
            dt: 0.1,
        }
        .weights(0.05, 0)
        .unwrap();
        for (x, y) in a.iter().zip(&b) {
            assert_relative_eq!(x, y, epsilon = 1e-12);
        }
    }

    #[test]
    fn history_increments() {
        let stf = Stf::History {
            values: vec![2.0, 2.0, 5.0],
            dt: 1.0,
        };
        let w = stf.weights(1.0, 0).unwrap();
        // Jumps to 2 at the origin, then grows to 5 between 1 and 2 s
        // (half of it in each of the intervals around 1 s and 2 s).
        assert_relative_eq!(w[0], 2.0);
        assert_relative_eq!(w[1], 1.5);
        assert_relative_eq!(w[2], 1.5);
        assert_relative_eq!(total(&w), 5.0);
        assert_relative_eq!(stf.duration(), 2.0);
        let one = Stf::History {
            values: vec![-3.0],
            dt: 1.0,
        };
        assert_eq!(one.weights(0.5, 0).unwrap(), vec![-3.0]);
    }

    #[test]
    fn brune_reaches_one() {
        let stf = Stf::Brune(2.0);
        assert_relative_eq!(stf.derivative(0, 1e6, &[]), 1.0);
        assert!(stf.derivative(0, 0.1, &[]) < 0.05);
    }

    /// The discrete Fourier transform of the weights at `f` (Hz).
    fn spectrum(w: &[f64], order: usize, dt: f64, f: f64) -> (f64, f64) {
        let at = |(j, w): (usize, &f64)| {
            let x = -2.0 * std::f64::consts::PI * f * dt * (j as i64 + first_lag(order)) as f64;
            (w * x.cos(), w * x.sin())
        };
        let add = |a: (f64, f64), b: (f64, f64)| (a.0 + b.0, a.1 + b.1);
        w.iter().enumerate().map(at).fold((0.0, 0.0), add)
    }

    /// Velocity and acceleration are the derivatives of the displacement
    /// of any function in the band, whatever sample its corners fall
    /// between: their spectra are iω and -ω² times the displacement's.
    #[test]
    fn derivatives_in_the_band() {
        let dt = 0.02;
        let rate = [1.0, 3.0, 2.0, 0.5].map(|v| v / (6.5 * 0.07)).to_vec();
        for (stf, worst) in [
            (Stf::Triangle(0.313), [0.001, 0.02]),
            (Stf::Brune(0.5), [0.001, 0.02]),
            (Stf::Boxcar(0.313), [0.02, 0.04]),
            (
                Stf::Rate {
                    values: rate,
                    dt: 0.07,
                },
                [0.02, 0.04],
            ),
            (
                Stf::History {
                    values: vec![0.0, 2.0, -1.0, 3.0],
                    dt: 0.07,
                },
                [0.02, 0.04],
            ),
            (Stf::Step, [0.07, 0.04]),
        ] {
            let u = stf.weights(dt, 0).unwrap();
            for order in [1, 2] {
                let w = stf.weights(dt, order).unwrap();
                assert_eq!(w.len(), u.len() + 2);
                let peak = w.iter().fold(0.0f64, |a, w| a.max(w.abs()));
                assert!(total(&w).abs() < 1e-11 * peak, "{stf:?}");
                // To a tenth of the sampling rate.
                for f in [0.5, 1.0, 2.5, 5.0] {
                    let omega = 2.0 * std::f64::consts::PI * f;
                    let (re, im) = spectrum(&u, 0, dt, f);
                    let want = match order {
                        1 => (-omega * im, omega * re),
                        _ => (-omega * omega * re, -omega * omega * im),
                    };
                    let got = spectrum(&w, order, dt, f);
                    let misfit = (got.0 - want.0).hypot(got.1 - want.1);
                    let size = omega.powi(order as i32);
                    assert!(
                        misfit < worst[order - 1] * size,
                        "{stf:?} {order} {f}: {misfit} of {size}"
                    );
                }
            }
        }
    }

    #[test]
    fn derivatives_of_a_step() {
        let v = Stf::Step.weights(0.5, 1).unwrap();
        assert_eq!(v, vec![1.0, 0.0, -1.0]);
        let a = Stf::Step.weights(0.5, 2).unwrap();
        assert_eq!(a, vec![4.0, -8.0, 4.0]);
        // A boxcar's corner midway between two samples is shared.
        let w = Stf::Boxcar(0.25).weights(0.1, 1).unwrap();
        for (w, want) in w.iter().zip([0.0, 4.0, 0.0, -2.0, -2.0]) {
            assert_relative_eq!(*w, want, epsilon = 1e-12);
        }
    }

    #[test]
    fn invalid_functions() {
        assert!(Stf::Step.weights(0.1, 3).is_err());
        assert!(Stf::Step.weights(1e-200, 2).is_err());
        assert!(Stf::Step.weights(f64::from_bits(1)).is_err());
        let bad = |s: Stf| s.weights(0.1, 0).is_err();
        assert!(bad(Stf::Triangle(0.0)));
        assert!(bad(Stf::Boxcar(f64::NAN)));
        assert!(bad(Stf::Brune(-1.0)));
        assert!(bad(Stf::Rate {
            values: vec![],
            dt: 0.1
        }));
        assert!(bad(Stf::Rate {
            values: vec![1.0],
            dt: 0.1
        }));
        assert!(bad(Stf::Rate {
            values: vec![f64::NAN],
            dt: 0.1
        }));
        assert!(bad(Stf::Rate {
            values: vec![1.0],
            dt: 0.0
        }));
        assert!(bad(Stf::History {
            values: vec![],
            dt: 0.1
        }));
        assert!(bad(Stf::History {
            values: vec![1.0],
            dt: -1.0
        }));
        assert!(bad(Stf::Boxcar(1e9)));
        assert!(Stf::Step.weights(0.0, 0).is_err());
    }
}
