//! Attenuation: a modulus with a nearly constant quality factor over a band
//! of frequencies, from a few Zener bodies side by side
//! (`attenuation_model.f90`).
//!
//! With the relaxation frequencies `theta` and the weights `w`, the modulus
//! at angular frequency `om` is
//! `M (1 + sum(w * i om / (theta + i om)))`, `M` being the one at rest.
//! The original's relaxation times are `tau_sigma = 1 / theta` and
//! `tau_epsilon = tau_sigma * (1 + BODIES * w)`.

use crate::{Error, Result};
use std::f64::consts::TAU;

/// Zener bodies of each modulus (the original's default, `N_SLS`).
pub const BODIES: usize = 3;
/// The lowest quality factor of a modulus. Below it high frequencies would be
/// so much faster than the model that the time step could be unstable.
pub const LEAST: f64 = 5.0;

/// The Zener bodies of one modulus.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Relaxation {
    /// Relaxation frequencies (1/s).
    pub theta: [f64; BODIES],
    /// Weights; all 0 for no attenuation.
    pub weight: [f64; BODIES],
}

/// How the memory of each body goes on in one time step, and what it adds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Decay {
    /// Over half a step.
    pub half: [f64; BODIES],
    /// Of the present strain.
    pub gain: [f64; BODIES],
}

impl Relaxation {
    /// The bodies for the quality factor `q` from `low` to `high` Hz: the
    /// relaxation frequencies evenly spaced in the logarithm, the weights by
    /// least squares at `2 * BODIES - 1` frequencies (the original's fit
    /// without `USE_SOLVOPT`).
    ///
    /// # Errors
    ///
    /// If `q` is below [`LEAST`], or a weight negative.
    pub fn fit(q: f64, low: f64, high: f64) -> Result<Self> {
        let ladder = |k: usize, n: usize| TAU * low * (high / low).powf(k as f64 / (n - 1) as f64);
        let theta = std::array::from_fn(|k| ladder(k, BODIES));
        if q.is_infinite() {
            return Ok(Self {
                theta,
                weight: [0.0; BODIES],
            });
        }
        const M: usize = 2 * BODIES - 1;
        let mut a: [[f64; M]; BODIES] = theta.map(|p: f64| {
            std::array::from_fn(|k| {
                let om = ladder(k, M);
                om * (p - om / q) / (p * p + om * om)
            })
        });
        let weight = least_squares(&mut a, [1.0 / q; M]);
        if q >= LEAST && weight.iter().all(|w| w.is_finite() && *w >= 0.0) {
            return Ok(Self { theta, weight });
        }
        Err(Error::Attenuation(format!(
            "a quality factor must be at least {LEAST}, got {q:.4}"
        )))
    }

    /// Whether there is any attenuation.
    pub fn active(&self) -> bool {
        self.weight.iter().any(|&w| w != 0.0)
    }

    /// The modulus at a frequency (Hz) over the one at rest: its real part
    /// and its imaginary part.
    pub fn modulus(&self, frequency: f64) -> [f64; 2] {
        let om = TAU * frequency;
        self.theta
            .iter()
            .zip(&self.weight)
            .fold([1.0, 0.0], |[re, im], (p, w)| {
                let d = p * p + om * om;
                [re + w * om * om / d, im + w * om * p / d]
            })
    }

    /// The modulus of an instant change over the real part of the one at a
    /// frequency (Hz): what turns the given moduli into those of the time
    /// steps.
    pub fn unrelaxed(&self, frequency: f64) -> f64 {
        (1.0 + self.weight.iter().sum::<f64>()) / self.modulus(frequency)[0]
    }

    pub(crate) fn decay(&self, dt: f64) -> Decay {
        let all = 1.0 + self.weight.iter().sum::<f64>();
        let half = self.theta.map(|p| (-0.5 * dt * p).exp());
        let gain = std::array::from_fn(|k| self.weight[k] / all * (half[k] - 1.0));
        Decay { half, gain }
    }
}

/// The `x` for which `sum(x[k] * a[k])` is nearest to `b`, by orthogonal
/// columns (modified Gram-Schmidt; every column is swept twice).
fn least_squares<const K: usize, const M: usize>(
    a: &mut [[f64; M]; K],
    mut b: [f64; M],
) -> [f64; K] {
    let dot = |x: &[f64; M], y: &[f64; M]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
    let mut r = [[0.0; K]; K];
    let mut c = [0.0; K];
    for k in 0..K {
        let mut column = a[k];
        for _ in 0..2 {
            for (m, before) in a.iter().enumerate().take(k) {
                let s = dot(before, &column);
                r[m][k] += s;
                for (x, y) in column.iter_mut().zip(before) {
                    *x -= s * y;
                }
            }
        }
        r[k][k] = dot(&column, &column).sqrt();
        a[k] = column.map(|x| x / r[k][k]);
        c[k] = dot(&a[k], &b);
        for (x, y) in b.iter_mut().zip(&a[k]) {
            *x -= c[k] * y;
        }
    }
    let mut x = [0.0; K];
    for k in (0..K).rev() {
        let rest: f64 = (k + 1..K).map(|m| r[k][m] * x[m]).sum();
        x[k] = (c[k] - rest) / r[k][k];
    }
    x
}

/// The quality factor of the modulus `lambda + mu`, which with that of `mu`
/// gives the quality factors `qp` and `qs` of the waves.
///
/// # Errors
///
/// If P waves would be damped less than their shear alone damps them, or so
/// much that the modulus has a quality factor below [`LEAST`].
pub fn bulk_quality(vp: f64, vs: f64, qp: f64, qs: f64) -> Result<f64> {
    let loss = (vp * vp / qp - vs * vs / qs) / (vp * vp - vs * vs);
    // a rounding error below 0 is 0
    if loss < -1e-12 || loss > (1.0 + 1e-12) / LEAST {
        let most = qs * (vp / vs).powi(2);
        let least = 1.0 / ((1.0 - (vs / vp).powi(2)) / LEAST + 1.0 / most);
        return Err(Error::Attenuation(format!(
            "qp must be from {least:.4} to {most:.4} at qs = {qs}, got {qp}"
        )));
    }
    Ok(if loss < 1e-12 {
        f64::INFINITY
    } else {
        1.0 / loss
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waves_are_not_much_faster_than_the_model_says() {
        for q in [LEAST, 10.0, 100.0] {
            let r = Relaxation::fit(q, 0.2, 20.0).unwrap();
            // (where the velocities hold at the lowest frequency)
            assert!(r.unrelaxed(0.2).sqrt() < 1.5);
        }
        assert!(Relaxation::fit(0.99 * LEAST, 0.2, 20.0).is_err());
    }

    #[test]
    fn the_quality_factor_is_nearly_constant_in_the_band() {
        for q in [20.0, 100.0, 1000.0] {
            let r = Relaxation::fit(q, 0.2, 20.0).unwrap();
            for k in 0..=40 {
                let [re, im] = r.modulus(0.2 * 100f64.powf(f64::from(k) / 40.0));
                let off = re / im / q - 1.0;
                assert!(off.abs() < 0.09, "{q}: {off}");
            }
        }
    }

    #[test]
    fn no_attenuation_has_no_weights() {
        let r = Relaxation::fit(f64::INFINITY, 0.2, 20.0).unwrap();
        assert!(!r.active());
        assert_eq!(r.unrelaxed(1.0), 1.0);
        assert!(Relaxation::fit(0.5, 0.2, 20.0).is_err());
    }

    #[test]
    fn quality_factors_of_the_waves() {
        // equal factors stay equal; no loss in bulk is the largest qp
        assert!((bulk_quality(3000.0, 1500.0, 50.0, 50.0).unwrap() - 50.0).abs() < 1e-9);
        assert!(
            bulk_quality(3000.0, 1500.0, 200.0, 50.0)
                .unwrap()
                .is_infinite()
        );
        assert!(bulk_quality(3000.0, 1500.0, 201.0, 50.0).is_err());
        // the bounds in the message are those that pass
        let e = bulk_quality(1500.0, 800.0, 6.0, 15.0).unwrap_err();
        assert!(
            e.to_string().contains("from 6.1700 to 52.7344 at qs = 15"),
            "{e}"
        );
        assert!(bulk_quality(1500.0, 800.0, 6.1701, 15.0).is_ok());
        assert!(bulk_quality(1500.0, 800.0, 6.1700, 15.0).is_err());
    }

    #[test]
    fn a_constant_strain_relaxes() {
        // after a long time under a constant strain the modulus at rest is left
        let r = Relaxation::fit(30.0, 0.5, 50.0).unwrap();
        let d = r.decay(1e-3);
        let mut e = [0.0; BODIES];
        for _ in 0..20_000 {
            for k in 0..BODIES {
                e[k] = d.half[k] * d.half[k] * e[k] + d.gain[k] * (1.0 + d.half[k]);
            }
        }
        let left = (1.0 + e.iter().sum::<f64>()) * (1.0 + r.weight.iter().sum::<f64>());
        assert!((left - 1.0).abs() < 1e-12, "{left}");
    }
}
