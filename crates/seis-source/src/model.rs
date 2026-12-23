//! The source model and the quantities derived from it, in SI base units:
//! seismic moment (N·m), corner frequency (Hz), t* (s), distances (m),
//! velocities (m/s), densities (kg/m³), energy (J), stresses (Pa).

use seis_check::positive;
use std::f64::consts::{LN_10, LOG10_E, PI};

/// Moment magnitude of a seismic moment `m0` (N·m), the IASPEI (2013)
/// standard form of Hanks & Kanamori (1979):
/// `Mw = (2/3) (log10 M0 - 9.1)`. NaN for `m0 <= 0` or NaN.
#[must_use]
pub fn moment_magnitude(m0: f64) -> f64 {
    if m0 > 0.0 {
        (m0.log10() - 9.1) / 1.5
    } else {
        f64::NAN
    }
}

/// Seismic moment (N·m) of a moment magnitude: the inverse of
/// [`moment_magnitude`], `M0 = 10^(1.5 Mw + 9.1)`.
#[must_use]
pub fn seismic_moment(mw: f64) -> f64 {
    10f64.powf(1.5 * mw + 9.1)
}

/// Energy magnitude of a radiated energy `er` (J):
/// `Me = (2/3) (log10 Er - 4.4)`, the regression `log10 Er = 4.4 + 1.5 Ms`
/// of Choy & Boatwright (1995) with Me for Ms (NMSOP-2 IS 3.6, eq. 11).
/// NaN for `er <= 0` or NaN.
#[must_use]
pub fn energy_magnitude(er: f64) -> f64 {
    if er > 0.0 {
        (er.log10() - 4.4) / 1.5
    } else {
        f64::NAN
    }
}

/// The Brune (1970) ω² source spectrum with whole-path attenuation, in
/// moment magnitude units (SourceSpec's spectral model):
///
/// `Y(f) = Mw - (2/3) log10(1 + (f/fc)^2) - (2/3) π f t* log10(e)`,
///
/// the magnitude of the moment spectrum
/// `M0 exp(-π f t*) / (1 + (f/fc)^2)`.
#[must_use]
pub fn brune_magnitude(f: f64, mw: f64, fc: f64, t_star: f64) -> f64 {
    let x = f / fc;
    mw - (2.0 / 3.0) * (x * x).ln_1p() / LN_10 - (2.0 / 3.0) * LOG10_E * PI * f * t_star
}

/// Partial derivatives of [`brune_magnitude`] by `(Mw, fc, t*)`.
#[must_use]
pub fn brune_gradient(f: f64, fc: f64) -> [f64; 3] {
    let x2 = (f / fc) * (f / fc);
    [
        1.0,
        (2.0 / 3.0) / LN_10 * 2.0 * x2 / (fc * (1.0 + x2)),
        -(2.0 / 3.0) * LOG10_E * PI * f,
    ]
}

/// The shape of a source spectrum, `Ω(f) = Ω0 / (1 + (f/fc)^(γ n))^(1/γ)`
/// (Prieto et al., 2004, eq. 5, after Abercrombie, 1995): `n` the
/// high-frequency fall-off and `γ` the sharpness of the corner. `n = 2`,
/// `γ = 1` is Brune (1970); `n = 2`, `γ = 2` Boatwright (1980).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    /// High-frequency fall-off `n`: `Ω ∝ f^-n` well above `fc`.
    pub n: f64,
    /// Corner sharpness `γ`: `Ω(fc) = Ω0 / 2^(1/γ)`.
    pub gamma: f64,
}

impl Default for Shape {
    fn default() -> Self {
        Self::BRUNE
    }
}

impl Shape {
    /// Brune (1970): `n = 2`, `γ = 1`.
    pub const BRUNE: Self = Self { n: 2.0, gamma: 1.0 };
    /// Boatwright (1980): `n = 2`, `γ = 2`.
    pub const BOATWRIGHT: Self = Self { n: 2.0, gamma: 2.0 };

    /// Check that `n` and `γ` are finite and positive.
    ///
    /// # Errors
    /// For a value out of range.
    pub fn validate(&self) -> crate::Result<()> {
        positive("n", self.n)?;
        positive("gamma", self.gamma)?;
        Ok(())
    }

    /// Whether this is the Brune shape, computed by the Brune functions
    /// ([`brune_magnitude`], [`brune_gradient`],
    /// [`finite_bandwidth_correction`]) to keep their exact values.
    #[must_use]
    pub fn is_brune(&self) -> bool {
        *self == Self::BRUNE
    }

    /// `(1/γ) ln(1 + (f/fc)^(γn))` and `(f/fc)^(γn) / (1 + (f/fc)^(γn))`,
    /// without forming `f/fc`, `γn` or the power (no overflow).
    fn log_terms(&self, f: f64, fc: f64) -> (f64, f64) {
        let ln_x = f.ln() - fc.ln();
        let l = self.gamma * (self.n * ln_x);
        if l > 0.0 {
            let e = (-l).exp();
            (self.n * ln_x + e.ln_1p() / self.gamma, 1.0 / (1.0 + e))
        } else {
            let e = l.exp();
            (e.ln_1p() / self.gamma, e / (1.0 + e))
        }
    }

    /// The spectrum with whole-path attenuation in moment magnitude units,
    /// `Mw - (2/3)(1/γ) log10(1 + (f/fc)^(γn)) - (2/3) π f t* log10(e)`
    /// ([`brune_magnitude`] for the Brune shape).
    #[must_use]
    pub fn magnitude(&self, f: f64, mw: f64, fc: f64, t_star: f64) -> f64 {
        if self.is_brune() {
            return brune_magnitude(f, mw, fc, t_star);
        }
        let (ln_term, _) = self.log_terms(f, fc);
        mw - (2.0 / 3.0) * ln_term / LN_10 - (2.0 / 3.0) * LOG10_E * PI * f * t_star
    }

    /// Partial derivatives of [`Shape::magnitude`] by `(Mw, fc, t*)`.
    #[must_use]
    pub fn gradient(&self, f: f64, fc: f64) -> [f64; 3] {
        if self.is_brune() {
            return brune_gradient(f, fc);
        }
        let (_, share) = self.log_terms(f, fc);
        [
            1.0,
            (2.0 / 3.0) / LN_10 * self.n * share / fc,
            -(2.0 / 3.0) * LOG10_E * PI * f,
        ]
    }

    /// Second derivative of [`Shape::magnitude`] by `ln fc`.
    #[must_use]
    pub(crate) fn curvature(&self, f: f64, fc: f64) -> f64 {
        let (_, share) = self.log_terms(f, fc);
        // In this order an overflow of γn cannot meet a factor of 0, and the
        // largest γ gives a finite curvature.
        -(2.0 / 3.0) / LN_10 * (share * (1.0 - share)) * self.n * self.n * self.gamma
    }

    /// The fraction of the shape's radiated energy (the integral of its
    /// squared velocity spectrum, `∫ (f Ω(f))² df`) below `fmax` (Hz) for
    /// corner frequency `fc` (Hz). With `t = (fmax/fc)^(γn)` it is the
    /// regularized incomplete beta function `I_z(a, b)` at
    /// `z = t / (1 + t)`, `a = 3/(γn)`, `b = (2n - 3)/(γn)`; for Brune
    /// [`finite_bandwidth_correction`]. NaN for `n <= 1.5`, where the
    /// energy of the whole spectrum is infinite, and for corners too
    /// gradual to evaluate (`γ` below 2·10⁻⁸). Near `n = 1.5` the
    /// fraction in a finite band tends to 0 and can round to 0 or below.
    #[must_use]
    pub fn energy_fraction(&self, fmax: f64, fc: f64) -> f64 {
        if self.is_brune() {
            return finite_bandwidth_correction(fmax, fc);
        }
        // 2n - 3 is exact near n = 1.5 (and 2 - 3/n does not overflow for
        // large n); γn is never formed.
        let a = 3.0 / self.n / self.gamma;
        let b = if self.n < 2.0 {
            (2.0 * self.n - 3.0) / self.n
        } else {
            2.0 - 3.0 / self.n
        } / self.gamma;
        if b.is_nan() || b <= 0.0 {
            return f64::NAN;
        }
        // ln z and ln(1 - z), z = e^l / (1 + e^l), without overflow: the
        // tail beyond fmax stays in the prefactor when 1 - z underflows.
        let l = self.gamma * (self.n * (fmax.ln() - fc.ln()));
        let (ln_z, ln_zc) = if l > 0.0 {
            let s = (-l).exp().ln_1p();
            (-s, -l - s)
        } else {
            let s = l.exp().ln_1p();
            (l - s, -s)
        };
        incomplete_beta(a, b, ln_z, ln_zc)
    }
}

/// The regularized incomplete beta function `I_z(a, b)` from `ln z` and
/// `ln(1 - z)` (for accuracy when either is near 0): the continued
/// fraction of DLMF (2010, eq. 8.17.22) on the side of `z` where it
/// converges quickly, `I_z(a, b) = 1 - I_(1-z)(b, a)` above
/// `(a + 1) / (a + b + 2)`. NaN for NaN arguments and for `a + b` above
/// 10⁸, where the fraction needs more than its 1000 terms and
/// `ln B(a, b)` cancels (for the energy fraction `a + b = 2/γ`).
fn incomplete_beta(a: f64, b: f64, ln_z: f64, ln_zc: f64) -> f64 {
    if ln_z.is_nan() || ln_zc.is_nan() || a + b > 1e8 || (a + b).is_nan() {
        return f64::NAN;
    }
    if ln_z.exp() > (a + 1.0) / (a + b + 2.0) {
        1.0 - beta_fraction(b, a, ln_zc, ln_z)
    } else {
        beta_fraction(a, b, ln_z, ln_zc)
    }
}

/// `I_x(a, b)` by the continued fraction of DLMF (2010, eq. 8.17.22),
/// evaluated by the modified Lentz method, for `x = exp(ln_x)` at most
/// `(a + 1) / (a + b + 2)` and `ln_y = ln(1 - x)`. NaN where it has not
/// converged in 1000 terms (only near `x = a / (a + b)` for `a + b` near
/// 10⁸).
fn beta_fraction(a: f64, b: f64, ln_x: f64, ln_y: f64) -> f64 {
    let ln_beta = libm::lgamma(a) + libm::lgamma(b) - libm::lgamma(a + b);
    let front = (a * ln_x + b * ln_y - ln_beta).exp() / a;
    if front == 0.0 {
        return 0.0;
    }
    let x = ln_x.exp();
    // 1 / (1 + d1 / (1 + d2 / (1 + ...))), d_(2m+1) and d_(2m) of DLMF
    // 8.17.22; the first denominator is positive for x in range.
    let tiny = 1e-300;
    let (mut c, mut d) = (1.0, 1.0 / (1.0 - (a + b) * x / (a + 1.0)).max(tiny));
    let mut h = d;
    for m in 1..=1000 {
        let m = f64::from(m);
        let even = m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
        let odd = -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
        for coeff in [even, odd] {
            d = 1.0 + coeff * d;
            d = if d.abs() < tiny { tiny } else { d };
            c = 1.0 + coeff / c;
            c = if c.abs() < tiny { tiny } else { c };
            d = 1.0 / d;
            h *= d * c;
        }
        if (d * c - 1.0).abs() < 1e-15 {
            return front * h;
        }
    }
    f64::NAN
}

/// Source radius (m) of a circular source with corner frequency `fc`
/// (Hz): `a = k β / fc`, with `β` the S velocity at the source (m/s) and
/// `k` the model constant (Brune 1970: 0.3724 = 2.34 / 2π for S waves;
/// Madariaga 1976: 0.32 for P, 0.21 for S; Kaneko & Shearer 2014: 0.38 for
/// P, 0.26 for S, at a rupture speed of 0.9 β).
#[must_use]
pub fn source_radius(fc: f64, beta: f64, k: f64) -> f64 {
    k * beta / fc
}

/// Static stress drop (Pa) of a circular crack of radius `radius` (m) and
/// moment `m0` (N·m), Eshelby (1957): `Δσ = (7/16) M0 / a³`.
#[must_use]
pub fn static_stress_drop(m0: f64, radius: f64) -> f64 {
    7.0 / 16.0 * m0 / radius.powi(3)
}

/// Quality factor of a path with travel time `travel_time` (s) and
/// attenuation `t_star` (s): `Q = T / t*` (infinite for `t* = 0`).
#[must_use]
pub fn quality_factor(travel_time: f64, t_star: f64) -> f64 {
    if t_star == 0.0 {
        f64::INFINITY
    } else {
        travel_time / t_star
    }
}

/// Apparent stress (Pa), Wyss & Brune (1968): `σa = μ Er / M0`, with `μ`
/// the rigidity at the source (Pa), `er` the radiated energy (J) and `m0`
/// the moment (N·m).
#[must_use]
pub fn apparent_stress(mu: f64, er: f64, m0: f64) -> f64 {
    mu * er / m0
}

/// The fraction of a Brune spectrum's energy below `fmax` (Hz) for corner
/// frequency `fc` (Hz), Di Bona & Rovelli (1988, eq. 13), Ide & Beroza
/// (2001, eq. 5): `R = (2/π) (arctan(x) - x / (1 + x²))`, `x = fmax / fc`.
/// Dividing a band-limited energy by `R` restores the whole spectrum's.
#[must_use]
pub fn finite_bandwidth_correction(fmax: f64, fc: f64) -> f64 {
    let x = fmax / fc;
    2.0 / PI * (x.atan() - x / (1.0 + x * x))
}

/// Body-wave radiation pattern of a double couple (Aki & Richards 2002,
/// eqs. 4.89-4.91; as in Lay & Wallace 1995, p. 340, and SourceSpec):
/// `strike`, `dip`, `rake`, the `takeoff` angle (from the downward
/// vertical) and the station `azimuth` in degrees. Returns the absolute
/// values for `[P, SV, SH, S]`, `S = sqrt(SV² + SH²)`.
#[must_use]
pub fn radiation_pattern(strike: f64, dip: f64, rake: f64, takeoff: f64, azimuth: f64) -> [f64; 4] {
    let (d, l, i) = (dip.to_radians(), rake.to_radians(), takeoff.to_radians());
    let phi = (azimuth - strike).to_radians();
    let (sl, cl, sd, cd) = (l.sin(), l.cos(), d.sin(), d.cos());
    let (si, ci) = (i.sin(), i.cos());
    let (s2d, c2d, s2i, c2i) = (
        (2.0 * d).sin(),
        (2.0 * d).cos(),
        (2.0 * i).sin(),
        (2.0 * i).cos(),
    );
    let (sp, cp, s2p, c2p) = (phi.sin(), phi.cos(), (2.0 * phi).sin(), (2.0 * phi).cos());
    let p = cl * sd * si * si * s2p - cl * cd * s2i * cp
        + sl * s2d * (ci * ci - si * si * sp * sp)
        + sl * c2d * s2i * sp;
    let sv = sl * c2d * c2i * sp - cl * cd * c2i * cp + 0.5 * cl * sd * s2i * s2p
        - 0.5 * sl * s2d * s2i * (1.0 + sp * sp);
    let sh =
        cl * cd * ci * sp + cl * sd * si * c2p + sl * c2d * ci * cp - 0.5 * sl * s2d * si * s2p;
    [p.abs(), sv.abs(), sh.abs(), sv.hypot(sh)]
}

/// Geometric spreading models: the factor `G` (m) that multiplies a
/// displacement spectrum to correct it for the distance travelled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Spreading {
    /// `G = r^n` (r hypocentral distance, m): `n = 1` for body waves in a
    /// homogeneous medium.
    PowerLaw {
        /// The exponent `n`.
        exponent: f64,
    },
    /// Boatwright et al. (2002, eq. 8), the amplitude spreading `r^-γ` of
    /// their regional wavefield, as the factor that multiplies the
    /// spectrum (as SourceSpec's code; its docstring's "square root of
    /// eq. 8" is not applied): `r` up to `cutoff` (m), beyond it
    /// `r0 (r / r0)^γ(f)` with `γ = 0.5` up to 0.2 Hz, `0.5 + 2 log10(5 f)`
    /// up to 0.25 Hz and `0.7` from 0.25 Hz.
    Boatwright {
        /// The cutoff distance `r0` (m).
        cutoff: f64,
    },
}

impl Spreading {
    /// The factor `G` (m) at hypocentral distance `r` (m) and frequency
    /// `f` (Hz).
    #[must_use]
    pub fn factor(&self, r: f64, f: f64) -> f64 {
        match *self {
            Self::PowerLaw { exponent } => r.powf(exponent),
            Self::Boatwright { cutoff } => {
                if r <= cutoff {
                    return r;
                }
                let gamma = if f >= 0.25 {
                    0.7
                } else if f > 0.2 {
                    0.5 + 2.0 * (5.0 * f).log10()
                } else {
                    0.5
                };
                cutoff * (r / cutoff).powf(gamma)
            }
        }
    }
}

/// The factor converting a distance-corrected displacement spectrum
/// (m·s · m) to a moment spectrum (N·m), Aki & Richards (2002, eq. 4.97)
/// with the impedance contrast between source and receiver:
/// `4π (ρs ρr)^½ vs^(5/2) vr^(1/2) / (F R)`, with `ρs`, `vs` the density
/// and phase velocity at the source, `ρr`, `vr` at the receiver, `F` the
/// free-surface amplification and `R` the radiation pattern coefficient.
#[must_use]
pub fn moment_coefficient(
    source_density: f64,
    source_velocity: f64,
    station_density: f64,
    station_velocity: f64,
    free_surface: f64,
    radiation: f64,
) -> f64 {
    4.0 * PI
        * (source_density * station_density).sqrt()
        * source_velocity.powf(2.5)
        * station_velocity.sqrt()
        / (free_surface * radiation)
}

/// The ratio of the S to the P radiated energy of a double couple,
/// Boatwright & Choy (1986, eqs. 8 and 15).
pub const S_TO_P_ENERGY: f64 = 15.6;

/// Energy of an ω² (Brune) displacement spectrum: the integral over all
/// frequencies of the squared velocity spectrum,
/// `∫ (2π f Ω0 / (1 + (f/fc)²))² df = π³ Ω0² fc³`, for the closed-form
/// check of the numerical integration.
#[must_use]
pub fn brune_velocity_integral(omega0: f64, fc: f64) -> f64 {
    PI.powi(3) * omega0 * omega0 * fc.powi(3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use proptest::prelude::*;

    #[test]
    fn magnitude_conversions() {
        assert_relative_eq!(moment_magnitude(10f64.powf(9.1)), 0.0, epsilon = 1e-12);
        assert_relative_eq!(moment_magnitude(1.26e17), 5.333, epsilon = 1e-3);
        assert!(moment_magnitude(0.0).is_nan());
        assert!(moment_magnitude(f64::NAN).is_nan());
        assert!(energy_magnitude(-1.0).is_nan());
        assert_relative_eq!(
            energy_magnitude(10f64.powf(4.4 + 1.5 * 3.0)),
            3.0,
            epsilon = 1e-12
        );
    }

    #[test]
    fn brune_limits_and_gradient() {
        // Low frequencies: the plateau; at fc: 2/3 log10(2) below it.
        assert_relative_eq!(brune_magnitude(1e-9, 3.0, 5.0, 0.0), 3.0, epsilon = 1e-12);
        assert_relative_eq!(
            brune_magnitude(5.0, 3.0, 5.0, 0.0),
            3.0 - 2.0 / 3.0 * 2f64.log10(),
            epsilon = 1e-12
        );
        // High frequencies: a slope of -4/3 in log-log (f^-2 in moment).
        let (a, b) = (
            brune_magnitude(1e3, 3.0, 1.0, 0.0),
            brune_magnitude(1e4, 3.0, 1.0, 0.0),
        );
        assert_relative_eq!(b - a, -4.0 / 3.0, epsilon = 1e-6);
        // The gradient matches finite differences.
        let (f, mw, fc, ts) = (3.0, 2.0, 4.0, 0.02);
        let g = brune_gradient(f, fc);
        let h = 1e-6;
        let d_fc =
            (brune_magnitude(f, mw, fc + h, ts) - brune_magnitude(f, mw, fc - h, ts)) / (2.0 * h);
        let d_ts =
            (brune_magnitude(f, mw, fc, ts + h) - brune_magnitude(f, mw, fc, ts - h)) / (2.0 * h);
        assert_relative_eq!(g[1], d_fc, epsilon = 1e-8);
        assert_relative_eq!(g[2], d_ts, epsilon = 1e-8);
    }

    /// The trapezoid integral of `(x Ω(x))²` over `x = f/fc` in
    /// `[0, xmax]`, on a log grid from 1e-6 with `n` points per decade.
    fn numeric_energy(s: Shape, xmax: f64, per_decade: usize) -> f64 {
        let decades = xmax.log10() + 6.0;
        let m = (decades * per_decade as f64).ceil() as usize;
        let xs: Vec<f64> = (0..=m)
            .map(|k| 10f64.powf(-6.0 + decades * k as f64 / m as f64))
            .collect();
        let v = |x: f64| (x * 10f64.powf(1.5 * s.magnitude(x, 0.0, 1.0, 0.0))).powi(2);
        xs.windows(2)
            .map(|w| 0.5 * (v(w[0]) + v(w[1])) * (w[1] - w[0]))
            .sum()
    }

    #[test]
    fn shapes_at_the_corner_and_asymptotes() {
        for s in [
            Shape::BRUNE,
            Shape::BOATWRIGHT,
            Shape { n: 3.0, gamma: 1.0 },
            Shape { n: 1.7, gamma: 0.5 },
            Shape { n: 2.5, gamma: 4.0 },
        ] {
            // At fc: Ω0 / 2^(1/γ), (2/3) log10(2) / γ below the plateau.
            assert_relative_eq!(
                s.magnitude(5.0, 3.0, 5.0, 0.0),
                3.0 - 2.0 / 3.0 * 2f64.log10() / s.gamma,
                epsilon = 1e-12
            );
            // Low frequencies: the plateau; high: f^-n, (2/3) n per decade.
            assert_relative_eq!(s.magnitude(1e-20, 3.0, 5.0, 0.0), 3.0, epsilon = 1e-12);
            let slope = s.magnitude(1e41, 3.0, 1.0, 0.0) - s.magnitude(1e40, 3.0, 1.0, 0.0);
            assert_relative_eq!(slope, -2.0 / 3.0 * s.n, epsilon = 1e-9);
            // No overflow far above the corner (Brune's x² overflows as it
            // always has): f / fc = 1e310 is 310 n / 1.5 below the plateau.
            if !s.is_brune() {
                assert_relative_eq!(
                    s.magnitude(1e300, 3.0, 1e-10, 0.0),
                    3.0 - 2.0 / 3.0 * s.n * 310.0,
                    max_relative = 1e-12
                );
            }
            // Attenuation is the same term for every shape.
            assert_relative_eq!(
                s.magnitude(2.0, 3.0, 1e30, 0.1),
                3.0 - 2.0 / 3.0 * PI * 2.0 * 0.1 * LOG10_E,
                epsilon = 1e-12
            );
            // The gradient matches finite differences.
            let (f, mw, fc, ts) = (3.0, 2.0, 4.0, 0.02);
            let g = s.gradient(f, fc);
            let h = 1e-6;
            let d_fc =
                (s.magnitude(f, mw, fc + h, ts) - s.magnitude(f, mw, fc - h, ts)) / (2.0 * h);
            let d_ts =
                (s.magnitude(f, mw, fc, ts + h) - s.magnitude(f, mw, fc, ts - h)) / (2.0 * h);
            assert_relative_eq!(g[1], d_fc, epsilon = 1e-8);
            assert_relative_eq!(g[2], d_ts, epsilon = 1e-8);
            assert_eq!(g[0], 1.0);
            let by_ln = |v: f64| v * s.gradient(f, v)[1];
            let second = (by_ln(fc * h.exp()) - by_ln(fc / h.exp())) / (2.0 * h);
            assert_relative_eq!(s.curvature(f, fc), second, epsilon = 1e-8);
        }
        assert_eq!(Shape::default(), Shape::BRUNE);
        assert!(!Shape::BOATWRIGHT.is_brune());
        // Extreme corner sharpness: a step at fc, the corner itself still
        // Ω0 / 2^(1/γ) = Ω0.
        let step = Shape {
            n: 2.0,
            gamma: 1e308,
        };
        assert_relative_eq!(step.magnitude(1.0, 3.0, 1.0, 0.0), 3.0, epsilon = 1e-12);
        assert_relative_eq!(
            step.magnitude(10.0, 3.0, 1.0, 0.0),
            3.0 - 4.0 / 3.0,
            epsilon = 1e-12
        );
        // Its curvature is finite although 9 γ / 4 is not, and 0 off fc.
        let step = Shape { n: 3.0, ..step };
        assert_relative_eq!(
            step.curvature(1.0, 1.0),
            -1.5e308 / LN_10,
            max_relative = 1e-12
        );
        assert_eq!(step.curvature(10.0, 1.0), 0.0);
    }

    #[test]
    fn energy_fractions_are_the_integrals() {
        // The general formula reproduces Brune's closed form, which the
        // Brune shape uses as it is.
        let general = |s: Shape, x: f64| {
            let gn = s.gamma * s.n;
            let t = x.powf(gn);
            incomplete_beta(
                3.0 / gn,
                (2.0 * s.n - 3.0) / gn,
                (t / (1.0 + t)).ln(),
                (1.0 / (1.0 + t)).ln(),
            )
        };
        for x in [1e-3, 0.1, 0.5, 1.0, 2.0, 10.0, 1e4] {
            assert_relative_eq!(
                general(Shape::BRUNE, x),
                finite_bandwidth_correction(x, 1.0),
                max_relative = 1e-12
            );
            assert_eq!(
                Shape::BRUNE.energy_fraction(x, 1.0),
                finite_bandwidth_correction(x, 1.0)
            );
        }
        // Boatwright: ∫ x² / (1 + x⁴) dx = π / (2√2) over all x; fractions
        // match the numerical integral of the shape.
        let total = numeric_energy(Shape::BOATWRIGHT, 1e6, 4000);
        assert_relative_eq!(total, PI / (2.0 * 2f64.sqrt()), max_relative = 1e-6);
        for s in [
            Shape::BOATWRIGHT,
            Shape { n: 3.0, gamma: 1.0 },
            Shape { n: 2.5, gamma: 0.7 },
        ] {
            let total = numeric_energy(s, 1e6, 4000);
            for x in [0.3, 1.0, 3.0, 20.0] {
                assert_relative_eq!(
                    s.energy_fraction(x, 1.0),
                    numeric_energy(s, x, 4000) / total,
                    max_relative = 1e-5
                );
            }
            assert_eq!(s.energy_fraction(0.0, 1.0), 0.0);
            assert_eq!(s.energy_fraction(f64::INFINITY, 1.0), 1.0);
            assert!(s.energy_fraction(f64::NAN, 1.0).is_nan());
        }
        // n <= 1.5: the whole spectrum's energy is infinite.
        assert!(
            Shape { n: 1.5, gamma: 2.0 }
                .energy_fraction(3.0, 1.0)
                .is_nan()
        );
        // The continued fraction converges at its slowest point,
        // z = a / (a + b), for a + b = 4e6 (γ = 5e-7), not for 4e10.
        let (a, b, lz, lzc) = (3e6, 1e6, 0.75f64.ln(), 0.25f64.ln());
        assert!((0.0..=1.0).contains(&incomplete_beta(a, b, lz, lzc)));
        assert!(incomplete_beta(1e4 * a, 1e4 * b, lz, lzc).is_nan());
        // Found in review: z and 1 - z both on the far side of the switch
        // point after rounding recursed without end.
        let r = Shape { n: 1.8, gamma: 2.0 }.energy_fraction(1.133773469791645, 1.0);
        assert!(r > 0.0 && r < 1.0, "{r}");
        // Sharp corners: (fmax/fc)^(γn) overflows, the tail beyond fmax
        // does not vanish. Near a step (γ = 1000) the fraction is that of
        // Ω0 below fc and Ω0 (f/fc)^-n above: (1/3 + (1 - x^(3-2n))/(2n - 3))
        // / (1/3 + 1/(2n - 3)).
        for (n, x) in [(2.0, 2.0), (1.6, 120.0), (1.501, 120.0)] {
            let step = (1.0 / 3.0 + (1.0 - f64::powf(x, 3.0 - 2.0 * n)) / (2.0 * n - 3.0))
                / (1.0 / 3.0 + 1.0 / (2.0 * n - 3.0));
            let r = Shape { n, gamma: 1000.0 }.energy_fraction(x, 1.0);
            assert_relative_eq!(r, step, max_relative = 1e-2);
        }
        // Found by fuzzing: 2n overflowed for the largest n.
        let r = Shape {
            n: f64::MAX,
            gamma: 0.8,
        }
        .energy_fraction(0.5, 1.0);
        assert!((0.0..1.0).contains(&r), "{r}");
        // Just above n = 1.5 the band holds a vanishing share: 0 or a tiny
        // number, never NaN or above 1.
        let r = Shape {
            n: 1.500_000_000_000_000_2,
            gamma: 2.0,
        }
        .energy_fraction(120.0, 1.0);
        assert!((-1e-12..1e-9).contains(&r), "{r}");
    }

    #[test]
    fn derived_quantities() {
        assert_relative_eq!(source_radius(2.0, 3500.0, 0.3724), 651.7, epsilon = 1e-9);
        assert_relative_eq!(static_stress_drop(1e15, 100.0), 7.0 / 16.0 * 1e9);
        assert!(quality_factor(10.0, 0.0).is_infinite());
        assert_relative_eq!(quality_factor(10.0, 0.02), 500.0);
        assert_relative_eq!(apparent_stress(3e10, 1e10, 1e15), 3e5);
        // R tends to 1 for fmax >> fc and is 1/2 - 1/π at fmax = fc.
        assert_relative_eq!(finite_bandwidth_correction(1e9, 1.0), 1.0, epsilon = 1e-8);
        assert_relative_eq!(
            finite_bandwidth_correction(1.0, 1.0),
            0.5 - 1.0 / PI,
            epsilon = 1e-12
        );
    }

    #[test]
    fn radiation_pattern_of_a_vertical_strike_slip() {
        // Vertical strike-slip, horizontal ray: P is |sin 2φ|, SH |cos 2φ|.
        let r = radiation_pattern(0.0, 90.0, 0.0, 90.0, 45.0);
        assert_relative_eq!(r[0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(r[2], 0.0, epsilon = 1e-12);
        let r = radiation_pattern(0.0, 90.0, 0.0, 90.0, 0.0);
        assert_relative_eq!(r[0], 0.0, epsilon = 1e-12);
        assert_relative_eq!(r[3], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn spreading() {
        let p = Spreading::PowerLaw { exponent: 1.0 };
        assert_relative_eq!(p.factor(1e4, 3.0), 1e4);
        let b = Spreading::Boatwright { cutoff: 5e4 };
        assert_relative_eq!(b.factor(1e4, 3.0), 1e4);
        assert_relative_eq!(b.factor(2e5, 1.0), 5e4 * 4f64.powf(0.7));
        assert_relative_eq!(b.factor(2e5, 0.1), 5e4 * 2.0);
        assert_relative_eq!(
            b.factor(2e5, 0.22),
            5e4 * 4f64.powf(0.5 + 2.0 * 1.1f64.log10())
        );
        assert_relative_eq!(b.factor(2e5, 0.25), 5e4 * 4f64.powf(0.7));
    }

    proptest! {
        #[test]
        fn mw_m0_round_trip(mw in -3.0f64..10.0) {
            prop_assert!((moment_magnitude(seismic_moment(mw)) - mw).abs() < 1e-12);
        }

        #[test]
        fn brune_is_decreasing(f in 0.01f64..100.0, df in 0.001f64..10.0,
                               fc in 0.1f64..50.0, ts in 0.0f64..0.2) {
            prop_assert!(brune_magnitude(f + df, 2.0, fc, ts) < brune_magnitude(f, 2.0, fc, ts));
        }

        #[test]
        fn brune_shape_is_bit_identical(f in 0.0f64..1e3, mw in -2.0f64..8.0,
                                        fc in 0.01f64..100.0, ts in 0.0f64..0.3) {
            let s = Shape { n: 2.0, gamma: 1.0 };
            prop_assert_eq!(s.magnitude(f, mw, fc, ts).to_bits(),
                            brune_magnitude(f, mw, fc, ts).to_bits());
            prop_assert_eq!(s.gradient(f, fc), brune_gradient(f, fc));
            prop_assert_eq!(s.energy_fraction(f, fc).to_bits(),
                            finite_bandwidth_correction(f, fc).to_bits());
        }

        #[test]
        fn shapes_decrease_and_fractions_grow(f in 0.01f64..100.0, df in 0.001f64..10.0,
                                              fc in 0.1f64..50.0, n in 1.6f64..4.0,
                                              gamma in 0.3f64..5.0) {
            let s = Shape { n, gamma };
            prop_assert!(s.magnitude(f + df, 2.0, fc, 0.0) <= s.magnitude(f, 2.0, fc, 0.0));
            let (a, b) = (s.energy_fraction(f, fc), s.energy_fraction(f + df, fc));
            prop_assert!((0.0..=1.0).contains(&a) && a <= b + 1e-12, "{a} {b}");
        }

        #[test]
        fn radiation_bounded(s in 0.0f64..360.0, d in 0.0f64..90.0, r in -180.0f64..180.0,
                             i in 0.0f64..180.0, a in 0.0f64..360.0) {
            let rp = radiation_pattern(s, d, r, i, a);
            for v in rp {
                prop_assert!((0.0..=1.0 + 1e-12).contains(&v));
            }
        }
    }
}
