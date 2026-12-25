//! The source model and the quantities derived from it, in SI base units:
//! seismic moment (N·m), corner frequency (Hz), t* (s), distances (m),
//! velocities (m/s), densities (kg/m³), energy (J), stresses (Pa).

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

/// Second derivative of [`brune_magnitude`] by `ln fc`.
#[must_use]
pub(crate) fn brune_curvature(f: f64, fc: f64) -> f64 {
    // (from logarithms: no overflow of the square)
    let l = 2.0 * (f.ln() - fc.ln());
    let share = if l > 0.0 {
        1.0 / (1.0 + (-l).exp())
    } else {
        let e = l.exp();
        e / (1.0 + e)
    };
    -(2.0 / 3.0) / LN_10 * (share * (1.0 - share)) * 4.0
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
        for f in [1.0, 4.0, 30.0] {
            let by_ln = |v: f64| v * brune_gradient(f, v)[1];
            let second = (by_ln(fc * h.exp()) - by_ln(fc / h.exp())) / (2.0 * h);
            assert_relative_eq!(brune_curvature(f, fc), second, epsilon = 1e-8);
        }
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
        fn radiation_bounded(s in 0.0f64..360.0, d in 0.0f64..90.0, r in -180.0f64..180.0,
                             i in 0.0f64..180.0, a in 0.0f64..360.0) {
            let rp = radiation_pattern(s, d, r, i, a);
            for v in rp {
                prop_assert!((0.0..=1.0 + 1e-12).contains(&v));
            }
        }
    }
}
