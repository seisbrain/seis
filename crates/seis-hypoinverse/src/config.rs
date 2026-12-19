//! Control parameters of a location run.
//!
//! The names in parentheses are the Hypoinverse commands that set each
//! parameter. [`Config::default`] gives the values seis uses (the command
//! file of the seis reference wrapper); [`Config::hypoinverse`] gives the
//! built-in defaults of Hypoinverse 1.41 (`hybda.for`).

use crate::error::HypoError;
use seis_check::{CheckError, each, finite, nonnegative, positive, require, within};
use seis_core::units::in_m;

/// Cosine-taper distance weighting (DIS, DI1).
///
/// With `d2` the distance to the second closest weighted station (but at
/// least `cutoff`), readings closer than `factor1 * d2` keep full weight,
/// readings beyond `factor2 * d2` get none, and the weight is tapered by a
/// half cosine in between.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DistanceWeighting {
    /// First iteration at which the weighting is applied.
    pub start_iteration: i64,
    /// Minimum distance (km) used as the scale distance.
    pub cutoff: f64,
    /// Start of the taper as a multiple of the scale distance.
    pub factor1: f64,
    /// End of the taper as a multiple of the scale distance.
    pub factor2: f64,
}

/// Cosine-taper residual weighting (RMS).
///
/// With `s` the weighted RMS residual (but at least `cutoff`), residuals
/// smaller than `factor1 * s` keep full weight, residuals larger than
/// `factor2 * s` get none, and the weight is tapered in between.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidualWeighting {
    /// First iteration at which the weighting is applied.
    pub start_iteration: i64,
    /// Minimum RMS (s) used as the scale.
    pub cutoff: f64,
    /// Start of the taper as a multiple of the RMS.
    pub factor1: f64,
    /// End of the taper as a multiple of the RMS.
    pub factor2: f64,
}

/// Iteration and damping controls (DAM).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Damping {
    /// Keep the depth fixed until the epicentral adjustment is below this (km).
    pub dxfix: f64,
    /// Damp depth adjustments larger than this (km).
    pub dzmax: f64,
    /// Fraction of the depth to move up instead of going into the air.
    pub dzair: f64,
    /// Damping factor applied to every adjustment.
    pub damp: f64,
    /// Smallest singular value used in the inversion, of the weighted
    /// derivative matrix (an origin-time column with no unit, spatial
    /// columns in s/km).
    pub eigtol: f64,
    /// Move back if the RMS increases by more than this (s)...
    pub rback: f64,
    /// ...by this fraction of the last step.
    pub bacfac: f64,
    /// Largest allowed hypocentral step (km).
    pub dxmax: f64,
    /// Stop iterating if the second closest station is farther than this (km).
    pub d2far: f64,
}

/// All control parameters of a location run.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Trial depths in km (ZTR), model depths (see
    /// [`crate::Location::model_depth`]) not above the model top. Hypoinverse
    /// 1.41 has one; with several (at most [`MAX_TRIAL_DEPTHS`]), each
    /// free-depth event without its own trial depth is located from each,
    /// and the best is kept: located first, then too few readings, then
    /// failures, ties by smallest RMS. Events with a fixed depth use only
    /// the first. A free depth within 0.2 km of a layer top, an event's own
    /// trial depth included, starts 0.5 km below it; if the layer there is
    /// thinner than 1 km, below the next top (not in legacy mode).
    pub trial_depths: Vec<f64>,
    /// Hold the depth fixed at the trial depth for all events (ZTR flag).
    /// Needs a single trial depth.
    pub fix_depth: bool,
    /// Minimum number of weighted readings for a reported location (MIN),
    /// at least 4.
    pub min_stations: i64,
    /// Assumed reading and timing error in s (ERR).
    pub reading_error: f64,
    /// Weight of the RMS in the error estimate (ERC).
    pub rms_error_factor: f64,
    /// Iteration limit (CON), at most [`MAX_ITERATIONS`]. Past it,
    /// iteration stops once the RMS is within `damping.rback` of its
    /// minimum; a guard stops it 100 iterations later.
    pub max_iterations: i64,
    /// Stop when the hypocentral adjustment is smaller than this, km (CON).
    pub min_adjustment: f64,
    /// Stop when the RMS changes by less than this, s (CON).
    pub min_rms_change: f64,
    /// Iteration and damping controls (DAM).
    pub damping: Damping,
    /// Main distance weighting (DIS).
    pub distance_weighting: DistanceWeighting,
    /// Distance weighting of the first iterations (DI1).
    pub initial_distance_weighting: DistanceWeighting,
    /// Residual weighting (RMS).
    pub residual_weighting: ResidualWeighting,
    /// Drop distance and residual weighting when fewer than 4 weighted
    /// readings would remain, instead of abandoning the event (JUN).
    pub keep_weak_events: bool,
    /// Factor applied to all S weights (SWT).
    pub s_weight: f64,
    /// Weights of the reading weight codes 0-3 (WET). Codes 4-9 get none.
    pub code_weights: [f64; 4],
    /// Lowest station elevation (m) used for the depth datum (GEO).
    pub min_datum_elevation: f64,
    /// Reproduce Hypoinverse 1.41 where the rewrite deliberately differs
    /// (see `PORTING.md`): calculated travel times truncated to 0.01 s,
    /// integer azimuths, station coordinates rounded to 0.01 minute, the
    /// depth datum rounded to whole metres, and the travel-time bugs of
    /// [`crate::VelocityModel::legacy_ray`].
    pub legacy_hypoinverse141: bool,
}

/// Deepest trial depth (km), per call or per event.
pub const MAX_DEPTH: f64 = 1000.0;

/// Largest number of [`Config::trial_depths`].
pub const MAX_TRIAL_DEPTHS: usize = 100;

/// Largest [`Config::max_iterations`].
pub const MAX_ITERATIONS: i64 = 10_000;

impl Config {
    /// The built-in defaults of Hypoinverse 1.41 (`hybda.for`).
    pub fn hypoinverse() -> Self {
        Self {
            trial_depths: vec![7.0],
            fix_depth: false,
            min_stations: 4,
            reading_error: 0.15,
            rms_error_factor: 1.0,
            max_iterations: 20,
            min_adjustment: 0.04,
            min_rms_change: 0.001,
            damping: Damping {
                dxfix: 7.0,
                dzmax: 30.0,
                dzair: 0.5,
                damp: 0.9,
                eigtol: 0.012,
                rback: 0.02,
                bacfac: 0.6,
                dxmax: 50.0,
                d2far: 250.0,
            },
            distance_weighting: DistanceWeighting {
                start_iteration: 4,
                cutoff: 50.0,
                factor1: 1.0,
                factor2: 3.0,
            },
            initial_distance_weighting: DistanceWeighting {
                start_iteration: 100,
                cutoff: 50.0,
                factor1: 3.0,
                factor2: 6.0,
            },
            residual_weighting: ResidualWeighting {
                start_iteration: 4,
                cutoff: 0.16,
                factor1: 1.5,
                factor2: 3.0,
            },
            keep_weak_events: false,
            s_weight: 1.0,
            code_weights: [1.0, 0.75, 0.5, 0.25],
            min_datum_elevation: -120.0,
            legacy_hypoinverse141: false,
        }
    }

    /// Check that every parameter is usable.
    pub fn validate(&self) -> Result<(), HypoError> {
        let depths = &self.trial_depths;
        within(
            "the number of trial depths",
            depths.len(),
            1,
            MAX_TRIAL_DEPTHS,
        )?;
        if let Some((i, &z)) = depths
            .iter()
            .enumerate()
            .find(|(_, z)| !(z.is_finite() && **z <= MAX_DEPTH))
        {
            let rule = format!("must be finite and at most {} m", in_m(MAX_DEPTH));
            let e = CheckError::value("trial_depths", rule);
            return Err(e.at(i).got(in_m(z)).into());
        }
        if self.fix_depth && depths.len() > 1 {
            let e = CheckError::value("trial_depths", "must be a single depth to fix it");
            return Err(e.got(format!("{} depths", depths.len())).into());
        }
        require(
            "min_stations",
            self.min_stations,
            self.min_stations >= 4,
            "must be 4 or more",
        )?;
        within("max_iterations", self.max_iterations, 0, MAX_ITERATIONS)?;
        for (name, start) in [
            (
                "distance_weighting",
                self.distance_weighting.start_iteration,
            ),
            (
                "initial_distance_weighting",
                self.initial_distance_weighting.start_iteration,
            ),
            (
                "residual_weighting",
                self.residual_weighting.start_iteration,
            ),
        ] {
            let name = format!("{name}.start_iteration");
            require(&name, start, start >= 0, "must not be negative")?;
        }
        for (name, v) in [
            ("reading_error", self.reading_error),
            ("min_rms_change", self.min_rms_change),
            ("damping.damp", self.damping.damp),
        ] {
            positive(name, v)?;
        }
        // (Lengths are km here, and m in the messages.)
        for (name, km) in [
            ("min_adjustment", self.min_adjustment),
            ("damping.dzmax", self.damping.dzmax),
            ("damping.dxmax", self.damping.dxmax),
            ("damping.d2far", self.damping.d2far),
        ] {
            let ok = km.is_finite() && km > 0.0;
            require(name, in_m(km), ok, "must be finite and positive")?;
        }
        let dxfix = self.damping.dxfix;
        let ok = dxfix.is_finite() && dxfix >= 0.0;
        let rule = "must be finite and not negative";
        require("damping.dxfix", in_m(dxfix), ok, rule)?;
        for (name, v) in [
            ("rms_error_factor", self.rms_error_factor),
            ("damping.eigtol", self.damping.eigtol),
            ("damping.rback", self.damping.rback),
            ("s_weight", self.s_weight),
        ] {
            nonnegative(name, v)?;
        }
        for (name, v) in [
            ("damping.dzair", self.damping.dzair),
            ("damping.bacfac", self.damping.bacfac),
        ] {
            within(name, v, 0.0, 1.0)?;
        }
        each("code_weights", &self.code_weights, rule, |w| {
            w.is_finite() && *w >= 0.0
        })?;
        finite("min_datum_elevation", self.min_datum_elevation)?;
        for (name, w) in [
            ("distance_weighting", &self.distance_weighting),
            (
                "initial_distance_weighting",
                &self.initial_distance_weighting,
            ),
        ] {
            let ok = w.cutoff.is_finite() && w.cutoff >= 0.0;
            require(&format!("{name}.cutoff"), in_m(w.cutoff), ok, rule)?;
            factors(name, w.factor1, w.factor2)?;
        }
        let r = &self.residual_weighting;
        positive("residual_weighting.cutoff", r.cutoff)?;
        factors("residual_weighting", r.factor1, r.factor2)
    }
}

/// Error unless a weighting's factors are finite and increase.
fn factors(name: &str, factor1: f64, factor2: f64) -> Result<(), HypoError> {
    if factor1.is_finite() && factor2.is_finite() && factor2 > factor1 {
        return Ok(());
    }
    let e = CheckError::value(name, "must have finite factors with factor2 > factor1");
    Err(e.got(format!("{factor1} and {factor2}")).into())
}

impl Default for Config {
    /// The parameters of the seis reference wrapper's command file:
    /// Hypoinverse defaults with a 5 km trial depth (ZTR 5 F), a 0.10 s
    /// reading error (ERR .10) and at least 4 readings (MIN 4).
    fn default() -> Self {
        Self {
            trial_depths: vec![5.0],
            reading_error: 0.10,
            ..Self::hypoinverse()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_validate() {
        Config::default().validate().unwrap();
        Config::hypoinverse().validate().unwrap();
        assert_eq!(Config::default().trial_depths, vec![5.0]);
    }

    #[test]
    fn messages_give_lengths_in_metres() {
        let message = |change: fn(&mut Config)| {
            let mut c = Config::default();
            change(&mut c);
            c.validate().unwrap_err().to_string()
        };
        let want = "damping.dxfix: must be finite and not negative, got -1000";
        assert_eq!(message(|c| c.damping.dxfix = -1.0), want);
        let want = "min_adjustment: must be finite and positive, got -40";
        assert_eq!(message(|c| c.min_adjustment = -0.04), want);
        for change in [
            (|c| c.damping.dzmax = 0.0) as fn(&mut Config),
            |c| c.damping.dxmax = f64::NAN,
            |c| c.damping.d2far = f64::INFINITY,
        ] {
            message(change);
        }
        // (A length that only overflows in metres is valid.)
        let mut c = Config::default();
        c.damping.dxmax = 1e306;
        c.validate().unwrap();
    }

    #[test]
    fn rejects_bad_values() {
        let mut c = Config {
            trial_depths: vec![],
            ..Config::default()
        };
        assert!(c.validate().is_err());
        c.trial_depths = vec![f64::NAN];
        assert!(c.validate().is_err());
        // Found by fuzzing: a trial depth of 1e308 located at infinite rms.
        c.trial_depths = vec![f64::MAX];
        assert!(c.validate().is_err());
        c.trial_depths = vec![MAX_DEPTH];
        assert!(c.validate().is_ok());
        c = Config {
            min_stations: 3,
            ..Config::default()
        };
        assert!(c.validate().is_err());
        c = Config::default();
        c.reading_error = 0.0;
        assert!(c.validate().is_err());
        c = Config::default();
        c.s_weight = -1.0;
        assert!(c.validate().is_err());
        c = Config::default();
        c.damping.dzair = 2.0;
        assert!(c.validate().is_err());
        c = Config::default();
        c.code_weights[2] = f64::INFINITY;
        assert!(c.validate().is_err());
        c = Config::default();
        c.min_datum_elevation = f64::NAN;
        assert!(c.validate().is_err());
        c = Config::default();
        c.distance_weighting.cutoff = -1.0;
        assert!(c.validate().is_err());
        c = Config::default();
        c.initial_distance_weighting.factor2 = 1.0;
        assert!(c.validate().is_err());
        c = Config::default();
        c.residual_weighting.cutoff = 0.0;
        assert!(c.validate().is_err());
        c = Config::default();
        c.residual_weighting.factor2 = 1.0;
        assert!(c.validate().is_err());
        for n in [-1, MAX_ITERATIONS + 1, i64::MAX] {
            c = Config::default();
            c.max_iterations = n;
            assert!(c.validate().is_err(), "{n}");
        }
        c = Config::default();
        c.max_iterations = MAX_ITERATIONS;
        assert!(c.validate().is_ok());
        c.residual_weighting.start_iteration = -1;
        assert!(c.validate().is_err());
        c = Config::default();
        c.trial_depths = vec![1.0; MAX_TRIAL_DEPTHS + 1];
        assert!(c.validate().is_err());
        c.trial_depths = vec![1.0, 2.0];
        assert!(c.validate().is_ok());
        c.fix_depth = true;
        assert!(c.validate().is_err());
    }
}
