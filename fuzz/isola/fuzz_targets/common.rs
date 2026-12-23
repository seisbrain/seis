//! Fuzzer bytes as records, elementary seismograms and parameters: mostly
//! ordinary values, now and then NaN, infinities, zeros and extremes.

#![allow(dead_code)]

include!("../../support/bytes.rs");
include!("../../support/special.rs");
include!("../../support/vec.rs");

use seis_isola::{Kind, Mode, Motion, Params};

impl Bytes<'_> {
    pub fn mode(&mut self) -> Mode {
        [
            Mode::Full,
            Mode::Deviatoric,
            Mode::DoubleCouple,
            Mode::Fixed,
        ][self.below(4)]
    }

    pub fn kind(&mut self) -> Kind {
        [
            Kind::None,
            Kind::Exponential,
            Kind::Toeplitz,
            Kind::Nonstationary,
            Kind::Noise,
        ][self.below(5)]
    }

    pub fn option(&mut self, lo: f64, hi: f64) -> Option<f64> {
        if self.bool() {
            Some(self.f64(lo, hi))
        } else {
            None
        }
    }

    /// Parameters of a small run (few samples, replicates and shifts).
    pub fn params(&mut self) -> Params {
        let mode = self.mode();
        let n_mech = self.below(4);
        Params {
            mode,
            mechanism: self.floats(n_mech, -360.0, 360.0),
            motion: if self.bool() {
                Motion::Velocity
            } else {
                Motion::Displacement
            },
            time_shift_min: self.f64(-5.0, 1.0),
            time_shift_max: self.f64(-1.0, 5.0),
            time_shift_step: self.option(0.1, 3.0),
            covariance: self.kind(),
            data_variance: self.option(1e-6, 10.0),
            correlation_time: self.option(0.1, 20.0),
            moving_window: self.option(0.1, 20.0),
            regularization: self.f64(0.0, 1.0),
            covariance_iterations: self.below(3),
            n_samples: self.below(40),
            n_bootstrap: self.below(4),
            n_best: self.below(3),
            jackknife: self.bool(),
            seed: self.u8() as u64,
            legacy_isola: self.bool(),
        }
    }
}
