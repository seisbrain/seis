//! Fuzzer bytes as layered models and parameters: mostly ordinary values,
//! now and then NaN, infinities, zeros and extremes.

include!("../../support/bytes.rs");
include!("../../support/small.rs");

use seis_surface::{Params, Wave};

impl Bytes<'_> {
    /// Tops, P and S velocities and densities of up to six layers, often
    /// under water.
    pub fn model(&mut self) -> [Vec<f64>; 4] {
        let n = self.below(7);
        let mut z = 0.0;
        let top = (0..n)
            .map(|_| {
                z += self.f64(0.001, 30000.0);
                z
            })
            .collect();
        let vs: Vec<f64> = (0..n)
            .map(|i| match i {
                0 if self.bool() => 0.0,
                _ => self.f64(30.0, 5000.0),
            })
            .collect();
        let vp = vs
            .iter()
            .map(|vs| (vs + 1.0) * self.f64(1.0, 9.0))
            .collect();
        let density = (0..n).map(|_| self.f64(900.0, 9000.0)).collect();
        [top, vp, vs, density]
    }

    pub fn params(&mut self) -> Params {
        Params {
            wave: if self.bool() {
                Wave::Love
            } else {
                Wave::Rayleigh
            },
            n_modes: self.below(6),
            spherical: self.bool(),
        }
    }
}
