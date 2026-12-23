//! Fuzzer bytes as small meshes and runs: mostly ordinary values, now and
//! then NaN, infinities, zeros and extremes.

#![allow(dead_code)]

include!("../../support/bytes.rs");
include!("../../support/small.rs");

use seis_specfem2d::{Band, Material, Mesh, Probe, Quantity, Settings, Source, Waves};

impl Bytes<'_> {
    /// Up to 5 by 5 elements of about 100 m, often bent, some of them empty.
    pub fn mesh(&mut self) -> Option<Mesh> {
        let (nx, nz) = (self.below(6), self.below(6));
        let bend = if self.bool() { 0.0 } else { 45.0 };
        let mut corners = Vec::new();
        for iz in 0..=nz {
            for ix in 0..=nx {
                let (mut x, mut z) = (100.0 * ix as f64, 100.0 * iz as f64);
                if iz > 0 && bend > 0.0 {
                    z += self.f64(-bend, bend);
                    if ix > 0 && ix < nx {
                        x += self.f64(-bend, bend);
                    }
                }
                corners.push([x, z]);
            }
        }
        let n = 1 + self.below(3);
        let materials = (0..n)
            .map(|_| {
                let vs = self.f64(100.0, 4000.0);
                let vp = vs * self.f64(1.2, 6.0);
                let density = self.f64(900.0, 5000.0);
                let q = |b: &mut Self| {
                    if b.bool() {
                        f64::INFINITY
                    } else {
                        b.f64(5.0, 500.0)
                    }
                };
                let (qp, qs) = (q(self), q(self));
                // mostly without attenuation in a fluid, which is an error
                let fluid = self.bool();
                let keep = !fluid || self.u8() < 8;
                Material {
                    vp,
                    vs: if fluid { 0.0 } else { vs },
                    density,
                    qp: if keep { qp } else { f64::INFINITY },
                    qs: if keep { qs } else { f64::INFINITY },
                }
            })
            .collect();
        let cell = (0..nx * nz)
            .map(|_| self.below(n + 1) as i64 - i64::from(self.bool()))
            .collect();
        Mesh::new(nx, nz, corners, cell, materials).ok()
    }

    pub fn settings(&mut self, mesh: &Mesh) -> Settings {
        Settings {
            waves: if self.bool() { Waves::Sh } else { Waves::Psv },
            dt: self.f64(0.01, 1.1) * mesh.crossing_time(),
            steps: self.below(60),
            every: self.below(9),
            absorbing: std::array::from_fn(|_| self.bool()),
            band: Band {
                low: self.f64(0.1, 2.0),
                high: self.f64(2.0, 100.0),
                reference: self.f64(0.1, 100.0),
            },
        }
    }

    /// Often one that suits the waves.
    pub fn source(&mut self, waves: Waves) -> Source {
        let mut s = Source {
            x: self.f64(-10.0, 510.0),
            z: self.f64(-10.0, 510.0),
            force: std::array::from_fn(|_| self.f64(-1e9, 1e9)),
            moment: std::array::from_fn(|_| self.f64(-1e9, 1e9)),
        };
        if self.u8() > 8 {
            match waves {
                Waves::Sh => {
                    (s.force[0], s.force[2]) = (0.0, 0.0);
                    s.moment[..3].fill(0.0);
                }
                Waves::Psv => {
                    s.force[1] = 0.0;
                    s.moment[3..].fill(0.0);
                    if self.bool() {
                        // an explosion, as fluids take
                        s.force = [0.0; 3];
                        (s.moment[1], s.moment[2]) = (s.moment[0], 0.0);
                    }
                }
            }
        }
        s
    }

    pub fn probe(&mut self) -> Probe {
        let terms = (0..self.below(4))
            .map(|_| {
                let at = [self.f64(-10.0, 510.0), self.f64(-10.0, 510.0)];
                (at, std::array::from_fn(|_| self.f64(-1.0, 1.0)))
            })
            .collect();
        Probe { terms }
    }

    pub fn quantity(&mut self) -> Quantity {
        match self.below(4) {
            0 => Quantity::Displacement,
            1 => Quantity::Velocity,
            2 => Quantity::Pressure,
            _ => Quantity::Acceleration,
        }
    }
}
