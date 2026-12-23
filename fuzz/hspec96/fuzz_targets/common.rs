//! Fuzzer bytes as layered models, grids and parameters: mostly ordinary
//! values, now and then NaN, infinities, zeros and extremes.

#![allow(dead_code)]

include!("../../support/bytes.rs");
include!("../../support/small.rs");

use seis_hspec96::{Boundary, Component, Model, Params};

impl Bytes<'_> {
    /// A model of one to three layers.
    pub fn model(&mut self) -> Model {
        let n = 1 + self.below(3);
        let mut top = Vec::with_capacity(n);
        let mut z = 0.0;
        for i in 0..n {
            if i > 0 {
                z += self.f64(0.0, 20000.0);
            }
            top.push(z);
        }
        let col = |b: &mut Self, lo: f64, hi: f64| (0..n).map(|_| b.f64(lo, hi)).collect();
        Model {
            top,
            vp: col(self, 3000.0, 8000.0),
            vs: col(self, 1500.0, 4500.0),
            density: col(self, 1000.0, 3500.0),
            qp: col(self, 10.0, 1000.0),
            qs: col(self, 10.0, 1000.0),
        }
    }

    /// Up to `max` values in `[lo, hi]` (none now and then).
    pub fn values(&mut self, max: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..self.below(max + 1)).map(|_| self.f64(lo, hi)).collect()
    }

    pub fn boundary(&mut self) -> Boundary {
        [Boundary::Free, Boundary::Halfspace, Boundary::Rigid][self.below(3)]
    }

    pub fn components(&mut self) -> Vec<Component> {
        (0..self.below(4))
            .map(|_| Component::ALL[self.below(15)])
            .collect()
    }

    pub fn option(&mut self, lo: f64, hi: f64) -> Option<f64> {
        if self.bool() {
            Some(self.f64(lo, hi))
        } else {
            None
        }
    }

    pub fn params(&mut self) -> Params {
        Params {
            alp: self.f64(0.1, 12.0),
            xleng: self.option(1000.0, 1.0e6),
            xfac: self.f64(0.5, 10.0),
            max_frequency: self.option(0.1, 10.0),
            causal_q: self.bool(),
            reference_frequency: self.f64(0.01, 10.0),
            top_boundary: self.boundary(),
            bottom_boundary: self.boundary(),
            lead: self.option(0.0, 200.0),
            reduction_velocity: self.option(1000.0, 10000.0),
            legacy_hspec96: self.bool(),
        }
    }
}
