//! Turns fuzzer bytes into a model (layers or nodes, values random with
//! NaN, infinities and extremes now and then), a small grid and QSEIS's
//! parameters, bounded so that one call runs in well under a second.

#![allow(dead_code)]

include!("../../support/bytes.rs");
include!("../../support/special.rs");
include!("../../support/vec.rs");

use seis_qseis::{Model, Params, Result, Sampling};

impl Bytes<'_> {
    /// A model of up to 4 layers or 6 nodes.
    pub fn model(&mut self) -> Result<Model> {
        let layers = self.bool();
        let n = self.below(if layers { 5 } else { 7 });
        let mut depth = self.floats(n, 0.0, 2e4);
        if self.bool() {
            depth.sort_by(f64::total_cmp);
        }
        let vp = self.floats(n, 500.0, 8000.0);
        let vs: Vec<f64> = vp
            .iter()
            .map(|v| {
                let r = self.f64(0.0, 0.7);
                if self.below(4) == 0 { 0.0 } else { r * v }
            })
            .collect();
        let density = self.floats(n, 1000.0, 3500.0);
        let qp = self.floats(n, 10.0, 1000.0);
        let qs = self.floats(n, 0.0, 500.0);
        if layers {
            Model::from_layers(&depth, &vp, &vs, &density, &qp, &qs)
        } else {
            Model::new(&depth, &vp, &vs, &density, &qp, &qs)
        }
    }

    pub fn params(&mut self) -> Params {
        let window = if self.bool() {
            [0.0; 4]
        } else {
            let mut w: [f64; 4] = std::array::from_fn(|_| self.f64(0.0, 1e-3));
            if self.bool() {
                w.sort_by(f64::total_cmp);
            }
            w
        };
        // Mostly consistent band controls; the others are cheap errors.
        let legacy_qseis = self.bool();
        let wavelet_duration_samples = (legacy_qseis && self.bool()).then(|| self.f64(0.5, 10.0));
        let max_frequency = (!legacy_qseis && self.bool()).then(|| self.f64(0.0, 5.0));
        Params {
            t_start: self.f64(-5.0, 5.0),
            t_reduce: if self.bool() {
                0.0
            } else {
                self.f64(1000.0, 1e4)
            },
            sw_algorithm: self.below(6),
            slowness_window: window,
            wavenumber_sampling: self.bool().then(|| self.f64(1.0, 4.0)),
            aliasing_suppression: self.f64(0.0, 1.0),
            filter_surface_effects: self.below(4),
            max_frequency,
            wavelet_duration_samples,
            flat_earth: self.bool(),
            gradient_resolution: std::array::from_fn(|_| self.f64(0.01, 0.2)),
            legacy_qseis,
        }
    }

    /// Up to 3 points in `lo..hi`, increasing or not.
    pub fn points(&mut self, lo: f64, hi: f64) -> Vec<f64> {
        let n = self.below(4);
        self.floats(n, lo, hi)
    }

    pub fn sampling(&mut self) -> Sampling {
        Sampling {
            dt: self.f64(0.02, 1.0),
            n: self.below(80),
        }
    }
}
