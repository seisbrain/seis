//! `compute` on random small models, grids and parameters: an error, or
//! finite traces of the requested shape, never a panic.

#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_hspec96::{Request, compute};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let model = b.model();
    let params = b.params();
    let sd = b.values(2, 0.0, 20000.0);
    let rd = b.values(2, 0.0, 20000.0);
    let d = b.values(2, 0.0, 20000.0);
    let components = b.components();
    let req = Request {
        source_depths: &sd,
        receiver_depths: &rd,
        distances: &d,
        dt: b.f64(0.1, 1.0),
        n: b.below(33),
        components: &components,
    };
    if let Ok(out) = compute(&model, &req, &params) {
        let traces = sd.len() * rd.len() * d.len();
        assert_eq!(out.data.len(), traces * components.len() * req.n);
        assert_eq!(out.t0.len(), traces);
        assert_eq!(out.static_.len(), traces * components.len());
        assert!(out.data.iter().chain(&out.static_).all(|v| v.is_finite()));
        assert!(out.t0.iter().all(|v| v.is_finite()));
    }
});
