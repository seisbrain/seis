//! Whole-space stores of fuzzed media and grids: an error, or finite
//! traces of the requested layout.
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_greens::wholespace::{Grid, Medium, compute};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let medium = Medium {
        vp: b.f64(-100.0, 9000.0),
        vs: b.f64(-100.0, 5000.0),
        density: b.f64(-100.0, 4000.0),
    };
    let sd = b.axis(3, -5000.0, 5000.0);
    let rd = b.axis(2, -5000.0, 5000.0);
    let d = b.axis(4, -100.0, 5000.0);
    let slots: Vec<usize> = (0..b.below(4)).map(|_| b.below(17)).collect();
    let dt = b.f64(1e-3, 0.5);
    let n = if b.bool() { Some(b.below(400)) } else { None };
    let lead = if b.bool() {
        Some(b.f64(-0.1, 1.0))
    } else {
        None
    };
    let grid = Grid {
        source_depths: &sd,
        receiver_depths: &rd,
        distances: &d,
        slots: &slots,
        dt,
        n,
        lead,
    };
    if let Ok(out) = compute(&medium, &grid) {
        let shape = [sd.len(), rd.len(), d.len(), slots.len()];
        assert_eq!(out.data.shape()[..4], shape);
        assert_eq!(out.statics.shape(), &shape);
        assert!(out.t0.iter().all(|t| t.is_finite()));
        assert!(out.data.iter().all(|v| v.is_finite()));
    }
});
