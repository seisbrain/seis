//! The inversion of arbitrary mechanisms and parameters: a result within
//! its bounds or an error, never a panic.
#![no_main]
#![allow(dead_code)]

use libfuzzer_sys::fuzz_target;
use ndarray::Array1;
use seis_satsi::{Mechanisms, Params, run};

include!("../../support/bytes.rs");
include!("../../support/special.rs");
include!("../../support/array.rs");

/// `n` values from `lo` to `hi`: mostly a few repeated ones, as equal
/// mechanisms are the hard case.
fn column(b: &mut Bytes, n: usize, lo: f64, hi: f64) -> Array1<f64> {
    if b.bool() {
        return b.floats(n, lo, hi);
    }
    let few = [0.0, 0.25, 0.5, 1.0].map(|u| lo + u * (hi - lo));
    (0..n).map(|_| few[b.below(4)]).collect()
}

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = b.below(12);
    let strike = column(&mut b, n, 0.0, 360.0);
    let dip = column(&mut b, n, 0.0, 90.0);
    let rake = column(&mut b, n, -180.0, 180.0);
    let probability = column(&mut b, n, 0.0, 1.0);
    let n_friction = 1 + b.below(3);
    let params = Params {
        fault_plane_probability: b.f64(0.0, 1.0),
        n_bootstrap: b.below(9),
        confidence_level: b.f64(1.0, 99.0),
        seed: u64::from(b.u8()),
        n_iterations: b.below(4),
        iteration_weight: b.f64(0.0, 1.0),
        instability_weight: b.f64(0.0, 1.0),
        convergence_threshold: b.f64(0.0, 0.1),
        friction: (0..n_friction).map(|_| b.f64(0.0, 1.5)).collect(),
    };
    let mechanisms = Mechanisms {
        strike: strike.view(),
        dip: dip.view(),
        rake: rake.view(),
        fault_plane_probability: b.bool().then(|| probability.view()),
    };
    let Ok(out) = run(&mechanisms, &params) else {
        return;
    };
    assert!((0.0..=1.0).contains(&out.stress.phi));
    assert!((0.0..180.0).contains(&out.stress.shmax_azimuth));
    assert!(
        out.stress
            .tensor
            .iter()
            .all(|v| v.is_finite() && v.abs() <= 1.0)
    );
    assert!(
        out.planes
            .probability
            .iter()
            .all(|p| (0.5..=1.0).contains(p))
    );
    assert!(!out.samples.is_empty() && out.samples.len() <= params.n_bootstrap + 1);
    let one = out.samples.len() == 1;
    for axis in out.stress.axes {
        assert!((0.0..360.0).contains(&axis.azimuth) && (0.0..=90.0).contains(&axis.plunge));
        assert!(axis.uncertainty.is_nan() == one);
    }
});
