//! Many groups of arbitrary mechanisms, any of them neighbours: results within
//! their bounds or an error, never a panic.
#![no_main]
#![allow(dead_code)]

use libfuzzer_sys::fuzz_target;
use ndarray::{Array1, Array2};
use seis_satsi::{Groups, Mechanisms, Params, run_field};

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
    let (n, n_groups, n_pairs) = (b.below(20), b.below(7), b.below(9));
    let strike = column(&mut b, n, 0.0, 360.0);
    let dip = column(&mut b, n, 0.0, 90.0);
    let rake = column(&mut b, n, -180.0, 180.0);
    let last = n_groups as i64 - i64::from(b.below(8) > 0);
    let group = b.ints(n, 0, last.max(0));
    let neighbors = b.ints(2 * n_pairs, 0, last.max(0));
    let neighbors = Array2::from_shape_vec((n_pairs, 2), neighbors.to_vec()).unwrap();
    let damping = match b.below(3) {
        0 => None,
        1 => Some(b.f64(0.0, 10.0)),
        _ => Some(10f64.powf(b.f64(-12.0, 12.0))),
    };
    // (above 1000 groups another method solves the equations)
    let n_groups = n_groups + if b.below(4) == 0 { 1000 } else { 0 };
    let params = Params {
        fault_plane_probability: b.f64(0.0, 1.0),
        n_bootstrap: b.below(5),
        seed: u64::from(b.u8()),
        n_iterations: b.below(3),
        ..Params::default()
    };
    let mechanisms = Mechanisms {
        strike: strike.view(),
        dip: dip.view(),
        rake: rake.view(),
        fault_plane_probability: None,
    };
    let groups = Groups {
        group: group.view(),
        n_groups,
        neighbors: neighbors.view(),
    };
    let Ok(out) = run_field(&mechanisms, &groups, damping, &params) else {
        return;
    };
    assert_eq!(out.planes.strike.len(), n);
    assert_eq!(
        out.stresses.iter().map(|s| s.n_mechanisms).sum::<usize>(),
        n
    );
    for s in &out.stresses {
        assert!(s.n_mechanisms > 0);
        let known = s.phi.is_finite();
        assert!(!known || (0.0..=1.0).contains(&s.phi));
        for v in s.tensor {
            assert!(v.is_finite() == known && !(v.abs() > 1.0));
        }
    }
    for t in &out.trials {
        assert!(t.misfit.is_finite() && t.prediction_misfit.is_finite());
        assert!(t.roughness.is_finite());
    }
});
