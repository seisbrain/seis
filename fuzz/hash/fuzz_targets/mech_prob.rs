#![no_main]
//! MECH_PROB (fixed and HASH v1.2) and MECH_AVG with arbitrary vectors.

#[path = "common.rs"]
mod common;

use aseis_hash::prob::{mech_avg, mech_prob};
use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::Array2;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = b.below(40);
    let cols = if b.u8() < 240 { 3 } else { b.below(5) };
    let unit = b.bool();
    let pair = |b: &mut Bytes| {
        let mut a = Array2::from_shape_fn((n, cols), |_| b.f64(-1.0, 1.0));
        if unit && cols == 3 {
            for mut row in a.rows_mut() {
                let norm = row.dot(&row).sqrt();
                if norm.is_finite() && norm > 0.0 {
                    row /= norm;
                }
            }
        }
        a
    };
    let normals = pair(&mut b);
    let slips = pair(&mut b);
    let (cutoff, min_prob) = (b.f64(0.0, 90.0), b.f64(0.0, 1.0));
    let _ = mech_avg(normals.view(), slips.view());
    for sol in [
        mech_prob(normals.view(), slips.view(), cutoff, min_prob, false),
        mech_prob(normals.view(), slips.view(), cutoff, min_prob, true),
    ]
    .into_iter()
    .flatten()
    {
        assert!(sol.len() <= 5);
    }
});
