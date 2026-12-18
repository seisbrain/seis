//! The double-couple constraint on random coefficients and normal
//! matrices: never a panic; finite inputs give a finite result with a
//! zero sixth coefficient.

#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_isola::dc::constrain;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let a: [f64; 6] = std::array::from_fn(|_| b.f64(-10.0, 10.0));
    let l: [f64; 36] = std::array::from_fn(|_| b.f64(-3.0, 3.0));
    // P = L L^T (positive semi-definite) or the raw matrix
    let p: [f64; 36] = if b.bool() {
        std::array::from_fn(|ij| (0..6).map(|k| l[ij / 6 * 6 + k] * l[ij % 6 * 6 + k]).sum())
    } else {
        l
    };
    let c = constrain(&a, &p);
    if a.iter().chain(&p).all(|v| v.is_finite()) && c.accepted {
        assert!(c.a.iter().all(|v| v.is_finite()));
        assert_eq!(c.a[5], 0.0);
    }
});
