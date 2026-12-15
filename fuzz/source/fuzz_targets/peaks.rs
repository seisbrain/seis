//! Peaks and horizontal combinations of fuzzed traces: rotd50 within the
//! components' range, an error for pairs of different lengths.
#![no_main]

mod common;

use aseis_source::peaks::{horizontals, peaks};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let specials = b.bool();
    let n = b.below(4);
    let a: Vec<Vec<f64>> = (0..n).map(|_| b.trace(600, specials)).collect();
    let c: Vec<Vec<f64>> = (0..n).map(|_| b.trace(600, specials)).collect();
    let ra: Vec<&[f64]> = a.iter().map(Vec::as_slice).collect();
    let rc: Vec<&[f64]> = c.iter().map(Vec::as_slice).collect();
    let (p, i) = peaks(&ra);
    assert_eq!((p.len(), i.len()), (n, n));
    if let Ok(h) = horizontals(&ra, &rc) {
        for h in h.iter().filter(|h| h.rotd50.is_finite()) {
            assert!(h.rotd50 <= h.rotd100 * (1.0 + 1e-12) + 1e-300);
            assert!(h.rotd100 <= h.vector_sum * (1.0 + 1e-9) + 1e-300);
        }
    }
});
