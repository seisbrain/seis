//! Real roots of random cubics: never a panic, finite roots only.

#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_isola::linalg::cubic_roots;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let c: [f64; 4] = std::array::from_fn(|_| b.f64(-100.0, 100.0));
    let roots = cubic_roots(c);
    assert!(roots.len() <= 3);
    assert!(roots.iter().all(|r| r.is_finite()));
});
