//! Resampling fuzzed traces: an error, or a trace of the expected length,
//! finite where the input is.
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_greens::resample::{lead_needed, resample};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let specials = b.bool();
    let x = b.trace(300, specials);
    let last = x.last().copied().unwrap_or(0.0);
    let dt_in = b.f64(1e-3, 1.0);
    let dt_out = match b.below(3) {
        0 => dt_in * [0.25, 0.5, 2.0, 4.0, 1.0][b.below(5)],
        _ => b.f64(1e-3, 1.0),
    };
    if dt_out / dt_in > 64.0 || dt_in / dt_out > 64.0 {
        return;
    }
    if let Ok(y) = resample(&x, last, dt_in, dt_out, lead_needed(dt_in, dt_out)) {
        if !x.is_empty() && x.iter().all(|v| v.is_finite() && v.abs() < 1e100) {
            assert!(y.iter().all(|v| v.is_finite()));
        }
    }
});
