//! Turns fuzzer bytes into bounded inputs: traces that are mostly ordinary
//! numbers but include NaN, infinities, zeros and extremes, and parameters
//! over and beyond their valid ranges.

#![allow(dead_code)]

include!("../../support/bytes.rs");
include!("../../support/special.rs");
include!("../../support/trace.rs");

/// `x` with its finite values cut at 1e150: the squares of larger ones
/// overflow.
pub fn bounded(mut x: Vec<f64>) -> Vec<f64> {
    for v in x.iter_mut().filter(|v| v.is_finite()) {
        *v = v.clamp(-1e150, 1e150);
    }
    x
}
