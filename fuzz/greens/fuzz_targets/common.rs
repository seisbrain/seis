//! Turns fuzzer bytes into bounded inputs: traces that are mostly ordinary
//! numbers but include NaN, infinities, zeros and extremes, and parameters
//! over and beyond their valid ranges.

#![allow(dead_code)]

include!("../../support/bytes.rs");
include!("../../support/special.rs");
include!("../../support/trace.rs");

impl Bytes<'_> {
    /// `n` numbers in roughly `lo..hi` (with specials now and then).
    pub fn vec(&mut self, n: usize, lo: f64, hi: f64) -> Vec<f64> {
        (0..n).map(|_| self.f64(lo, hi)).collect()
    }

    /// An axis of up to `max` values: increasing, or raw.
    pub fn axis(&mut self, max: usize, lo: f64, hi: f64) -> Vec<f64> {
        let n = self.below(max + 1);
        if self.u8() % 4 == 0 {
            return self.vec(n, lo, hi);
        }
        let start = self.f64(lo, hi);
        let step = self.f64(1.0, (hi - lo) / 4.0).abs();
        (0..n).map(|i| start + i as f64 * step).collect()
    }
}
