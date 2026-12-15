// `Bytes::f64` with six special values and 16-bit resolution, and
// `Bytes::finite`, included after `bytes.rs` by `aseis-core` and NonLinLoc.

impl Bytes<'_> {
    /// A number in `[lo, hi]`, now and then a special value.
    pub fn f64(&mut self, lo: f64, hi: f64) -> f64 {
        match self.u8() {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            4 => -1e300,
            5 => 1e300,
            _ => self.finite(lo, hi),
        }
    }

    /// A number in `[lo, hi]` without special values.
    pub fn finite(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * f64::from(u16::from_le_bytes([self.u8(), self.u8()])) / 65535.0
    }
}
