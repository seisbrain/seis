//! Turns fuzzer bytes into bounded inputs: small numbers that are mostly
//! ordinary but include NaN, infinities, zeros and extremes.

#![allow(dead_code)]

pub struct Bytes<'a>(pub &'a [u8]);

impl Bytes<'_> {
    pub fn u8(&mut self) -> u8 {
        match self.0.split_first() {
            Some((&b, rest)) => {
                self.0 = rest;
                b
            }
            None => 0,
        }
    }

    pub fn below(&mut self, n: usize) -> usize {
        let v = u16::from_le_bytes([self.u8(), self.u8()]) as usize;
        v % n.max(1)
    }

    pub fn bool(&mut self) -> bool {
        self.u8() & 1 == 1
    }

    /// A number in `[lo, hi]`, now and then a special value.
    pub fn f64(&mut self, lo: f64, hi: f64) -> f64 {
        match self.u8() {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            4 => -1e300,
            5 => 1e300,
            _ => lo + (hi - lo) * f64::from(u16::from_le_bytes([self.u8(), self.u8()])) / 65535.0,
        }
    }

    /// A number in `[lo, hi]` without special values.
    pub fn finite(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * f64::from(u16::from_le_bytes([self.u8(), self.u8()])) / 65535.0
    }
}
