//! Turns fuzzer bytes into bounded inputs: traces that are mostly ordinary
//! numbers but include NaN, infinities, zeros and extremes, and parameters
//! over and beyond their valid ranges.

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

    /// A number in roughly ``lo..hi``, or now and then a special value.
    pub fn f64(&mut self, lo: f64, hi: f64) -> f64 {
        match self.u8() {
            0 => f64::NAN,
            1 => f64::INFINITY,
            2 => f64::NEG_INFINITY,
            3 => 0.0,
            4 => -0.0,
            5 => f64::MAX,
            6 => f64::MIN_POSITIVE,
            7 => -1.0,
            8 => f64::from_le_bytes(std::array::from_fn(|_| self.u8())),
            _ => {
                let u =
                    u32::from_le_bytes(std::array::from_fn(|_| self.u8())) as f64 / u32::MAX as f64;
                lo + u * (hi - lo)
            }
        }
    }

    /// A sampling rate: ordinary, tiny, huge or invalid.
    pub fn rate(&mut self) -> f64 {
        match self.u8() % 8 {
            0 => 1e-300,
            1 => 1e300,
            2 => self.f64(-10.0, 1e4),
            _ => [1.0, 20.0, 100.0, 250.0][self.below(4)],
        }
    }

    /// A trace of up to `max` samples: noise with an onset, a constant, or
    /// raw numbers (with specials when `specials`).
    pub fn trace(&mut self, max: usize, specials: bool) -> Vec<f64> {
        let n = self.below(max + 1);
        let amp = 10f64.powi(self.below(40) as i32 - 20);
        match self.u8() % 4 {
            0 => vec![amp; n],
            1 if specials => (0..n).map(|_| self.f64(-amp, amp)).collect(),
            _ => {
                let at = self.below(n + 1);
                let mut s = u64::from(self.u8()) + 1;
                (0..n)
                    .map(|i| {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        let noise = (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                        let sig = if i >= at {
                            20.0 * ((i - at) as f64 * 0.3).sin()
                        } else {
                            0.0
                        };
                        amp * (noise + sig)
                    })
                    .collect()
            }
        }
    }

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
