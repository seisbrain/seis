//! Turns fuzzer bytes into bounded inputs: traces that are mostly ordinary
//! numbers but include NaN, infinities, zeros and extremes, and parameters
//! over and beyond their valid ranges.

#![allow(dead_code)]

include!("../../support/bytes.rs");
include!("../../support/special.rs");

impl Bytes<'_> {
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
}
