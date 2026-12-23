//! Turns fuzzer bytes into bounded inputs: a reference and current traces
//! that are either random numbers (NaN, infinities and extremes included)
//! or a stretched coda with a few corrupted samples, a lag axis, and a
//! lag window and side; and checks the per-trace outputs.

#![allow(dead_code)]

include!("../../support/bytes.rs");
include!("../../support/special.rs");
include!("../../support/vec.rs");

use ndarray::{Array1, Array2};
use seis_dvv::Side;

/// The waveforms and lag window of one call.
pub struct Case {
    pub reference: Array1<f64>,
    pub current: Array2<f64>,
    pub sampling_rate: f64,
    pub start_lag: f64,
    pub lag_window: (f64, f64),
    pub side: Side,
}

fn coda(t: f64, f: f64) -> f64 {
    (-t.abs() / 5.0).exp() * ((6.3 * f * t).sin() + 0.5 * (9.1 * f * t + 1.0).sin())
}

impl Bytes<'_> {
    pub fn case(&mut self) -> Case {
        let rows = self.below(4);
        let (n, sampling_rate, start_lag);
        let (reference, mut current);
        if self.bool() {
            n = self.below(300);
            sampling_rate = self.f64(0.5, 50.0);
            start_lag = self.f64(-10.0, 2.0);
            reference = Array1::from(self.floats(n, -1e3, 1e3));
            let m = if self.bool() { n } else { n.saturating_sub(1) };
            current = Array2::from_shape_vec((rows, m), self.floats(rows * m, -1e3, 1e3))
                .expect("rows * m values");
        } else {
            n = 100 + self.below(300);
            sampling_rate = 10.0;
            start_lag = if self.bool() {
                0.0
            } else {
                -((n / 2) as f64) / 10.0
            };
            let f = 0.5 + self.below(20) as f64 / 10.0;
            let lag = |i: usize| start_lag + i as f64 / sampling_rate;
            reference = Array1::from_shape_fn(n, |i| coda(lag(i), f));
            let dvv: Vec<f64> = (0..rows)
                .map(|_| (self.below(41) as f64 - 20.0) / 500.0)
                .collect();
            current = Array2::from_shape_fn((rows, n), |(k, i)| coda(lag(i) * (1.0 + dvv[k]), f));
            for _ in 0..self.below(3) {
                if rows > 0 {
                    let (r, i) = (self.below(rows), self.below(n));
                    current[[r, i]] = self.f64(-10.0, 10.0);
                }
            }
        }
        let lo = self.f64(0.0, 10.0);
        let lag_window = (lo, lo + self.f64(0.0, 20.0));
        let side = [Side::Causal, Side::Acausal, Side::Both][self.below(3)];
        Case {
            reference,
            current,
            sampling_rate,
            start_lag,
            lag_window,
            side,
        }
    }
}

/// Per-trace outputs: one per current trace; where measured (`status` 0)
/// a finite dv/v and an error that is not negative (infinite for a
/// degenerate band, such as 1e-178 Hz), NaN elsewhere.
pub fn check(rows: usize, dvv: &[f64], error: &[f64], status: &[i64]) {
    assert_eq!(dvv.len(), rows);
    assert_eq!(error.len(), rows);
    assert_eq!(status.len(), rows);
    for k in 0..rows {
        if status[k] == 0 {
            assert!(dvv[k].is_finite(), "measured dv/v {}", dvv[k]);
            assert!(error[k] >= 0.0, "error {}", error[k]);
        } else {
            assert!((1..=6).contains(&status[k]));
            assert!(dvv[k].is_nan() && error[k].is_nan());
        }
    }
}
