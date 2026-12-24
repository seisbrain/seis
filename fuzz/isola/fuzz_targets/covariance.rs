//! The covariance of one station from random residuals and settings: an
//! error, or operators whose quadratic forms are finite and non-negative
//! where the records, the vector and the regularization are of a sane
//! scale (zero or between 1e-50 and 1e50: f64::MAX overflows any
//! quadratic form, and a subnormal regularization of a constant record
//! makes `Cd` so small that its inverse's does).

#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_isola::covariance::{Settings, station};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = b.below(40);
    let len = b.below(60);
    let r: Vec<Vec<f64>> = (0..3).map(|_| b.floats(len, -1.0, 1.0)).collect();
    let used = [b.bool(), b.bool(), b.bool()];
    let settings = Settings {
        kind: b.kind(),
        correlation_samples: b.f64(0.1, 50.0),
        window_samples: b.below(40),
        regularization: b.f64(0.0, 1.0),
        taper: b.bool(),
    };
    if let Ok(ops) = station(&settings, [&r[0], &r[1], &r[2]], used, n) {
        let v = b.floats(n, -1.0, 1.0);
        let sane = |x: &f64| *x == 0.0 || (1e-50..=1e50).contains(&x.abs());
        let records = (0..3).filter(|&c| used[c]).all(|c| r[c].iter().all(sane));
        if records && v.iter().all(sane) && sane(&settings.regularization) {
            for op in &ops {
                let q: f64 = v.iter().zip(op.solve(&v)).map(|(a, b)| a * b).sum();
                assert!(q.is_finite() && q >= -1e-9 * (1.0 + q.abs()), "{q}");
            }
        }
    }
});
