//! The numerical building blocks: the FITPACK spline, phase unwrapping,
//! the chirp-z transform and grid detection.
#![no_main]

use std::borrow::Cow;
use std::f64::consts::PI;

use aseis_response::fir;
use aseis_response::grid::Grid;
use aseis_response::spline::{Spline, unwrap_degrees};
use libfuzzer_sys::fuzz_target;

mod common;
use common::Bytes;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = b.below(40);
    let mut x = b.floats(n, -100.0, 100.0);
    if b.bool() {
        x.sort_by(f64::total_cmp);
    }
    let y = b.floats(n, -1e3, 1e3);
    if let Ok(s) = Spline::new(&x, &y) {
        for _ in 0..8 {
            let _ = s.at(b.f64(-200.0, 200.0));
        }
    }
    let _ = unwrap_degrees(&y);
    let k = b.below(300);
    let taps = b.floats(k, -1.0, 1.0);
    let m = b.below(3000);
    let period = b.f64(0.5, 1e5);
    if !taps.is_empty() && fir::chirp_exact(taps.len(), m, period) {
        let fast = fir::chirp(&taps, m, period);
        let scale: f64 = taps.iter().map(|t| t.abs()).sum();
        if scale.is_finite() && scale < 1e100 {
            for k in [0, m / 3, m.saturating_sub(1)] {
                if k < m {
                    let direct = fir::at(&taps, 2.0 * PI * k as f64 / period);
                    assert!(
                        (fast[k] - direct).norm() <= 1e-9 * scale.max(1e-300),
                        "{k} of {m}, {} taps, period {period}: {} vs {direct}, taps {taps:?}",
                        taps.len(),
                        fast[k]
                    );
                }
            }
        }
    }
    let k = b.below(50);
    let f = b.floats(k, -10.0, 10.0);
    let g = Grid::from_frequencies(Cow::Borrowed(&f));
    assert_eq!(g.len(), f.len());
});
