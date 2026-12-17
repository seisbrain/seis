//! Interpolation corners of fuzzed points on fuzzed axes: an error, or
//! weights that sum to one on nodes inside the axes.
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_greens::interp::{Method, corners};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let axes: Vec<Vec<f64>> = (0..3).map(|_| b.axis(5, -1e4, 1e4)).collect();
    let point = [b.f64(-1e4, 1e4), b.f64(-1e4, 1e4), b.f64(-1e4, 1e4)];
    let method = if b.bool() {
        Method::Linear
    } else {
        Method::Nearest
    };
    if let Ok(c) = corners([&axes[0], &axes[1], &axes[2]], point, method) {
        let total: f64 = c.weight[..c.count].iter().sum();
        assert!((total - 1.0).abs() < 1e-9, "{total}");
        for idx in &c.index[..c.count] {
            for a in 0..3 {
                assert!(idx[a] < axes[a].len());
            }
        }
    }
});
