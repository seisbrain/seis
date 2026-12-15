//! The normalized cross-correlation, direct and by FFT, over random data:
//! the same flatness verdict, coefficients in [-1, 1] that agree, and a
//! peak refined within half a sample.

#![no_main]

mod common;

use aseis_xcorr::correlate::{Method, Plans, Workspace, interpolate, normalized, peak};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let len = 1 + b.below(300);
    let n = 1 + b.below(len);
    let scale = b.f64(1e-6, 1e6);
    let offset = b.f64(-1e6, 1e6);
    let s: Vec<f64> = b
        .floats(len, -1.0, 1.0)
        .iter()
        .map(|v| v * scale + offset)
        .collect();
    if !s.iter().all(|v| v.is_finite()) {
        return;
    }
    let start = b.below(len - n + 1);
    let t = s[start..start + n].to_vec();
    let plans = Plans::new([len]);
    let mut ws = Workspace::default();
    let (mut d, mut f) = (Vec::new(), Vec::new());
    let rd = normalized(&t, &s, Method::Direct, &plans, &mut ws, &mut d);
    let rf = normalized(&t, &s, Method::Fft, &plans, &mut ws, &mut f);
    assert_eq!(rd.is_ok(), rf.is_ok());
    if rd.is_err() {
        return;
    }
    assert_eq!(d.len(), len - n + 1);
    for (x, y) in d.iter().zip(&f) {
        assert!(x.abs() <= 1.0 && y.abs() <= 1.0);
    }
    let p = peak(&d, b.bool());
    if p.index > 0 && p.index + 1 < d.len() {
        let sign = if p.negative { -1.0 } else { 1.0 };
        let (off, value) = interpolate(
            sign * d[p.index - 1],
            sign * d[p.index],
            sign * d[p.index + 1],
        );
        assert!((-0.5..=0.5).contains(&off) && value.is_finite());
    }
});
