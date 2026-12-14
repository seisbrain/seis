//! Butterworth design and filtering: any corners, rates and orders give
//! an error or finite sections, never a panic.

#![no_main]

mod common;

use aseis_waveform::filter::{Band, Butterworth, apply, design};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let (f1, f2) = (b.f64(-10.0, 300.0), b.f64(-10.0, 300.0));
    let band = match b.below(4) {
        0 => Band::Lowpass(f1),
        1 => Band::Highpass(f1),
        2 => Band::Bandpass(f1, f2),
        _ => Band::Bandstop(f1, f2),
    };
    let spec = Butterworth { band, corners: b.below(40), zerophase: b.bool() };
    let rate = b.f64(0.0, 500.0);
    if let Ok(d) = design(&spec, rate) {
        assert!(!d.sos.is_empty());
        let n = b.below(200);
        let mut x = b.floats(n, -1e3, 1e3);
        apply(&d.sos, &mut x, spec.zerophase);
    }
});
