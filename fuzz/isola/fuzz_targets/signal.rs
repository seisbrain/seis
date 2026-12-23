//! A station's filter from random bands and rates, applied to random
//! records: an error, or finite output from input of a sane size (below
//! 1e100) at a sane rate (1e-100 to 1e100 Hz: integrating 1e96 over a
//! sample of 1e269 s overflows).

#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_isola::Motion;
use seis_isola::signal::{process, station_filter};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = b.below(200);
    let rate = b.f64(0.1, 100.0);
    let fmin = b.f64(0.0, 10.0);
    let fmax = b.f64(0.0, 60.0);
    let motion = if b.bool() {
        Motion::Velocity
    } else {
        Motion::Displacement
    };
    let mut x = b.floats(n, -1.0, 1.0);
    if let Ok(sos) = station_filter(fmin, fmax, rate, n) {
        // finite input of a sane size (f64::MAX overflows any filter)
        let finite = x.iter().all(|v| v.abs() < 1e100) && (1e-100..=1e100).contains(&rate);
        process(&mut x, sos.as_ref(), motion, 1.0 / rate);
        if finite {
            assert!(x.iter().all(|v| v.is_finite()));
        }
    }
});
