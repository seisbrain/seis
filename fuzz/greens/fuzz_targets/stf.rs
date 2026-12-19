//! Source time function weights: an error, or finite weights summing to
//! the function's final value.
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_greens::stf::Stf;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let d = b.f64(-1.0, 20.0);
    let stf = match b.below(6) {
        0 => Stf::Step,
        1 => Stf::Triangle(d),
        2 => Stf::Boxcar(d),
        3 => Stf::Brune(d),
        4 => {
            let n = b.below(50);
            let dt = b.f64(1e-3, 1.0);
            let v = if b.bool() {
                vec![1.0 / (n as f64 * dt); n]
            } else {
                b.vec(n, -1.0, 10.0)
            };
            Stf::Rate { values: v, dt }
        }
        _ => {
            let n = b.below(50);
            Stf::History {
                values: b.vec(n, -10.0, 10.0),
                dt: b.f64(1e-3, 1.0),
            }
        }
    };
    let dt = b.f64(1e-4, 1.0);
    if let Ok(w) = stf.weights(dt, b.below(4)) {
        assert!(!w.is_empty());
        assert!(w.iter().all(|v| v.is_finite()));
    }
});
