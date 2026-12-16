//! The scalar formulas on fuzzed numbers: no panics, and round trips
//! where defined.
#![no_main]

mod common;

use aseis_source::model::{
    Shape, Spreading, apparent_stress, brune_gradient, brune_magnitude, energy_magnitude,
    finite_bandwidth_correction, moment_coefficient, moment_magnitude, quality_factor,
    radiation_pattern, seismic_moment, source_radius, static_stress_drop,
};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let x: Vec<f64> = (0..8).map(|_| b.f64(-10.0, 1e3)).collect();
    let shape = Shape {
        n: b.f64(0.0, 6.0),
        gamma: b.f64(0.0, 6.0),
    };
    let m0 = seismic_moment(x[0]);
    if x[0].is_finite() && x[0].abs() < 100.0 {
        assert!((moment_magnitude(m0) - x[0]).abs() < 1e-9);
    }
    let _ = energy_magnitude(x[1]);
    let _ = brune_magnitude(x[1], x[0], x[2], x[3]);
    let _ = brune_gradient(x[1], x[2]);
    let _ = source_radius(x[2], x[4], x[5]);
    let _ = static_stress_drop(m0, x[4]);
    let _ = quality_factor(x[5], x[3]);
    let _ = apparent_stress(x[6], x[7], m0);
    let r = finite_bandwidth_correction(x[1].abs(), x[2].abs());
    assert!(r.is_nan() || (-1e-12..=1.0 + 1e-12).contains(&r));
    // Any shape: values without panics; a valid one has a decreasing
    // spectrum and an energy fraction in [0, 1] (NaN for n <= 1.5).
    let _ = shape.magnitude(x[1], x[0], x[2], x[3]);
    let _ = shape.gradient(x[1], x[2]);
    let r = shape.energy_fraction(x[1].abs(), x[2].abs());
    if shape.validate().is_ok() {
        assert!(
            r.is_nan() || (-1e-12..=1.0 + 1e-12).contains(&r),
            "{shape:?} {r}"
        );
        let (f, fc) = (x[1].abs(), x[2].abs());
        let (a, c) = (
            shape.magnitude(f, 0.0, fc, 0.0),
            shape.magnitude(2.0 * f, 0.0, fc, 0.0),
        );
        assert!(a.is_nan() || c.is_nan() || c <= a, "{shape:?} {f} {fc}");
        if shape.n > 1.5
            && shape.gamma > 1e-6
            && (shape.n * shape.gamma).is_finite()
            && fc > 0.0
            && fc.is_finite()
            && f.is_finite()
        {
            assert!(!r.is_nan(), "{shape:?} {f} {fc}");
        }
    }
    let rp = radiation_pattern(x[0], x[1], x[2], x[3], x[4]);
    assert!(rp.iter().all(|v| v.is_nan() || *v >= 0.0));
    let _ = moment_coefficient(x[4], x[5], x[6], x[7], x[0], x[1]);
    let _ = Spreading::PowerLaw { exponent: x[2] }.factor(x[3], x[4]);
    let _ = Spreading::Boatwright { cutoff: x[5] }.factor(x[6], x[7]);
});
