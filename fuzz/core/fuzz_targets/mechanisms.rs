#![no_main]
//! Principal axes and Kagan angles of double couples, and the parts of
//! moment tensors: any values, finite or not, give NaN, nothing or values in
//! range, and the angle is symmetric.

#[path = "common.rs"]
mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_core::geom::{kagan_angle, principal_axes};
use seis_core::tensor::decompose;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let mut sdr = || {
        (
            b.f64(-720.0, 720.0),
            b.f64(-180.0, 180.0),
            b.f64(-360.0, 360.0),
        )
    };
    let (a, c) = (sdr(), sdr());
    for (az, plunge) in principal_axes(a.0, a.1, a.2) {
        assert!(az.is_nan() || (0.0..360.0).contains(&az), "azimuth {az}");
        assert!(
            plunge.is_nan() || (0.0..=90.0).contains(&plunge),
            "plunge {plunge}"
        );
    }
    if let Some(d) = decompose(&std::array::from_fn(|_| b.f64(-1e20, 1e20))) {
        assert!(
            (d.iso.abs() + d.clvd.abs() + d.double_couple - 1.0).abs() < 1e-9,
            "{d:?}"
        );
        for (strike, dip, rake) in d.planes {
            assert!(
                (0.0..360.0).contains(&strike) && (0.0..=90.0).contains(&dip),
                "{d:?}"
            );
            assert!(-180.0 < rake && rake <= 180.0, "{d:?}");
        }
    }
    let k = kagan_angle(a, c);
    let back = kagan_angle(c, a);
    assert!(k.is_nan() || (0.0..=120.0 + 1e-9).contains(&k), "angle {k}");
    assert!(
        (k.is_nan() && back.is_nan()) || (k - back).abs() < 1e-9,
        "{k} {back}"
    );
});
