#![no_main]
//! The layered-model ray tracer with arbitrary models and positions.

#[path = "common.rs"]
mod common;

use aseis_hypodd::data::Phase;
use aseis_hypodd::velocity::LayeredModel;
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = 1 + b.below(6);
    let top = b.floats(n, -2.0, 40.0);
    let vp = b.floats(n, 0.5, 9.0);
    let vs = b.floats(n, 0.3, 5.0);
    let Ok(model) = LayeredModel::from_velocities(top.view(), vp.view(), vs.view()) else {
        return;
    };
    for _ in 0..4 {
        let phase = if b.bool() { Phase::P } else { Phase::S };
        let src = [
            b.f64(-100.0, 100.0),
            b.f64(-100.0, 100.0),
            b.f64(-3.0, 50.0),
        ];
        let rcv = [b.f64(-100.0, 100.0), b.f64(-100.0, 100.0), b.f64(-3.0, 1.0)];
        if src
            .iter()
            .chain(&rcv)
            .any(|v| !v.is_finite() || v.abs() > 1e6)
        {
            continue;
        }
        let z = model.source_depth(src[2]);
        let r = model.ray(phase, [src[0], src[1], z], rcv);
        assert!(
            r.time.is_finite() && r.time >= 0.0,
            "{r:?} {model:?} {src:?} {rcv:?}"
        );
        assert!((0.0..=180.0).contains(&r.takeoff), "{r:?}");
        assert!(
            r.dtdx.is_finite() && r.dtdy.is_finite() && r.dtdz.is_finite(),
            "{r:?}"
        );
    }
});
