#![no_main]
//! Travel times of every model type, both modes, at arbitrary distances,
//! depths and elevations: rays are either `None` or finite.

#[path = "common.rs"]
mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let Some(model) = common::model(&mut b) else {
        return;
    };
    for _ in 0..8 {
        let (x, z, e) = (b.f64(0.0, 300.0), b.f64(-3.0, 80.0), b.f64(-500.0, 3000.0));
        let ray = if b.bool() {
            model.legacy_ray(x, z, e)
        } else {
            model.ray(x, z, e)
        };
        if let Some(r) = ray {
            let at = format!("{r:?} at {x} {z} {e} in {model:?}");
            assert!(
                r.time.is_finite() && r.dtdr.is_finite() && r.dtdz.is_finite(),
                "{at}"
            );
            assert!((0.0..=180.0).contains(&r.takeoff), "{at}");
        }
    }
});
