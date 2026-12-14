//! Travel-time table construction from random models and grids, and
//! lookups in the result.

#![no_main]

mod common;

use aseis_growclust::{Config, Phase, TravelTimeTables, VelocityModel, VzModelType};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = b.below(8);
    let depth = b.floats(n, -5.0, 100.0);
    let vp = b.floats(n, 0.0, 9.0);
    let vs = b.floats(n, 0.0, 5.0);
    let cfg = Config {
        vpvs_factor: b.f64(1.0, 2.5),
        rayparam_min: b.f64(-0.1, 0.3),
        tt_dep0: b.f64(-2.0, 10.0),
        tt_dep1: b.f64(0.0, 60.0),
        tt_ddep: b.f64(0.5, 5.0),
        tt_del0: b.f64(-2.0, 10.0),
        tt_del1: b.f64(0.0, 150.0),
        tt_ddel: b.f64(1.0, 10.0),
        vzmodel_type: if b.bool() {
            VzModelType::Depth
        } else {
            VzModelType::Radius
        },
        ..Config::default()
    };
    let model = VelocityModel {
        depth: depth.view(),
        vp: vp.view(),
        vs: vs.view(),
    };
    if let Ok(t) = TravelTimeTables::build(&model, &cfg) {
        t.validate().expect("built tables are valid");
        for phase in [Phase::P, Phase::S] {
            let table = t.table(phase);
            for _ in 0..4 {
                let _ = table.travel_time(b.f64(-5.0, 160.0), b.f64(-5.0, 70.0));
            }
        }
    }
});
