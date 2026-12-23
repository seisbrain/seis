//! The planes of random events (close together or anywhere, some values NaN,
//! infinite or huge) with random settings: an error or sound planes, never a
//! panic.

#![no_main]

include!("../../support/bytes.rs");
include!("../../support/special.rs");

use libfuzzer_sys::fuzz_target;
use seis_catalog::planes::{Events, Params, event_planes};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let params = Params {
        max_time_difference: match b.bool() {
            true => b.f64(0.0, 1e7),
            false => f64::INFINITY,
        },
        min_events: b.below(12),
        min_planarity: b.f64(0.0, 10.0),
        n_trials: b.below(12),
        seed: b.i64() as u64,
        confidence_level: b.f64(0.0, 100.0),
    };
    let max_separation = b.f64(0.0, 2000.0);
    let odd = b.bool();
    let n = b.below(60);
    let mut column = |low: f64, high: f64| -> Vec<f64> {
        let one = |b: &mut Bytes| match odd {
            true => b.f64(low, high),
            false => low + (high - low) * f64::from(b.u8()) / 255.0,
        };
        (0..n).map(|_| one(&mut b)).collect()
    };
    let (latitude, longitude) = (column(45.99, 46.01), column(179.99, 180.01));
    let (depth, time) = (column(0.0, 2000.0), column(0.0, 1e8));
    let events = Events {
        time: &time,
        latitude: &latitude,
        longitude: &longitude,
        depth: &depth,
        major_error: &column(0.0, 100.0),
        minor_error: &column(0.0, 100.0),
        error_azimuth: &column(-360.0, 360.0),
        depth_error: &column(0.0, 200.0),
    };
    let Ok(planes) = event_planes(&events, max_separation, &params) else {
        return;
    };
    assert_eq!(planes.strike.len(), n);
    for i in 0..n {
        assert!((1..=n as i64).contains(&planes.n_events[i]));
        let found = planes.plane_fraction[i] >= 0.8;
        assert_eq!(found, planes.strike[i].is_finite());
        if found {
            assert!((0.0..360.0).contains(&planes.strike[i]));
            assert!((0.0..=90.0).contains(&planes.dip[i]));
            assert!((0.0..=90.0).contains(&planes.normal_uncertainty[i]));
            assert!(planes.planarity[i] >= params.min_planarity * (1.0 - 1e-6));
        }
    }
});
