//! The faults of random events (close together or anywhere, some values NaN,
//! infinite or huge) with random settings: an error or sound planes, each with
//! its events, never a panic.

#![no_main]

include!("../../support/bytes.rs");
include!("../../support/special.rs");

use libfuzzer_sys::fuzz_target;
use seis_catalog::faults::{Params, fault_planes};
use seis_catalog::planes::Events;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let params = Params {
        max_neighbors: b.below(40),
        max_separation: if b.bool() {
            f64::INFINITY
        } else {
            b.f64(0.0, 2000.0)
        },
        min_events: b.below(12),
        min_planarity: b.f64(0.0, 10.0),
        n_trials: b.below(12),
        min_plane_fraction: b.f64(0.0, 1.0),
        seed: b.i64() as u64,
        confidence_level: b.f64(0.0, 100.0),
        as_original: b.bool(),
    };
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
    let events = Events {
        time: &column(0.0, 1e8),
        latitude: &latitude,
        longitude: &longitude,
        depth: &column(0.0, 2000.0),
        major_error: &column(0.0, 100.0),
        minor_error: &column(0.0, 100.0),
        error_azimuth: &column(-360.0, 360.0),
        depth_error: &column(0.0, 200.0),
    };
    let Ok(planes) = fault_planes(&events, &params) else {
        return;
    };
    let found = planes.strike.len();
    assert_eq!(planes.plane_id.len(), n);
    assert!(
        planes
            .plane_id
            .iter()
            .all(|p| (-1..found as i64).contains(p))
    );
    for p in 0..found {
        let on = planes.plane_id.iter().filter(|x| **x == p as i64).count();
        assert_eq!(on, planes.n_events[p] as usize);
        assert!(on >= params.min_events);
        assert!((0.0..360.0).contains(&planes.strike[p]));
        assert!((0.0..=90.0).contains(&planes.dip[p]));
        assert!((0.0..=90.0).contains(&planes.normal_uncertainty[p]));
        assert!((params.min_plane_fraction..=1.0).contains(&planes.plane_fraction[p]));
        assert!(planes.thickness[p] >= 0.0);
        assert!(planes.planarity[p] >= params.min_planarity * (1.0 - 1e-6));
    }
    let left_out = planes.left_out_events.iter().zip(&planes.left_out_fraction);
    for (events, fraction) in left_out {
        assert!(*events as usize >= params.min_events);
        assert!((0.0..params.min_plane_fraction).contains(fraction));
    }
    for (plane, membership) in planes.plane_id.iter().zip(&planes.membership) {
        assert!(membership.is_nan() || (*plane >= 0 && (0.0..=1.0).contains(membership)));
    }
});
