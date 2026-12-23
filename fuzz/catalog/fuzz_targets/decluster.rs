//! Declustering of random events (at whole and at odd places, some values
//! NaN, infinite or huge) with random settings: an error, or clusters with
//! one main shock each, never a panic.

#![no_main]

include!("../../support/bytes.rs");
include!("../../support/special.rs");

use libfuzzer_sys::fuzz_target;
use seis_catalog::decluster::{Clusters, Events, Params, links, nearest_neighbors, windows};

fn check(found: &Clusters, n: usize) {
    assert_eq!((found.cluster_id.len(), found.is_mainshock.len()), (n, n));
    let mut mainshocks = vec![0; n];
    for (&id, &mainshock) in found.cluster_id.iter().zip(&found.is_mainshock) {
        mainshocks[id as usize] += usize::from(mainshock);
    }
    let clusters = found
        .cluster_id
        .iter()
        .max()
        .map_or(0, |&id| id as usize + 1);
    assert!(mainshocks[..clusters].iter().all(|&n| n == 1));
}

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let params = Params {
        tau_min: b.f64(1.0, 1e6),
        tau_max: b.f64(1e5, 1e7),
        p: b.f64(0.0, 1.0),
        xk: b.f64(0.0, 1.0),
        radius_factor: b.f64(0.0, 50.0),
        fractal_dimension: b.f64(0.1, 3.0),
        b_value: b.f64(0.0, 3.0),
        threshold: b.bool().then(|| b.f64(0.0, 1e-2)),
    };
    let completeness_magnitude = b.f64(-2.0, 6.0);
    let odd = b.bool();
    let mut column = |low: f64, high: f64, n: usize| -> Vec<f64> {
        let one = |b: &mut Bytes| match odd {
            true => b.f64(low, high),
            false => low + (high - low) * f64::from(b.u8()) / 255.0,
        };
        (0..n).map(|_| one(&mut b)).collect()
    };
    let n = column(0.0, 60.0, 1)[0];
    let n = if n.is_finite() {
        n.clamp(0.0, 60.0) as usize
    } else {
        0
    };
    let time = column(0.0, 1e8, n);
    let latitude = column(-90.0, 90.0, n);
    let longitude = column(-180.0, 180.0, n);
    let magnitude = column(-1.0, 9.0, n);
    let depth = column(0.0, 1e5, n);
    let events = Events {
        time: &time,
        latitude: &latitude,
        longitude: &longitude,
        magnitude: &magnitude,
    };
    if let Ok(found) = windows(&events) {
        check(&found, n);
    }
    if let Ok(found) = links(&events, &depth, completeness_magnitude, &params) {
        check(&found, n);
    }
    if let Ok(found) = nearest_neighbors(&events, &params) {
        check(&found.clusters, n);
        assert!(found.threshold > 0.0);
        for (j, &parent) in found.parent.iter().enumerate() {
            let eta = found.nearest_neighbor_distance[j];
            assert_eq!(parent < 0, eta.is_nan());
            if parent >= 0 {
                assert!(eta >= 0.0 && time[parent as usize] < time[j]);
            }
        }
    }
});
