#![no_main]
//! The event driver with arbitrary observations, offsets and parameters:
//! it must return a result or an error, never panic.

#[path = "common.rs"]
mod common;

use aseis_hash::{Events, HashParams, Observations, RaySource, focal_mechanisms};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = b.below(40);
    let n_events = b.below(5);
    // Mostly valid offsets, sometimes arbitrary ones.
    let offsets = if b.u8() < 220 {
        let mut cuts: Vec<i64> = (0..n_events.saturating_sub(1))
            .map(|_| b.below(n + 1) as i64)
            .collect();
        cuts.sort();
        let mut o = vec![0];
        o.extend(cuts);
        if n_events > 0 {
            o.push(n as i64);
        }
        ndarray::Array1::from(o)
    } else {
        let k = b.below(6);
        b.ints(k, -3, n as i64 + 3)
    };
    let azimuth = b.floats(n, -10.0, 370.0);
    let distance = b.floats(n, -1.0, 200.0);
    let polarity = b.ints(n, -2, 2);
    let impulsive = b.bools(n);
    let sp = b.floats(n, -2.0, 2.0);
    let stream = b.ints(offsets.len().saturating_sub(1), -5, 5);
    let params = HashParams {
        min_observations: b.below(12),
        max_azimuthal_gap: b.f64(0.0, 360.0),
        max_takeoff_gap: b.f64(0.0, 90.0),
        grid_spacing: [10.0, 20.0, 30.0, 0.5, f64::NAN][b.below(5)],
        n_trials: b.below(5),
        max_mechanisms: b.below(30),
        max_output: b.below(30),
        bad_fraction: b.f64(0.0, 1.0),
        max_distance: b.f64(0.0, 300.0),
        cutoff_angle: b.f64(0.0, 90.0),
        min_multiple_probability: b.f64(0.0, 1.0),
        use_sp_ratios: b.bool(),
        sp_noise: b.f64(0.0, 1.0),
        seed: b.u8() as u64,
        legacy_hash_v12: b.bool(),
    };
    let obs = Observations {
        azimuth: azimuth.view(),
        distance: distance.view(),
        polarity: polarity.view(),
        impulsive: impulsive.view(),
        log_sp_ratio: if b.bool() { Some(sp.view()) } else { None },
    };
    let events = Events {
        offsets: offsets.view(),
        stream: if b.bool() { Some(stream.view()) } else { None },
    };
    let m = if b.u8() < 240 { n } else { b.below(41) };
    let takeoff = b.floats(m, -10.0, 190.0);
    let sa = b.floats(n, 0.0, 20.0);
    let st = b.floats(n, 0.0, 20.0);
    let k = offsets.len().saturating_sub(1);
    let depth = b.floats(k, -5.0, 40.0);
    let depth_sigma = b.floats(k, -1.0, 10.0);
    let tables = [common::table()];
    let rays = if b.bool() {
        RaySource::Given {
            takeoff: takeoff.view(),
            azimuth_sigma: sa.view(),
            takeoff_sigma: st.view(),
        }
    } else {
        RaySource::Tables {
            tables: &tables,
            depth: depth.view(),
            depth_sigma: depth_sigma.view(),
        }
    };
    if let Ok(r) = focal_mechanisms(&obs, &events, &rays, &params) {
        assert_eq!(r.len() + 1, offsets.len());
        for i in 0..r.len() {
            let e = r.event(i);
            assert!(e.failure.is_some() || !e.mechanisms.is_empty());
        }
    }
});
