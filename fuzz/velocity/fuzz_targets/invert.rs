//! `invert` on random layers, stations, events and picks: an error, or
//! finite results that keep the rules of the model.

#![no_main]

include!("../../support/bytes.rs");
include!("../../support/small.rs");

use libfuzzer_sys::fuzz_target;
use seis_velocity::{Events, Layers, Params, Picks, Stations, invert};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n_layers = b.below(6);
    let mut z = -3000.0;
    let mut depth = Vec::new();
    let [mut vp, mut vs, mut vp_uncertainty, mut vs_uncertainty] = [const { Vec::new() }; 4];
    let top_uncertainty = [b.finite(0.0, 5000.0) * f64::from(b.bool()); 6];
    for i in 0..n_layers {
        z += b.finite(0.01, 20000.0);
        depth.push(z);
        let v = b.finite(300.0, 1500.0) + 1000.0 * i as f64;
        vs.push(v);
        vp.push(v * b.finite(1.02, 4.0) + 500.0 * i as f64);
        vp_uncertainty.push(b.finite(0.0, 900.0));
        vs_uncertainty.push(b.finite(0.0, 300.0));
    }
    let n_stations = b.below(9);
    let place = |b: &mut Bytes, n: usize, low: f64, high: f64| {
        let mut column = |low: f64, high: f64| (0..n).map(|_| b.finite(low, high)).collect();
        let columns: [Vec<f64>; 3] = [
            column(39.6, 40.4),
            column(-112.5, -111.5),
            column(low, high),
        ];
        columns
    };
    let stations = place(&mut b, n_stations, -500.0, 3000.0);
    let n_events = b.below(4);
    let events = place(&mut b, n_events, -1000.0, 30000.0);
    let mut offsets = vec![0];
    let [mut station, mut phase] = [const { Vec::new() }; 2];
    let [mut time, mut uncertainty] = [const { Vec::new() }; 2];
    for _ in 0..n_events {
        for _ in 0..b.below(12) {
            station.push(b.below(n_stations.max(1)) as i64);
            phase.push(b.below(2) as i64);
            time.push(b.finite(-1.0, 30.0));
            uncertainty.push(b.finite(0.0, 1.0));
        }
        offsets.push(time.len() as i64);
    }
    // Now and then a value that is none.
    for column in [&mut time, &mut uncertainty, &mut vp, &mut vs_uncertainty] {
        let i = b.below(8 * column.len());
        if i < column.len() {
            column[i] = b.f64(-1.0, 1.0);
        }
    }
    let params = Params {
        delay_uncertainty: b.finite(0.0, 1.0),
        low_velocity_layers: b.bool(),
        n_trials: b.below(3),
        seed: b.below(100) as u64,
    };
    let layers = Layers {
        depth: &depth,
        vp: &vp,
        vs: &vs,
        vp_uncertainty: &vp_uncertainty,
        vs_uncertainty: &vs_uncertainty,
        top_uncertainty: &top_uncertainty[..n_layers],
    };
    let of_stations = Stations {
        latitude: &stations[0],
        longitude: &stations[1],
        elevation: &stations[2],
    };
    let of_events = Events {
        latitude: &events[0],
        longitude: &events[1],
        depth: &events[2],
        offsets: &offsets,
    };
    let picks = Picks {
        station: &station,
        phase: &phase,
        time: &time,
        uncertainty: &uncertainty,
    };
    let Ok(out) = invert(&layers, &of_stations, &of_events, &picks, &params) else {
        return;
    };
    for v in &out.velocity {
        assert!(v.iter().all(|v| v.is_finite() && *v > 0.0), "{v:?}");
        let slower = v.windows(2).any(|v| v[1] < v[0] * (1.0 - 2e-6));
        assert!(params.low_velocity_layers || !slower, "{v:?}");
    }
    assert!(
        out.velocity[0]
            .iter()
            .zip(&out.velocity[1])
            .all(|(p, s)| s < p)
    );
    for column in [
        &out.time,
        &out.latitude,
        &out.longitude,
        &out.depth,
        &out.predicted,
    ] {
        assert!(column.iter().all(|v| v.is_finite()), "{column:?}");
    }
    assert!(out.uncertainty.iter().all(|e| *e > 0.0 && e.is_finite()));
    let doubt = &out.velocity_uncertainty;
    assert!(
        doubt.iter().flatten().all(|e| *e >= 0.0 && e.is_finite()),
        "{doubt:?}"
    );
});
