//! The ETAS model of random events and of a catalog that it simulates, with
//! random settings: an error or sound results, never a panic.

#![no_main]

include!("../../support/bytes.rs");
include!("../../support/special.rs");

use libfuzzer_sys::fuzz_target;
use seis_catalog::decluster::Events;
use seis_catalog::etas::{Fit, Model, Params, Region, SimulationParams, fit, simulate};

fn check(fit: &Fit) {
    for x in &fit.parameters[..10] {
        assert!(x.value.is_finite(), "{x:?}");
    }
    for (k, &p) in fit.background_probability.iter().enumerate() {
        let explained = !p.is_nan();
        assert!(!explained || (0.0..=1.0).contains(&p));
        assert_eq!(fit.parent[k] >= 0, fit.parent_probability[k] > 0.0);
        assert!(fit.n_aftershocks[k].is_finite());
        assert!(fit.expected_aftershocks[k] >= 0.0 && fit.expected_aftershocks[k].is_finite());
    }
}

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let params = Params {
        time_min: b.bool().then(|| b.f64(-1e8, 1e8)),
        time_max: b.bool().then(|| b.f64(-1e8, 1e8)),
        magnitude_bin: [0.0, 0.1, 0.3][b.below(3)],
        ..Params::default()
    };
    let mut corners = vec![[-1.0, 179.0], [-1.0, 181.0], [1.0, 181.0], [1.0, 179.0]];
    if b.bool() {
        for corner in &mut corners[..3] {
            *corner = [b.f64(-90.0, 90.0), b.f64(-360.0, 360.0)];
        }
    }
    let Ok(region) = Region::new(&corners) else {
        return;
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
    let (time, magnitude) = (column(0.0, 1e8), column(2.0, 7.0));
    let (latitude, longitude) = (column(-1.1, 1.1), column(178.9, 181.1));
    let events = Events {
        time: &time,
        latitude: &latitude,
        longitude: &longitude,
        magnitude: &magnitude,
    };
    if let Ok(fit) = fit(&events, 2.0, &region, &params) {
        check(&fit);
    }

    let model = Model {
        background_rate: b.f64(0.0, 0.1),
        k: b.f64(0.0, 0.5),
        alpha: b.f64(-1.0, 3.0),
        c: b.f64(0.0, 1e5),
        p: b.f64(0.0, 3.0),
        tau: match b.bool() {
            true => b.f64(0.0, 1e9),
            false => f64::INFINITY,
        },
        d: b.f64(0.0, 1e8),
        gamma: b.f64(-1.0, 3.0),
        q: b.f64(1.0, 4.0),
        b_value: b.f64(0.5, 2.0),
        reference_magnitude: 2.0,
    };
    let settings = SimulationParams {
        magnitude_max: b.f64(2.0, 8.0),
        seed: b.i64() as u64,
    };
    let (start, end) = (b.f64(-1e8, 1e8), b.f64(-1e8, 1e8));
    // (Millions of events take seconds.)
    if model.k * model.background_rate * (end - start) > 1e6 || n > 20 {
        return;
    }
    let Ok(s) = simulate(&model, &region, start, end, &events, &settings) else {
        return;
    };
    assert!(s.time.is_sorted() && s.time.iter().all(|t| (start..=end).contains(t)));
    for i in 0..s.time.len() {
        assert!((-90.0..=90.0).contains(&s.latitude[i]) && s.longitude[i].is_finite());
        assert!((2.0..=settings.magnitude_max).contains(&s.magnitude[i]));
        assert!(s.parent[i] < (n + i) as i64);
        assert!(s.parent[i] >= 0 || s.in_region[i]);
    }
    if s.time.len() < 200 {
        let own = Events {
            time: &s.time,
            latitude: &s.latitude,
            longitude: &s.longitude,
            magnitude: &s.magnitude,
        };
        if let Ok(fit) = fit(&own, 2.0, &region, &Params::default()) {
            check(&fit);
        }
    }
});
