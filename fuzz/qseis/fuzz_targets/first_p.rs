//! First P times of random models and points: an error or finite,
//! positive times of the requested shape, never a panic.

#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_qseis::first_p_times;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let Ok(model) = b.model() else { return };
    let params = b.params();
    let sources = b.points(-10.0, 2e4);
    let receivers = b.points(-10.0, 5e3);
    let distances = b.points(-10.0, 1e7);
    let dt = b.bool().then(|| b.f64(0.0, 1.0));
    let Ok(times) = first_p_times(&model, &sources, &receivers, &distances, &params, dt) else {
        return;
    };
    assert_eq!(
        times.shape(),
        [sources.len(), receivers.len(), distances.len()]
    );
    assert!(times.iter().all(|t| t.is_finite() && *t >= 0.0));
});
