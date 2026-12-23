//! `simulate` on random meshes, materials, sources and receivers: an error,
//! or finite traces of the expected length.

#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_specfem2d::simulate;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let Some(mesh) = b.mesh() else { return };
    let settings = b.settings(&mesh);
    let sources: Vec<_> = (0..b.below(3)).map(|_| b.source(settings.waves)).collect();
    let probes: Vec<_> = (0..b.below(4)).map(|_| b.probe()).collect();
    let series: Vec<f64> = (0..sources.len() * settings.steps)
        .map(|k| if k % 7 == 0 { b.f64(-1.0, 1.0) } else { 0.0 })
        .collect();
    let quantity = b.quantity();
    if let Ok(out) = simulate(&mesh, &sources, &series, &probes, quantity, &settings) {
        let samples = (settings.steps - 1) / settings.every + 1;
        assert_eq!(out.len(), probes.len() * samples);
        assert!(out.iter().all(|v| v.is_finite()));
    }
});
