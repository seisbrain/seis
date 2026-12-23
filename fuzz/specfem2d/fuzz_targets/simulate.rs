//! `simulate` on random meshes, materials, sources and receivers: an error,
//! or finite traces of the expected length. Every step that is let through is
//! stable, but for slanted edges that absorb, which no proof covers.

#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_specfem2d::{Error, simulate};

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
    match simulate(&mesh, &sources, &series, &probes, quantity, &settings) {
        Ok(out) => {
            let samples = (settings.steps - 1) / settings.every + 1;
            assert_eq!(out.len(), probes.len() * samples);
            assert!(out.iter().all(|v| v.is_finite()));
        }
        Err(e) => assert!(settings.absorbing[3] || !matches!(e, Error::Unstable { .. })),
    }
    let places: Vec<[f64; 2]> = probes
        .iter()
        .flat_map(|p| p.terms.iter().map(|t| t.0))
        .collect();
    for ends in places.windows(2) {
        let gap = mesh.gap(ends[0], ends[1]);
        assert!(gap.is_none_or(|t| (0.0..=1.0).contains(&t)));
    }
});
