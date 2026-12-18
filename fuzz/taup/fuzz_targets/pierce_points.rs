//! Fuzzed queries of `pierce_points_by`, as `pierce_points_arrays` makes them, with fuzzed extra depths:
//! an error or finite points, by query and arrival, each ray from the
//! source, never a panic. Pierce points are interpolated between the
//! model's sampled rays, so they need not run forward: near a turn just
//! below an extra depth they can step back a little, as in ObsPy
//! (`tests/taup/test_taup_paths.py::test_pierce_points_step_back_as_obspy`);
//! ray paths do run forward (`ray_paths`).
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_taup::{Query, builtin, pierce_points_by};

const PHASES: &[&str] = &[
    "ttp", "ttbasic", "P", "S", "Pn", "Sg", "PcP", "PKiKP", "PKIKP", "Pdiff", "pP", "sS", "P'P'",
    "2kmps", "PvmP", "P^410P", "P410s", "Pb", "SKKS", "Sdiff", "PKJKP",
];

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let model = builtin(["iasp91", "ak135", "prem"][b.below(3)]).unwrap();
    let n = b.below(6);
    let queries: Vec<Query> = (0..n)
        .map(|_| Query {
            source_depth: b.f64(0.0, 800.0),
            receiver_depth: if b.bool() { 0.0 } else { b.f64(0.0, 100.0) },
            distance: b.f64(-200.0, 400.0),
        })
        .collect();
    let phases: Vec<String> = (0..1 + b.below(3))
        .map(|_| PHASES[b.below(PHASES.len())].to_string())
        .collect();
    let max_points = if b.bool() { usize::MAX } else { b.below(400) };
    let extra: Vec<f64> = (0..b.below(4)).map(|_| b.f64(-10.0, 7000.0)).collect();
    let out = pierce_points_by(&model, n, |k| queries[k], &phases, &extra, max_points);
    check(out, n, model.radius());
});

fn check(out: seis_taup::Result<seis_taup::Paths>, n: usize, radius: f64) {
    let Ok(p) = out else { return };
    let rows = &p.arrivals.rows;
    assert_eq!(p.starts.len(), rows.len() + 1);
    assert_eq!(*p.starts.last().unwrap(), p.points.len());
    assert!(rows.windows(2).all(|w| w[0].index <= w[1].index));
    for (i, row) in rows.iter().enumerate() {
        assert!(row.index < n && row.time.is_finite());
        let pts = &p.points[p.starts[i]..p.starts[i + 1]];
        assert!(!pts.is_empty() && pts[0].time == 0.0 && pts[0].dist == 0.0);
        for x in pts {
            assert!(x.time.is_finite() && x.dist.is_finite() && x.ray_param.is_finite());
            assert!((0.0..=radius).contains(&x.depth));
        }
    }
}
