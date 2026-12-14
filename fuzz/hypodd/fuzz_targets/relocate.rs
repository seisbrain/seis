#![no_main]
//! hypoDD on small tables with bad values and indices and random
//! parameters (few iterations).

#[path = "common.rs"]
mod common;

use aseis_hypodd::cluster::DataTypes;
use aseis_hypodd::relocate::{
    HypoddConfig, IterationSet, PhaseSelection, Solver, StartLocations, relocate,
};
use aseis_hypodd::velocity::LayeredModel;
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let (n_ev, n_st) = (b.below(10), b.below(8));
    let events = common::events(&mut b, n_ev);
    let stations = common::stations(&mut b, n_st);
    let use_ct = b.bool();
    let use_cc = !use_ct || b.bool();
    let n_ct = b.below(80);
    let ct = common::catalog_dt(&mut b, n_ct, n_ev, n_st);
    let n_cc = b.below(80);
    let cc = common::cross_dt(&mut b, n_cc, n_ev, n_st);
    let Ok(model) = LayeredModel::new(
        &[0.0, b.f64(0.5, 5.0).abs().max(0.1), 20.0],
        &[b.f64(3.0, 6.0), 6.0, 7.0],
        &[1.73, 1.73, 1.73],
    ) else {
        return;
    };
    let mut sets = Vec::new();
    for _ in 0..1 + b.below(2) {
        sets.push(IterationSet {
            niter: b.below(3),
            wt_ccp: b.f64(-1.0, 1.0),
            wt_ccs: b.f64(-1.0, 1.0),
            wr_cc: b.f64(-9.0, 8.0),
            wd_cc: b.f64(-9.0, 10.0),
            wt_ctp: b.f64(-1.0, 1.0),
            wt_cts: b.f64(-1.0, 1.0),
            wr_ct: b.f64(-9.0, 8.0),
            wd_ct: b.f64(-9.0, 10.0),
            damp: b.f64(0.0, 100.0),
        });
    }
    let config = HypoddConfig {
        data: match (use_ct, use_cc) {
            (true, true) => DataTypes::Both,
            (true, false) => DataTypes::Catalog,
            _ => DataTypes::Cross,
        },
        phases: [PhaseSelection::P, PhaseSelection::S, PhaseSelection::Both][b.below(3)],
        max_dist: b.f64(-9.0, 300.0),
        obs_cc: b.below(5),
        obs_ct: b.below(5),
        min_ds: b.f64(-9.0, 10.0),
        max_ds: b.f64(-9.0, 100.0),
        max_gap: b.f64(-9.0, 360.0),
        start: if b.bool() {
            StartLocations::Catalog
        } else {
            StartLocations::Centroid
        },
        solver: if b.bool() { Solver::Svd } else { Solver::Lsqr },
        remove_airquakes: b.bool(),
        iterations: sets,
        model,
        cluster: b.below(3),
        event_ids: if b.u8() < 32 { vec![1, 2] } else { Vec::new() },
        lsqr_errors: b.bool(),
    };
    let ct = use_ct.then(|| ct.view());
    let cc = use_cc.then(|| cc.view());
    let dbg = std::env::var("FUZZ_DEBUG").is_ok();
    if dbg {
        eprintln!("{events:?}\n{stations:?}\n{ct:?}\n{cc:?}\n{config:?}");
    }
    if let Ok(r) = relocate(events.view(), stations.view(), ct, cc, &config) {
        if dbg {
            eprintln!("{:?}", r.events);
        }
        assert_eq!(r.events.status.len(), n_ev);
        for (i, &s) in r.events.status.iter().enumerate() {
            if s == 0 {
                assert!(
                    r.events.lat[i].is_finite() && r.events.depth[i].is_finite(),
                    "{i} {:?} {:?} {:?}",
                    r.events.lat,
                    r.events.depth,
                    events
                );
            }
        }
    }
});
