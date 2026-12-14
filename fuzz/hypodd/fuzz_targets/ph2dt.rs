#![no_main]
//! ph2dt on small tables with bad values, bad indices and odd parameters.

#[path = "common.rs"]
mod common;

use aseis_hypodd::ph2dt::{Ph2dtConfig, ph2dt};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let (n_ev, n_st) = (b.below(12), b.below(8));
    let n_pk = b.below(80);
    let events = common::events(&mut b, n_ev);
    let stations = common::stations(&mut b, n_st);
    let picks = common::picks(&mut b, n_pk, n_ev, n_st);
    let config = Ph2dtConfig {
        min_weight: b.f64(-0.5, 1.0),
        max_dist: b.f64(0.0, 200.0),
        max_sep: b.f64(0.0, 20.0),
        max_ngh: b.below(12),
        min_lnk: b.below(10),
        min_obs: b.below(10),
        max_obs: b.below(20),
    };
    if let Ok(r) = ph2dt(events.view(), stations.view(), picks.view(), &config) {
        assert_eq!(r.status.len(), n_ev);
        assert!(r.dt.ev1.iter().all(|&e| (e as usize) < n_ev));
    }
});
