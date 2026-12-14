//! `relocate_with_tables` on random events, stations and differential
//! times, with random parameters: never panics, and returns one row per
//! event.

#![no_main]

mod common;

use aseis_growclust::{DiffTimes, Events, Stations, relocate_with_tables};
use common::{Bytes, small_config, tables};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let nq = b.below(7);
    let ns = b.below(5);
    let nd = b.below(60);
    let time = b.floats(nq, 0.0, 1e9);
    let lat = b.floats(nq, 34.9, 35.1);
    let lon = b.floats(nq, -117.1, -116.9);
    let depth = b.floats(nq, -2.0, 25.0);
    let slat = b.floats(ns, 34.7, 35.3);
    let slon = b.floats(ns, -117.3, -116.7);
    let elev = b.floats(ns, -100.0, 3000.0);
    let nd2 = nd + usize::from(b.u8() == 255);
    let ev1 = b.ints(nd, -1, nq as i64);
    let ev2 = b.ints(nd, -1, nq as i64);
    let station = b.ints(nd, -1, ns as i64);
    let phase = b.ints(nd, 0, 3);
    let dt = b.floats(nd2, -2.0, 2.0);
    let rxcor = b.floats(nd, 0.0, 1.0);
    let mut cfg = small_config();
    b.config(&mut cfg);
    let events = Events {
        time: time.view(),
        lat: lat.view(),
        lon: lon.view(),
        depth: depth.view(),
    };
    let stations = Stations {
        lat: slat.view(),
        lon: slon.view(),
        elev: elev.view(),
    };
    let dts = DiffTimes {
        ev1: ev1.view(),
        ev2: ev2.view(),
        station: station.view(),
        phase: phase.view(),
        dt: dt.view(),
        rxcor: rxcor.view(),
    };
    if let Ok(out) = relocate_with_tables(&events, &stations, &dts, tables(), &cfg) {
        assert_eq!(out.events.lat.len(), nq);
        assert_eq!(out.summary.n_events, nq);
    }
});
