#![no_main]
//! The location driver with arbitrary picks, offsets and parameters
//! (`vp_vs_ratio` included) on fixed small grids, with or without the S
//! grids: a result or an error, never a panic.

#[path = "common.rs"]
mod common;

use std::sync::OnceLock;

use aseis_nonlinloc::{
    DuplicatePolicy, Events, GridGeometry, Layer, LocateConfig, Method, ModelGridType,
    OctTreeParams, Picks, Search, Station, TimeGrid, TimeGridMode, TimeGridOptions, WaveType,
    grid2time, locate_events, vel2grid,
};
use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::Array1;

const LABELS: [&str; 4] = ["A", "B", "C", "D"];

fn grids() -> &'static Vec<TimeGrid> {
    static G: OnceLock<Vec<TimeGrid>> = OnceLock::new();
    G.get_or_init(|| {
        let g = GridGeometry::new([2, 31, 13], [0.0, 0.0, -1.0], [1.0; 3]).unwrap();
        let layers = [
            Layer::constant(-1.0, 5.0, 2.9),
            Layer::constant(5.0, 6.5, 3.7),
        ];
        let opts = TimeGridOptions {
            mode: TimeGridMode::Grid2D,
            angles: true,
            ..Default::default()
        };
        let stations: Vec<Station> = LABELS
            .iter()
            .zip([(0.0, 0.0), (10.0, 0.0), (0.0, 10.0), (10.0, 10.0)])
            .map(|(l, (x, y))| Station {
                label: l.to_string(),
                x,
                y,
                z: 0.0,
            })
            .collect();
        let mut out = Vec::new();
        for (phase, wave) in [("P", WaveType::P), ("S", WaveType::S)] {
            let m = vel2grid(&layers, &g, wave, ModelGridType::SlowLen).unwrap();
            out.extend(
                grid2time(m.view(), &g, phase, &stations, &opts)
                    .unwrap()
                    .into_iter()
                    .map(|r| r.unwrap()),
            );
        }
        out
    })
}

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n = b.below(24);
    let n_events = b.below(4);
    let offsets: Vec<i64> = if b.u8() < 230 {
        let mut cuts: Vec<i64> = (0..n_events.saturating_sub(1))
            .map(|_| b.below(n + 1) as i64)
            .collect();
        cuts.sort();
        let mut o = vec![0];
        o.extend(cuts);
        if n_events > 0 {
            o.push(n as i64);
        }
        o
    } else {
        (0..=n_events).map(|_| b.below(n + 3) as i64 - 1).collect()
    };
    let phases = ["P", "S", "*P", "Pg", "X", "$", ""];
    let station: Vec<String> = (0..n)
        .map(|_| {
            if b.u8() < 245 {
                LABELS[b.below(4)].to_string()
            } else {
                "Z".into()
            }
        })
        .collect();
    let phase: Vec<String> = (0..n)
        .map(|_| phases[b.below(phases.len())].to_string())
        .collect();
    let instrument: Vec<String> = (0..n)
        .map(|_| {
            if b.u8() < 240 {
                "?".into()
            } else {
                "*R".into()
            }
        })
        .collect();
    let time = Array1::from_iter((0..n).map(|_| 1e9 + b.f64(0.0, 10.0)));
    let error = Array1::from_iter((0..n).map(|_| b.f64(0.01, 0.5)));
    let weight = Array1::from_iter((0..n).map(|_| b.f64(0.0, 2.0)));
    let offsets = Array1::from(offsets);
    let stream =
        Array1::from_iter((0..offsets.len().saturating_sub(1)).map(|_| b.u8() as i64 - 100));
    let picks = Picks {
        station: &station,
        phase: &phase,
        time: time.view(),
        error: error.view(),
        weight: b.bool().then(|| weight.view()),
        instrument: b.bool().then_some(instrument.as_slice()),
    };
    let events = Events {
        offsets: offsets.view(),
        stream: b.bool().then(|| stream.view()),
    };
    let Ok(grid) = GridGeometry::new(
        [2 + b.below(8), 2 + b.below(8), 2 + b.below(6)],
        [b.f64(-2.0, 5.0), b.f64(-2.0, 5.0), b.f64(-1.0, 3.0)],
        [b.f64(0.2, 2.0), b.f64(0.2, 2.0), b.f64(0.2, 2.0)],
    ) else {
        return;
    };
    let mut c = LocateConfig::with_defaults(grid);
    c.search = if b.bool() {
        Search::OctTree(OctTreeParams {
            init_num_cells: [1 + b.below(3), 1 + b.below(3), 1 + b.below(3)],
            min_node_size: b.f64(0.01, 1.0),
            max_num_nodes: b.below(400),
            num_scatter: b.below(40),
            stop_on_min_node_size: b.bool(),
        })
    } else {
        Search::Grid {
            num_scatter: b.below(40),
        }
    };
    c.method = [
        Method::Edt,
        Method::EdtOtWt,
        Method::EdtOtWtMl,
        Method::GauAnalytic,
    ][b.below(4)];
    c.gaussian.sigma_t = b.f64(0.0, 0.5);
    c.gaussian.corr_len = b.f64(0.0, 5.0);
    if b.bool() {
        c.gaussian2 = None;
    }
    c.min_num_arrivals = b.below(6);
    c.max_num_arrivals = b.below(30);
    c.min_num_s_arrivals = b.below(3);
    c.duplicates = [
        DuplicatePolicy::RejectAll,
        DuplicatePolicy::RejectSameTime,
        DuplicatePolicy::Keep,
    ][b.below(3)];
    c.keep_scatter = b.bool();
    c.keep_pdf = b.bool();
    c.legacy_nonlinloc = b.bool();
    c.max_dist_sta_grid = b.f64(0.0, 100.0);
    // S times from P grids (an invalid ratio is an error), with or
    // without S grids
    c.vp_vs_ratio = b.bool().then(|| b.f64(-1.0, 3.0));
    let p_only = b.bool();
    let views: Vec<_> = grids()
        .iter()
        .filter(|g| !p_only || g.phase == "P")
        .map(TimeGrid::view)
        .collect();
    if let Ok(out) = locate_events(&picks, &events, &views, &c) {
        assert_eq!(out.len(), offsets.len() - 1);
        let _ = aseis_nonlinloc::Locations::from_events(&out, c.legacy_nonlinloc);
    }
});
