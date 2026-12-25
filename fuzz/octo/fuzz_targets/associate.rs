//! The association (`associate`) of fuzzed picks, stations, settings and
//! models: an error or a consistent result, never a panic.
#![no_main]

mod common;

use std::sync::Arc;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::Array1;
use seis_octo::{
    Config, Homogeneous, Picks, Solver, Station, StationTables, TableModel, TravelTimeTable,
    VelocityModel, associate,
};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n_st = b.below(8);
    let stations: Vec<Station> = (0..n_st)
        .map(|_| Station {
            x: b.f64(-30.0, 30.0),
            y: b.f64(-30.0, 30.0),
            z: b.f64(-2.0, 2.0),
            p_residual: if b.bool() { b.f64(-1.0, 1.0) } else { 0.0 },
            s_residual: 0.0,
        })
        .collect();
    let mut c = Config::new(
        (b.f64(-60.0, 0.0), b.f64(0.0, 60.0)),
        (b.f64(-60.0, 0.0), b.f64(0.0, 60.0)),
        (b.f64(-2.0, 0.0), b.f64(0.0, 40.0)),
        b.f64(0.0, 60.0),
    );
    c.n_picks = b.below(8) as u32;
    c.n_p_picks = b.below(4) as u32;
    c.n_s_picks = b.below(4) as u32;
    c.n_p_and_s_picks = b.below(4) as u32;
    c.time_slicing = b.f64(1.0, 200.0);
    c.min_node_size = b.f64(0.5, 20.0);
    c.min_node_size_location = b.f64(0.5, 5.0);
    c.pick_match_tolerance = b.f64(0.0, 3.0);
    c.min_interevent_time = b.f64(0.0, 5.0);
    c.exponential_edt = b.bool();
    c.max_pick_overlap = b.below(6) as u32;
    c.refinement_iterations = b.below(4) as u32;
    c.queue_memory_protection_dfs_size = b.below(64) as u32;
    c.location_split_depth = b.below(8) as u32;
    c.location_split_return = b.below(6) as u32;
    c.min_pick_fraction = b.f64(0.0, 1.0);
    c.legacy_pyocto = b.bool();
    let n_pk = b.below(120);
    let mut time = Vec::with_capacity(n_pk);
    let mut station = Vec::with_capacity(n_pk);
    let mut phase = Vec::with_capacity(n_pk);
    for _ in 0..n_pk {
        time.push(if b.u8() == 0 {
            f64::NAN
        } else {
            b.f64(0.0, 400.0)
        });
        station.push(b.below(n_st + 2) as i64 - 1);
        phase.push(if b.u8() == 7 { 2 } else { (b.u8() & 1) as i64 });
    }
    let model = match b.below(3) {
        0 => VelocityModel::Homogeneous(Homogeneous::new(
            b.f64(1.0, 8.0),
            b.f64(0.5, 5.0),
            b.f64(0.0, 3.0),
        )),
        k => {
            let Ok(t) = TravelTimeTable::from_velocities(
                &[6.0; 15],
                &[3.5; 15],
                b.f64(1.0, 6.0),
                (20, 16),
                0,
                Solver::PodvinLecomte,
            ) else {
                return;
            };
            let t = Arc::new(t);
            if k == 1 {
                let datum = b.f64(-3.0, 3.0);
                VelocityModel::Table(TableModel {
                    datum,
                    ..TableModel::new(t, b.f64(0.0, 3.0))
                })
            } else {
                VelocityModel::StationTables(StationTables {
                    tables: vec![t; n_st],
                    n_padding: b.below(3) as u32,
                    tolerance: b.f64(0.0, 3.0),
                    association_cutoff_distance: 1e9,
                    location_cutoff_distance: 1e9,
                })
            }
        }
    };
    let (time, station, phase) = (
        Array1::from(time),
        Array1::from(station),
        Array1::from(phase),
    );
    let picks = Picks {
        time: time.view(),
        station: station.view(),
        phase: phase.view(),
    };
    if let Ok(out) = associate(&stations, picks, &c, &model, &model) {
        assert_eq!(out.n_picks.iter().sum::<usize>(), out.assignment_pick.len());
        assert!(
            out.assignment_pick
                .iter()
                .all(|&p| p < n_pk && station[p] >= 0)
        );
        assert!(out.time.windows(2).all(|w| w[0] <= w[1]));
    }
});
