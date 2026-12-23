//! The association and relocation (`associate`) of fuzzed stations, picks,
//! settings and models: an error or a consistent result, never a panic.
#![no_main]

mod common;

use std::sync::Arc;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::Array1;
use seis_real::{Config, Model, Picks, Row, Station, Table, associate};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let n_st = b.below(8);
    let stations: Vec<Station> = (0..n_st)
        .map(|i| Station {
            latitude: b.f64(42.0, 42.6),
            longitude: b.f64(13.0, 13.6),
            elevation: b.f64(-0.5, 2.0),
            network: if b.bool() { "IV".into() } else { "X".into() },
            code: format!("S{}", i % 5),
        })
        .collect();
    let c = Config {
        search_radius: if b.bool() {
            Some(b.f64(0.0, 0.3))
        } else {
            None
        },
        grid_spacing: if b.bool() {
            Some(b.f64(0.005, 0.1))
        } else {
            None
        },
        max_depth: b.f64(0.0, 25.0),
        depth_spacing: b.f64(0.5, 10.0),
        min_interevent_time: b.f64(0.0, 10.0),
        max_gap: b.f64(0.0, 360.0),
        association_cutoff_distance: if b.bool() {
            Some(b.f64(0.0, 2.0))
        } else {
            None
        },
        search_center: if b.bool() {
            Some((b.f64(42.0, 42.6), b.f64(13.0, 13.6)))
        } else {
            None
        },
        latitude_center: if b.bool() {
            Some(b.f64(-80.0, 80.0))
        } else {
            None
        },
        vp0: if b.bool() {
            Some(b.f64(1.0, 8.0))
        } else {
            None
        },
        vs0: if b.bool() {
            Some(b.f64(0.5, 5.0))
        } else {
            None
        },
        use_elevation: b.bool(),
        n_p_picks: b.below(4),
        n_s_picks: b.below(4),
        n_picks: b.below(8),
        n_p_and_s_picks: b.below(4),
        std0: b.f64(0.0, 3.0),
        dtps: b.f64(-1.0, 1.0),
        nrt: b.f64(0.1, 3.0),
        drt: b.f64(0.0, 2.0),
        nxd: b.bool().then(|| b.f64(0.0, 2.0)),
        rsel: b.f64(0.1, 8.0),
        sanum: b.below(60),
        seed: b.u8() as u64,
        legacy_real: b.bool(),
        ..Config::default()
    };
    let n_pk = b.below(100);
    let mut time = Vec::with_capacity(n_pk);
    let mut station = Vec::with_capacity(n_pk);
    let mut phase = Vec::with_capacity(n_pk);
    let mut weight = Vec::with_capacity(n_pk);
    for _ in 0..n_pk {
        time.push(if b.u8() == 0 {
            2_800_000.0
        } else {
            b.f64(0.0, 200.0)
        });
        station.push(b.below(n_st + 2) as i64 - 1);
        phase.push(if b.u8() == 7 { 2 } else { (b.u8() & 1) as i64 });
        weight.push(b.f64(0.0, 1.0));
    }
    let model = if b.bool() {
        Model::Homogeneous {
            vp: b.f64(1.0, 8.0),
            vs: b.f64(0.5, 5.0),
        }
    } else {
        let mut rows = Vec::new();
        let x0 = if b.bool() { 0.0 } else { 0.01 };
        for iz in 0..=25 {
            for ix in 0..120 {
                let (x, z) = (x0 + 0.01 * ix as f64, iz as f64);
                let r = (x * 111.19).hypot(z).max(1e-9);
                rows.push(Row {
                    distance: x,
                    depth: z,
                    p_time: r / 6.0,
                    s_time: r / 3.5,
                    p_ray_parameter: x * 111.19 * 111.19 / r / 6.0,
                    s_ray_parameter: x * 111.19 * 111.19 / r / 3.5,
                    p_vertical_slowness: z / r / 6.0,
                    s_vertical_slowness: z / r / 3.5,
                });
            }
        }
        match Table::new(rows, None, false) {
            Ok(t) => Model::Table(Arc::new(t)),
            Err(_) => return,
        }
    };
    let (time, station, phase, weight) = (
        Array1::from(time),
        Array1::from(station),
        Array1::from(phase),
        Array1::from(weight),
    );
    let picks = Picks {
        time: time.view(),
        station: station.view(),
        phase: phase.view(),
        weight: weight.view(),
    };
    if let Ok(out) = associate(&stations, picks, &model, &c) {
        for e in &out.events {
            assert!(e.picks.len() >= 2);
            assert!(e.picks.iter().all(|p| p.row < n_pk && p.station < n_st));
        }
        assert!(
            out.events
                .windows(2)
                .all(|w| w[0].grid_time <= w[1].grid_time)
        );
    }
});
