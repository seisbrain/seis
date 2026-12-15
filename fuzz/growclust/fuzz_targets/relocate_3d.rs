//! `relocate_3d` on random events, stations, differential times, grids or
//! tables, projections and options: never panics, and returns one row per
//! event.

#![no_main]

mod common;

use aseis_growclust::{
    Datum, DiffTimes, Events, GridKind, GridValues, GrowClust3DOptions, Projection, ShallowMode,
    StationGrids, Stations, TravelTimeGrid, TravelTimeModel, relocate_3d,
};
use common::{Bytes, small_config, tables};
use libfuzzer_sys::fuzz_target;
use ndarray::Array3;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let nq = b.below(7);
    let ns = b.below(4);
    let nd = b.below(50);
    // The scene near -117 degrees, or straddling the antimeridian in either
    // longitude convention.
    let (lon0, convention) = match b.below(3) {
        0 => (-117.0, 0.0),
        1 => (180.0, 0.0),
        _ => (180.0, 360.0),
    };
    let wrap = |l: f64| {
        if convention > 0.0 {
            l.rem_euclid(360.0)
        } else {
            (l + 180.0).rem_euclid(360.0) - 180.0
        }
    };
    let time = b.floats(nq, 0.0, 1e9);
    let lat = b.floats(nq, 35.98, 36.02);
    let lon = b.floats(nq, lon0 - 0.02, lon0 + 0.02).mapv(wrap);
    let depth = b.floats(nq, -1.0, 15.0);
    let slat = b.floats(ns, 35.9, 36.1);
    let slon = b.floats(ns, lon0 - 0.1, lon0 + 0.1).mapv(wrap);
    let elev = b.floats(ns, 0.0, 2000.0);
    let ev1 = b.ints(nd, -1, nq as i64);
    let ev2 = b.ints(nd, -1, nq as i64);
    let station = b.ints(nd, -1, ns as i64);
    let phase = b.ints(nd, 0, 3);
    let dt = b.floats(nd, -1.0, 1.0);
    let rxcor = b.floats(nd, 0.0, 1.0);
    let mut cfg = small_config();
    b.config(&mut cfg);
    if b.u8() < 230 {
        cfg.datum = Datum::Zero;
    }
    let opts = GrowClust3DOptions {
        maxlink: b.below(5),
        nbeststa: b.below(30),
        torgdifmax: b.f64(0.0, 20.0),
        shallow: match b.below(4) {
            0 => ShallowMode::Flat,
            1 => ShallowMode::Reflect,
            2 => ShallowMode::Linear,
            _ => ShallowMode::Error,
        },
    };
    // GrowClust3D's PROJ frames, or NonLinLoc's (the shared projection
    // reads both).
    let rot = b.f64(-90.0, 90.0);
    let kind = b.below(7);
    let proj = match kind {
        0..4 => Projection::from_proj_names(
            ["tmerc", "aeqd", "merc", "lcc"][kind],
            "WGS84",
            36.0,
            lon0,
            rot,
            Some((35.0, 37.0)),
        ),
        _ => Projection::from_nll_trans(&format!(
            "{} 36 {lon0} {rot}",
            ["SIMPLE", "SDC", "AZIMUTHAL_EQUIDIST WGS-84"][kind - 4]
        )),
    };
    let Ok(mut proj) = proj else {
        return;
    };
    if b.u8() > 200 {
        // A UTM-style frame (transverse Mercator only).
        let (k0, fe) = (b.f64(0.9, 1.1), b.f64(-600.0, 600.0));
        match proj.clone().with_scale_and_false_easting(k0, fe) {
            Ok(p) => proj = p,
            Err(_) => return,
        }
    }
    // Up to two grids (a volume and a distance grid) with random values.
    let vol = Array3::from_shape_fn((4, 4, 4), |_| b.f64(0.0, 10.0));
    let dist = Array3::from_shape_fn((1, 5, 4), |_| b.f64(0.0, 10.0)).mapv(|v| v as f32);
    let spacing = [b.f64(0.5, 5.0), b.f64(0.5, 5.0), b.f64(0.5, 5.0)];
    let grids = StationGrids {
        grids: vec![
            TravelTimeGrid {
                values: GridValues::F64(vol.view()),
                kind: GridKind::Volume,
                origin: [-10.0, -10.0, b.f64(-1.0, 1.0)],
                spacing,
                scale: 1.0,
            },
            TravelTimeGrid {
                values: GridValues::F32(dist.view()),
                kind: GridKind::Distance,
                origin: [0.0, 0.0, 0.0],
                spacing,
                scale: b.f64(1.0, 2.0),
            },
        ],
        p: (0..ns + usize::from(b.u8() == 255))
            .map(|_| [None, Some(0), Some(1), Some(2)][b.below(4)])
            .collect(),
        s: (0..ns)
            .map(|_| [None, Some(0), Some(1)][b.below(3)])
            .collect(),
    };
    let model = if b.bool() {
        TravelTimeModel::Tables(tables())
    } else {
        TravelTimeModel::Grids(&grids)
    };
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
    if let Ok(out) = relocate_3d(&events, &stations, &dts, model, &proj, &cfg, &opts) {
        assert_eq!(out.events.lat.len(), nq);
        assert_eq!(out.summary.n_events, nq);
        // Longitudes come back in the input's convention.
        for (q, l) in out.events.lon.iter().enumerate() {
            assert!((l - lon[q]).abs() < 10.0, "{l} vs {}", lon[q]);
        }
    }
});
