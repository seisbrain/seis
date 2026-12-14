//! `TravelTimeGrid::validate` and `time` on random geometry, values and
//! query points: never panics; valid grids give finite times for finite
//! queries (except above the grid with the Error mode).

#![no_main]

mod common;

use aseis_growclust::{GridKind, GridValues, ShallowMode, TravelTimeGrid};
use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::Array3;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let kind = if b.bool() {
        GridKind::Volume
    } else {
        GridKind::Distance
    };
    let n = [1 + b.below(4), 1 + b.below(5), 1 + b.below(5)];
    let values: Vec<f64> = (0..n[0] * n[1] * n[2]).map(|_| b.f64(0.0, 30.0)).collect();
    let values = Array3::from_shape_vec(n, values).unwrap();
    let values32 = values.mapv(|v| v as f32);
    let origin = [b.f64(-20.0, 0.0), b.f64(-20.0, 0.0), b.f64(-3.0, 3.0)];
    let spacing = [b.f64(0.0, 10.0), b.f64(0.0, 10.0), b.f64(0.0, 10.0)];
    let scale = b.f64(0.5, 2.0);
    let grid = TravelTimeGrid {
        values: if b.bool() {
            GridValues::F64(values.view())
        } else {
            GridValues::F32(values32.view())
        },
        kind,
        origin,
        spacing,
        scale,
    };
    let valid = grid.validate().is_ok();
    for _ in 0..6 {
        let shallow = match b.below(4) {
            0 => ShallowMode::Flat,
            1 => ShallowMode::Reflect,
            2 => ShallowMode::Linear,
            _ => ShallowMode::Error,
        };
        let q = [
            b.f64(-50.0, 50.0),
            b.f64(-50.0, 50.0),
            b.f64(-5.0, 40.0),
            b.f64(-50.0, 50.0),
            b.f64(-50.0, 50.0),
        ];
        let t = grid.time(q[0], q[1], q[2], q[3], q[4], shallow);
        let small = q.iter().all(|v| v.abs() < 1e6);
        let above = q[2] < origin[2];
        if valid && small && !(above && shallow == ShallowMode::Error) {
            let t = t.expect("a finite query of a valid grid has a time");
            assert!(t.is_finite(), "{t}");
        }
    }
});
