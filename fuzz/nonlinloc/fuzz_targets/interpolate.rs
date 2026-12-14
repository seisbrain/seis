#![no_main]
//! Travel-time and angle interpolation at arbitrary points of 2D and 3D
//! grids with arbitrary values.

#[path = "common.rs"]
mod common;

use aseis_nonlinloc::angles::{AngleValues, pack, unpack};
use aseis_nonlinloc::interp::interp_value;
use aseis_nonlinloc::{GridGeometry, GridValues, Station, TimeGridMode, TravelTimeGrid};
use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::Array3;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let two_d = b.bool();
    let shape = [
        if two_d { 1 } else { 1 + b.below(5) },
        1 + b.below(6),
        1 + b.below(6),
    ];
    let n: usize = shape.iter().product();
    let times = Array3::from_shape_vec(shape, (0..n).map(|_| b.f64(0.0, 30.0)).collect()).unwrap();
    let words = Array3::from_shape_vec(
        shape,
        (0..n)
            .map(|_| {
                pack(unpack(f32::from_bits(
                    u32::from(b.u8()) << 8 | u32::from(b.u8()),
                )))
            })
            .collect(),
    )
    .unwrap();
    let origin = [b.f64(-5.0, 5.0), b.f64(-5.0, 5.0), b.f64(-2.0, 2.0)];
    let spacing = [b.f64(0.01, 2.0), b.f64(0.01, 2.0), b.f64(0.01, 2.0)];
    let Ok(geometry) = GridGeometry::new(shape, origin, spacing) else {
        return;
    };
    let sta = Station {
        label: "S".into(),
        x: b.f64(-5.0, 5.0),
        y: b.f64(-5.0, 5.0),
        z: b.f64(-1.0, 1.0),
    };
    let mode = if two_d {
        TimeGridMode::Grid2D
    } else {
        TimeGridMode::Grid3D
    };
    let angles = b.bool().then(|| AngleValues::Packed(words.view()));
    let Ok(grid) = TravelTimeGrid::new(
        sta,
        "P",
        mode,
        geometry,
        GridValues::F64(times.view()),
        angles,
    ) else {
        return;
    };
    for _ in 0..8 {
        let (x, y, z) = (b.f64(-10.0, 10.0), b.f64(-10.0, 10.0), b.f64(-5.0, 5.0));
        if let Some(t) = grid.travel_time(x, y, z) {
            assert!(!t.is_infinite() || times.iter().any(|v| v.is_infinite()));
        }
        let _ = grid.take_off(x, y, z);
        let _ = grid.contains(x, y, z);
        let _ = interp_value(&geometry, |i| times[i], [x, y, z]);
    }
});
