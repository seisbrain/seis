#![no_main]
//! Value and take-off angle interpolation at arbitrary points of 2D and 3D
//! grids with arbitrary values.

#[path = "common.rs"]
mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::Array3;
use seis_core::grid::angles::{AngleValues, interp_angles, pack, resolve_2d_azimuth, unpack};
use seis_core::grid::interp::{interp_value, interp3, locate_cell};
use seis_core::grid::{GridGeometry, GridValues};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let two_d = b.bool();
    let shape = [
        if two_d { 1 } else { 1 + b.below(5) },
        1 + b.below(6),
        1 + b.below(6),
    ];
    let n: usize = shape.iter().product();
    let times = Array3::from_shape_vec(shape, (0..n).map(|_| b.f64(-1.0, 30.0)).collect()).unwrap();
    let narrow = times.mapv(|v| v as f32);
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
    let Ok(g) = GridGeometry::new(shape, origin, spacing) else {
        return;
    };
    let wide = GridValues::F64(times.view());
    let single = GridValues::F32(narrow.view());
    let angles = AngleValues::Packed(words.view());
    for _ in 0..8 {
        let p = [b.f64(-10.0, 10.0), b.f64(-10.0, 10.0), b.f64(-5.0, 5.0)];
        let v = interp_value(&g, |i| wide.get(i), p);
        // interp3 is also None next to invalid (negative or NaN) nodes
        if locate_cell(&g, p).is_none() {
            assert!(interp3(&g, |i| wide.get(i), p).is_none() && v.is_nan());
        }
        if v.is_infinite() {
            assert!(times.iter().any(|t| t.is_infinite()));
        }
        let _ = interp_value(&g, |i| single.get(i), p);
        if let Some(a) = interp_angles(&g, &angles, p, two_d) {
            let _ = resolve_2d_azimuth(a.azimuth, b.f64(-720.0, 720.0));
        }
    }
});
