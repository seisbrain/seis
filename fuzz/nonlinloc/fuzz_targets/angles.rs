#![no_main]
//! Angle grids from arbitrary travel times (Grid2Time's angle grids; the
//! packed words themselves are fuzzed in `fuzz/core`).

#[path = "common.rs"]
mod common;

use aseis_nonlinloc::angles::{angles_from_times, pack_split, unpack_split};
use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::Array3;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let shape = (1 + b.below(4), 1 + b.below(6), 1 + b.below(6));
    let n = shape.0 * shape.1 * shape.2;
    let times =
        Array3::from_shape_vec(shape, (0..n).map(|_| b.f64(0.0, 20.0) as f32).collect()).unwrap();
    let spacing = [b.f64(0.01, 2.0), b.f64(0.01, 2.0), b.f64(0.01, 2.0)];
    let g = angles_from_times(times.view(), spacing, b.bool());
    // unpacking then packing gives the same words (null angles via NaN)
    let (az, dip, q) = unpack_split(g.packed.view());
    let back = pack_split(az.view(), dip.view(), q.view()).unwrap();
    assert_eq!(back.mapv(f32::to_bits), g.packed.mapv(f32::to_bits));
});
