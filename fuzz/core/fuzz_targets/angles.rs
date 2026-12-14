#![no_main]
//! Packed take-off angle words: unpack then pack gives the same words.

#[path = "common.rs"]
mod common;

use aseis_core::grid::angles::{pack, pack_split, unpack, unpack_split};
use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::Array3;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let word = f32::from_le_bytes([b.u8(), b.u8(), b.u8(), b.u8()]);
    let a = unpack(word);
    let _ = unpack(pack(a));
    let shape = (1 + b.below(4), 1 + b.below(6), 1 + b.below(6));
    let n = shape.0 * shape.1 * shape.2;
    // words that NonLinLoc writes: angles in range (azimuth -1 for a
    // reversed 2D ray) or the null angles of edge nodes
    let words = Array3::from_shape_vec(
        shape,
        (0..n)
            .map(|_| match b.below(8) {
                0 => pack(aseis_core::grid::NULL_ANGLES),
                k => pack(aseis_core::grid::TakeOff {
                    azimuth: if k == 1 { -1.0 } else { b.finite(0.0, 360.0) },
                    dip: b.finite(0.0, 180.0),
                    quality: b.below(16) as i64,
                }),
            })
            .collect(),
    )
    .unwrap();
    let (az, dip, q) = unpack_split(words.view());
    let back = pack_split(az.view(), dip.view(), q.view()).unwrap();
    assert_eq!(back.mapv(f32::to_bits), words.mapv(f32::to_bits));
    // any words: unpacking and packing is idempotent after one pass
    let any = Array3::from_shape_fn(shape, |_| {
        f32::from_bits(u32::from_le_bytes([b.u8(), b.u8(), b.u8(), b.u8()]))
    });
    let (az, dip, q) = unpack_split(any.view());
    let once = pack_split(az.view(), dip.view(), q.view()).unwrap();
    let (az, dip, q) = unpack_split(once.view());
    let twice = pack_split(az.view(), dip.view(), q.view()).unwrap();
    assert_eq!(once.mapv(f32::to_bits), twice.mapv(f32::to_bits));
    let free = (az.mapv(|v| v + b.f64(-1.0, 1.0)), dip.view(), q.view());
    let _ = pack_split(free.0.view(), free.1, free.2);
});
