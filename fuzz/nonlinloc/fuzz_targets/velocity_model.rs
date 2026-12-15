#![no_main]
//! 3D velocity models: arbitrary velocities (NaN, infinities, zeros,
//! negatives), spacings, strides and float types converted to model grids;
//! every finite positive model converts to `spacing / v` node by node and
//! anything else is an error, never a panic.

#[path = "common.rs"]
mod common;

use aseis_nonlinloc::GridValues;
use aseis_nonlinloc::velocity::{ModelGridType, model_from_velocity};
use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::{Array3, s};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let shape = (1 + b.below(4), 1 + b.below(5), 1 + b.below(6));
    let n = shape.0 * shape.1 * shape.2;
    let v = Array3::from_shape_vec(shape, (0..n).map(|_| b.f64(-1.0, 9.0)).collect()).unwrap();
    let dx = b.f64(0.0, 3.0);
    let t = ModelGridType::ALL[b.below(ModelGridType::ALL.len())];
    // a reversed, strided view of the same values
    let view = if b.bool() {
        v.slice(s![..;-1, .., ..;2])
    } else {
        v.view()
    };
    let narrow = view.mapv(|x| x as f32);
    let (out, wide) = if b.bool() {
        let widened = narrow.mapv(f64::from);
        (
            model_from_velocity(GridValues::F32(narrow.view()), dx, t),
            widened,
        )
    } else {
        (
            model_from_velocity(GridValues::F64(view), dx, t),
            view.to_owned(),
        )
    };
    let ok = dx.is_finite() && dx > 0.0 && wide.iter().all(|x| x.is_finite() && *x > 0.0);
    match out {
        Ok(m) => {
            assert!(ok);
            assert_eq!(m.dim(), wide.dim());
            if t == ModelGridType::SlowLen {
                for (a, w) in m.iter().zip(wide.iter()) {
                    assert_eq!(a.to_bits(), (dx / w).to_bits());
                }
            }
        }
        Err(_) => assert!(!ok),
    }
});
