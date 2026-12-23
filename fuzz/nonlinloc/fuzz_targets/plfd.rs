#![no_main]
//! The Podvin-Lecomte solvers (3D from a point and from a node, 2D) on
//! small arbitrary models and sources, up to the size where the source
//! box is refined: a result or an error, never a panic; times are finite
//! and non-negative, zero at a node source, and exact from a point source
//! in homogeneous models (whose exact box covers the grid: this checks the
//! initialization, not the finite differences).

#[path = "common.rs"]
mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::Array3;
use seis_nonlinloc::plfd::{podvin_lecomte, podvin_lecomte_2d, podvin_lecomte_from_node};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let shape = (1 + b.below(12), 1 + b.below(16), 1 + b.below(16));
    let n = shape.0 * shape.1 * shape.2;
    let homogeneous = b.bool();
    let base = b.finite(0.02, 0.5);
    let hs = Array3::from_shape_vec(
        shape,
        (0..n)
            .map(|_| {
                if homogeneous {
                    base
                } else if b.u8() < 240 {
                    base * b.finite(0.2, 5.0)
                } else {
                    b.f64(-1.0, 1.0)
                }
            })
            .collect(),
    )
    .unwrap();
    let src = [
        b.f64(-1.0, shape.0 as f64),
        b.f64(-1.0, shape.1 as f64),
        b.f64(-1.0, shape.2 as f64),
    ];
    let ok = |t: &[f32]| t.iter().all(|v| v.is_finite() && *v >= 0.0);
    if let Ok(t) = podvin_lecomte(hs.view(), src) {
        assert!(ok(t.as_slice().unwrap()));
        if homogeneous {
            for ((i, j, k), &v) in t.indexed_iter() {
                let d = [i as f64 - src[0], j as f64 - src[1], k as f64 - src[2]];
                let exact = base * d.iter().map(|x| x * x).sum::<f64>().sqrt();
                assert!(
                    (f64::from(v) - exact).abs() <= 1e-5 * exact + 1e-6,
                    "{v} vs {exact} at {:?}",
                    (i, j, k)
                );
            }
        }
    }
    let node = [
        b.below(shape.0 + 1),
        b.below(shape.1 + 1),
        b.below(shape.2 + 1),
    ];
    if let Ok(t) = podvin_lecomte_from_node(hs.view(), node) {
        assert!(ok(t.as_slice().unwrap()));
        assert_eq!(t[node], 0.0);
    }
    let sheet = hs.index_axis(ndarray::Axis(0), 0);
    if let Ok(t) = podvin_lecomte_2d(sheet, [src[1], src[2]]) {
        assert!(ok(t.as_slice().unwrap()));
    }
});
