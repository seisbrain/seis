#![no_main]
//! The fast-marching eikonal solvers (3D and 2D) and Grid2Time (both solvers) on small arbitrary
//! models and sources: a result or an error, never a panic; times are
//! finite and non-negative.

#[path = "common.rs"]
mod common;

use aseis_nonlinloc::fmm::{fast_marching, fast_marching_2d};
use aseis_nonlinloc::{
    GridGeometry, Solver, Station, TimeGridMode, TimeGridOptions, grid2time,
};
use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::Array3;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let shape = (1 + b.below(8), 1 + b.below(10), 1 + b.below(10));
    let n = shape.0 * shape.1 * shape.2;
    let base = b.finite(0.02, 0.5);
    let hs = Array3::from_shape_vec(
        shape,
        (0..n)
            .map(|_| {
                if b.u8() < 240 {
                    base * b.finite(0.3, 3.0)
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
    if let Ok(t) = fast_marching(hs.view(), src, b.bool()) {
        assert!(t.iter().all(|v| v.is_finite() && *v >= 0.0));
    }
    let sheet = hs.index_axis(ndarray::Axis(0), 0);
    if let Ok(t) = fast_marching_2d(sheet, [src[1], src[2]], b.bool()) {
        assert!(t.iter().all(|v| v.is_finite() && *v >= 0.0));
    }
    let spacing = b.finite(0.1, 2.0);
    let Ok(g) = GridGeometry::new([shape.0, shape.1, shape.2], [0.0, 0.0, -1.0], [spacing; 3])
    else {
        return;
    };
    let opts = TimeGridOptions {
        mode: if b.bool() {
            TimeGridMode::Grid2D
        } else {
            TimeGridMode::Grid3D
        },
        angles: b.bool(),
        // 1 byte: one station at a time (a dedicated thread pool)
        max_memory: if b.bool() { 1 } else { usize::MAX },
        solver: if b.bool() {
            Solver::PodvinLecomte
        } else {
            Solver::FastMarching
        },
    };
    let sta = Station {
        label: "S".into(),
        x: src[0] * spacing,
        y: src[1] * spacing,
        z: src[2] * spacing - 1.0,
    };
    if let Ok(out) = grid2time(hs.view(), &g, "P", &[sta.clone(), sta], &opts) {
        for r in out.into_iter().flatten() {
            assert!(r.times.iter().all(|v| v.is_finite() && *v >= 0.0));
        }
    }
});
