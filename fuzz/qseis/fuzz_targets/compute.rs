//! Green's functions of random models, grids and parameters: an error or
//! finite traces of the requested shape whose last samples are the static
//! values, never a panic.

#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_qseis::{COMPONENTS, compute_with_starts};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let Ok(model) = b.model() else { return };
    let params = b.params();
    let sources = b.points(0.0, 2e4);
    let receivers = b.points(0.0, 5e3);
    let distances = b.points(0.0, 1e5);
    let n_components = b.below(4);
    let components: Vec<usize> = (0..n_components)
        .map(|_| b.below(COMPONENTS.len() + 1))
        .collect();
    let sampling = b.sampling();
    // Mostly a start per trace, sometimes of any shape.
    let dims = if b.below(4) > 0 {
        (sources.len(), receivers.len(), distances.len())
    } else {
        (b.below(3), b.below(3), b.below(4))
    };
    let values = (0..dims.0 * dims.1 * dims.2)
        .map(|_| b.f64(-5.0, 30.0))
        .collect();
    let starts = ndarray::Array3::from_shape_vec(dims, values).unwrap();
    // Keep a call fast: far distances need very many wavenumbers.
    if distances.iter().any(|r| r.is_finite() && r.abs() > 1e6) {
        return;
    }
    let Ok(out) = compute_with_starts(
        &model,
        &sources,
        &receivers,
        &distances,
        &components,
        sampling,
        starts.view(),
        &params,
    ) else {
        return;
    };
    let shape = [
        sources.len(),
        receivers.len(),
        distances.len(),
        components.len(),
        sampling.n,
    ];
    assert_eq!(out.data.shape(), shape);
    assert!(out.data.iter().all(|v| v.is_finite()));
    assert!(out.t0.iter().all(|v| v.is_finite()));
    let last = out.data.index_axis(ndarray::Axis(4), sampling.n - 1);
    assert_eq!(out.static_, last);
});
