//! `run` on random small records, elementary seismograms and parameters:
//! an error, or results of the documented shapes, never a panic.

#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::{Array1, Array2, Array3, Array5};
use seis_isola::{Arrays, Inputs, run};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let ns = b.below(4);
    let n = b.below(48);
    let np = b.below(4);
    let records = Array3::from_shape_vec((ns, 3, n), b.floats(ns * 3 * n, -1.0, 1.0)).unwrap();
    let g =
        Array5::from_shape_vec((np, ns, 3, 6, n), b.floats(np * ns * 18 * n, -1.0, 1.0)).unwrap();
    let weights = Array2::from_shape_vec((ns, 3), b.floats(ns * 3, 0.0, 2.0)).unwrap();
    let fmin = Array1::from(b.floats(ns, 0.0, 0.5));
    let fmax = Array1::from(b.floats(ns, 0.0, 2.0));
    let distance = Array1::from(b.floats(ns, 0.0, 1e5));
    let nn = b.below(48);
    let noise = Array3::from_shape_vec((ns, 3, nn), b.floats(ns * 3 * nn, -1.0, 1.0)).unwrap();
    let with_distance = b.bool();
    let with_noise = b.bool();
    let inputs = Inputs {
        data: records.view(),
        weights: weights.view(),
        freq_min: fmin.view(),
        freq_max: fmax.view(),
        distance: with_distance.then(|| distance.view()),
        noise: with_noise.then(|| noise.view()),
        sampling_rate: b.f64(0.5, 20.0),
    };
    let params = b.params();
    if let Ok(out) = run(&inputs, &mut Arrays(g.view()), &params) {
        let k = out.shifts.len();
        assert_eq!(out.tensor.shape(), &[np, k, 6]);
        assert_eq!(out.correlation.shape(), &[np, k]);
        assert_eq!(out.point_shift.len(), np);
        assert!(out.best_point < np && out.best_shift < k);
        assert_eq!(out.data.shape(), &[ns, 3, n]);
        assert!(
            out.probability
                .iter()
                .all(|p| p.is_nan() || (0.0..=1.0 + 1e-9).contains(p))
        );
    }
});
