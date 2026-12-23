//! Subspace detectors over random records (NaN, infinite, huge, tiny,
//! constant) with random waveforms, made orthonormal or not: an error, or
//! statistics from 0 to 1, the same on one thread and on several, whose
//! peaks and maxima are theirs; never a panic.

#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::{Array2, Array3, Axis};
use rayon::ThreadPool;
use seis_xcorr::subspace::Detectors;
use std::sync::LazyLock;

fn pool(threads: usize) -> ThreadPool {
    let builder = rayon::ThreadPoolBuilder::new().num_threads(threads);
    builder.build().expect("a pool")
}

static ONE: LazyLock<ThreadPool> = LazyLock::new(|| pool(1));
static SOME: LazyLock<ThreadPool> = LazyLock::new(|| pool(3));

/// A number that a waveform or a threshold may be, from 0 to 1.
fn ordinary(b: &mut Bytes<'_>) -> f64 {
    let x = b.f64(0.0, 1.0);
    if (0.0..=1.0).contains(&x) { x } else { 0.5 }
}

/// The waveforms orthonormal, their channels without a mean, where they are
/// independent.
fn orthonormal(basis: &mut Array3<f64>) {
    for i in 0..basis.len_of(Axis(0)) {
        let (done, mut rest) = basis.view_mut().split_at(Axis(0), i);
        let mut one = rest.index_axis_mut(Axis(0), 0);
        for mut channel in one.rows_mut() {
            let mean = channel.mean().unwrap_or(0.0);
            channel -= mean;
        }
        for _ in 0..2 {
            for other in done.outer_iter() {
                let product = (&one * &other).sum();
                one.scaled_add(-product, &other);
            }
        }
        let norm = one.iter().map(|x| x * x).sum::<f64>().sqrt();
        one /= norm;
    }
}

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let shape = (b.below(5), b.below(4), b.below(24));
    let samples = b.below(400);
    let bin = b.below(40);
    let mut offsets = vec![0, shape.0];
    match b.below(8) {
        0 => offsets[0] = b.below(6),
        1 => offsets.clear(),
        2..=4 => offsets.insert(1, b.below(shape.0 + 1)),
        _ => {}
    }
    let mut basis = Array3::from_shape_simple_fn(shape, || ordinary(&mut b));
    if b.below(8) > 0 {
        orthonormal(&mut basis);
    }
    let still = b.below(4) == 0;
    let mut record = Array2::from_shape_simple_fn((shape.1, samples), || b.f64(-1.0, 1.0));
    if still {
        record.slice_mut(ndarray::s![.., ..samples / 2]).fill(0.1);
    }
    let threshold = ordinary(&mut b);
    let Ok(detectors) = Detectors::new(basis.view(), &offsets) else {
        return;
    };
    let thresholds = vec![threshold; detectors.count()];
    let run = || detectors.statistic(record.view());
    let Ok(found) = ONE.install(run) else {
        assert!(detectors.peaks(record.view(), &thresholds).is_err());
        return;
    };
    let bits = |a: &Array2<f64>| a.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&found), bits(&SOME.install(run).unwrap()));
    assert!(found.iter().all(|c| (0.0..=1.0).contains(c)));
    let peaks = detectors.peaks(record.view(), &thresholds).unwrap();
    for ((&i, &k), &c) in peaks
        .detector
        .iter()
        .zip(&peaks.index)
        .zip(&peaks.statistic)
    {
        assert!(c >= threshold && found[[i as usize, k as usize]] == c);
    }
    if let Ok(maxima) = detectors.maxima(record.view(), bin) {
        assert_eq!(maxima.dim(), (found.nrows(), found.ncols() / bin));
    }
});
