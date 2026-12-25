//! The scan of random records (some samples zero, NaN, infinite or huge)
//! with random settings: an error, or slopes in the range with semblances
//! from 0 to 1, the same on one thread and on several; never a panic.

#![no_main]

include!("../../support/bytes.rs");
include!("../../support/special.rs");

use std::sync::LazyLock;

use libfuzzer_sys::fuzz_target;
use ndarray::Array2;
use rayon::ThreadPool;
use seis_slopes::{Params, Slopes, local_slopes};

fn pool(threads: usize) -> ThreadPool {
    let builder = rayon::ThreadPoolBuilder::new().num_threads(threads);
    builder.build().expect("a pool")
}

static ONE: LazyLock<ThreadPool> = LazyLock::new(|| pool(1));
static SOME: LazyLock<ThreadPool> = LazyLock::new(|| pool(3));

fn bits(s: &Slopes) -> [Vec<u64>; 2] {
    [&s.slope, &s.semblance].map(|a| a.iter().map(|x| x.to_bits()).collect())
}

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let turned = b.u8() % 3;
    let near = b.bool();
    let mut params = Params {
        slope_min: b.f64(-5.0, 5.0),
        slope_max: b.f64(-5.0, 5.0),
        channel_step: b.f64(-3.0, 3.0),
        sample_step: b.f64(0.0, 2.0),
        window_channels: usize::from(b.u8() % 16),
        window_samples: usize::from(b.u8() % 48),
    };
    let shape = (b.below(16), b.below(200));
    let record = Array2::from_shape_simple_fn(shape, || b.f64(-1.0, 1.0));
    if near {
        // a whole number of samples per channel, but for a little
        (params.channel_step, params.sample_step) = (1.0, 1.0);
        params.slope_max = f64::from(b.u8() % 5) - 2.0 + 0.4e-6 * (f64::from(b.u8() % 7) - 3.0);
    }
    // each sample after that of the next channel, or before the one before it
    let record = match turned {
        0 => record,
        1 => record.slice_move(ndarray::s![.., ..;-1]),
        _ => Array2::from_shape_fn((shape.1, shape.0), |(t, c)| record[(c, t)]).reversed_axes(),
    };
    let run = || local_slopes(record.view(), &params);
    let Ok(out) = ONE.install(run) else {
        assert!(SOME.install(run).is_err());
        return;
    };
    assert_eq!(bits(&out), bits(&SOME.install(run).unwrap()));
    let range = params.slope_min..=params.slope_max;
    for (slope, semblance) in out.slope.iter().zip(&out.semblance) {
        assert_eq!(slope.is_nan(), semblance.is_nan());
        assert!(slope.is_nan() || range.contains(slope));
        assert!(semblance.is_nan() || (0.0..=1.0).contains(semblance));
    }
});
