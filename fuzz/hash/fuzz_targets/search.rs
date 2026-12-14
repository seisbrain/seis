#![no_main]
//! The polarity and S/P grid searches with arbitrary rays and criteria; the
//! AVX2 and baseline builds of the fit kernels must agree exactly.

#[path = "common.rs"]
mod common;

use aseis_hash::search::{AmplitudeCriteria, PolarityCriteria, amplitude_search, polarity_search};
use common::Bytes;
use libfuzzer_sys::fuzz_target;
use ndarray::Array2;

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let (grid, baseline) = common::grids(&mut b);
    let n_obs = b.below(25);
    let n_trials = b.below(4);
    let (r1, c1) = if b.u8() < 240 {
        (n_trials, n_obs)
    } else {
        (b.below(4), b.below(25))
    };
    let az = Array2::from_shape_fn((r1, c1), |_| b.f64(-10.0, 370.0));
    let to = Array2::from_shape_fn((n_trials, n_obs), |_| b.f64(-10.0, 190.0));
    let polarity = b.ints(n_obs, -2, 2);
    let impulsive = b.bools(n_obs);
    let sp = b.floats(n_obs, -2.0, 2.0);
    // Transposed (strided) views now and then.
    let (az_t, to_t) = (az.t().to_owned(), to.t().to_owned());
    let (azv, tov) = if b.bool() {
        (az.view(), to.view())
    } else {
        (az_t.t(), to_t.t())
    };
    if b.bool() {
        let c = PolarityCriteria {
            max_misfits: b.below(30),
            extra_misfits: if b.bool() { usize::MAX } else { b.below(30) },
        };
        let r = polarity_search(grid, azv, tov, polarity.view(), impulsive.view(), &c);
        let base = polarity_search(baseline, azv, tov, polarity.view(), impulsive.view(), &c);
        assert_eq!(r.ok(), base.ok());
    } else {
        let c = AmplitudeCriteria {
            max_misfits: b.below(30),
            extra_misfits: if b.bool() { usize::MAX } else { b.below(30) },
            max_sp_misfit: b.f64(0.0, 10.0),
            extra_sp_misfit: b.f64(0.0, 10.0),
        };
        let r = amplitude_search(grid, azv, tov, polarity.view(), sp.view(), &c);
        if let Ok(acc) = &r {
            assert!(acc.windows(2).all(|w| w[0] < w[1]));
            assert!(acc.iter().all(|&i| i < grid.len()));
        }
        let base = amplitude_search(baseline, azv, tov, polarity.view(), sp.view(), &c);
        assert_eq!(r.ok(), base.ok());
    }
});
