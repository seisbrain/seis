//! The three functions over random magnitudes (rounded or not, some of them
//! NaN, infinite or huge) and settings: an error or a sound result, never a
//! panic.

#![no_main]

include!("../../support/bytes.rs");
include!("../../support/special.rs");

use libfuzzer_sys::fuzz_target;
use seis_catalog::{Method, Params, b_positive, b_value, completeness_magnitude};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let params = Params {
        magnitude_bin: [0.0, 0.01, 0.1, 0.5, b.f64(0.001, 1.0)][b.below(5)],
        correction: b.f64(0.0, 1.0),
        min_goodness: b.f64(80.0, 100.0),
        stability_range: b.f64(0.0, 3.0),
        min_difference: b.bool().then(|| b.f64(0.0, 2.0)),
    };
    let mc = b.f64(-2.0, 6.0);
    let rounded = b.bool();
    let odd = b.bool();
    let magnitudes: Vec<f64> = (0..b.below(200))
        .map(|_| match (odd, rounded) {
            (true, _) => b.f64(-2.0, 8.0),
            (false, true) => b.u8() as f64 / 10.0 - 2.0,
            (false, false) => b.below(65536) as f64 / 6553.6 - 2.0,
        })
        .collect();

    if let Ok(fit) = b_value(&magnitudes, mc, &params) {
        assert!(fit.b_value > 0.0 && fit.b_value.is_finite());
        assert!(fit.b_value_uncertainty > 0.0 && fit.a_value.is_finite());
        assert!(fit.completeness_magnitude > mc - 1e-3);
        assert!((2..=magnitudes.len() as i64).contains(&fit.n_events));
    }
    if let Ok(fit) = b_positive(&magnitudes, &params) {
        assert!(fit.b_value > 0.0 && fit.b_value.is_finite());
        assert!(fit.b_value_uncertainty > 0.0);
        assert!((2..magnitudes.len() as i64).contains(&fit.n_differences));
    }
    for method in [
        Method::MaximumCurvature,
        Method::GoodnessOfFit,
        Method::BValueStability,
    ] {
        if let Ok(all) = completeness_magnitude(&magnitudes, method, &params) {
            assert_eq!(all.n_events[0], magnitudes.len() as i64);
            assert!(all.n_events.is_sorted_by(|a, b| a >= b));
            assert!(all.b_value[0] > 0.0);
            assert!(
                all.goodness_of_fit
                    .iter()
                    .all(|&r| r.is_nan() || r <= 100.0)
            );
            let found = all.completeness_magnitude;
            assert!(
                found >= all.cutoff[0] || (found.is_nan() && method != Method::MaximumCurvature)
            );
        }
    }
});
