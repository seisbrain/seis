//! MWCS over random waveforms and parameters: an error or one result per
//! current trace, never a panic.

#![no_main]

mod common;

use common::{Bytes, check};
use libfuzzer_sys::fuzz_target;
use seis_dvv::{Input, mwcs, mwcs::Params};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let c = b.case();
    let params = Params {
        lag_window: Some(c.lag_window),
        side: c.side,
        window_length: Some(b.f64(0.1, 10.0)),
        window_step: b.bool().then(|| b.f64(0.01, 5.0)),
        frequency_min: Some(b.f64(0.01, 3.0)),
        frequency_max: Some(b.f64(0.01, 6.0)),
        smoothing_half_window: b.below(8),
        min_coherence: b.f64(0.0, 1.0),
        max_delay_error: b.f64(0.001, 10.0),
        max_dvv: b.f64(0.001, 10.0),
        fit_intercept: b.bool(),
    };
    let input = Input {
        reference: c.reference.view(),
        current: c.current.view(),
        sampling_rate: c.sampling_rate,
        start_lag: c.start_lag,
    };
    if let Ok(out) = mwcs(&input, &params) {
        check(c.current.nrows(), &out.dvv, &out.dvv_error, &out.status);
        assert_eq!(out.delay.dim(), (c.current.nrows(), out.window_lag.len()));
    }
});
